"""Load the filtered JIRA parquet files into SQLite through the ORM.

Every record is validated with its Pydantic model first. Invalid records are
counted (with a sample of the errors) and skipped, never silently coerced.

Enrichment done here:
  * components: the CSV has no components column, so they are rebuilt by
    replaying the changelog's "Component" changes (add / remove) per issue;
  * comment flags (contains_error / stacktrace / fix / root_cause), computed
    with text_analysis in a process pool (1.6M comments);
  * issue links: one row per (issue, linked issue) with a normalised link type;
  * each issue's error signature hash.
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from pydantic import ValidationError
from sqlalchemy import delete, insert

from .db import Database, IssueComment, IssueLink, JiraIssue, StatusTransition
from .models import IssueCommentRecord, IssueLinkRecord, JiraIssueRecord, StatusTransitionRecord
from .text_analysis import analyze, error_signature, mine_comment

LINK_TYPES = {"Duplicate": "Duplicate", "Blocker": "Blocker", "Blocked": "Blocker", "Reference": "Reference",
              "Related": "Reference", "dependent": "Dependency", "Dependent": "Dependency",
              "Dependency": "Dependency", "Required": "Dependency", "Regression": "Regression",
              "Problem/Incident": "Problem/Incident"}
BATCH = 20_000


class Report:
    def __init__(self):
        self.data: dict[str, dict] = {}

    def add(self, name: str, total: int, valid: int, errors: list[str]):
        self.data[name] = {"rows": total, "valid": valid, "invalid": total - valid,
                           "valid_pct": round(100 * valid / total, 3) if total else 100.0, "sample_errors": errors[:5]}


def _none(v):
    if v is None or (isinstance(v, float) and pd.isna(v)) or (isinstance(v, str) and v.strip() == ""):
        return None
    return v


def _validate(df: pd.DataFrame, to_dict, model) -> tuple[list[dict], list[str]]:
    ok, errs = [], []
    for row in df.to_dict("records"):
        try:
            ok.append(model(**to_dict(row)).model_dump())
        except ValidationError as exc:
            e = exc.errors()[0]
            errs.append(f"{row.get('key', '?')}: {'.'.join(map(str, e['loc']))} {e['msg']} (got {str(e.get('input'))[:40]!r})")
        except ValueError as exc:
            errs.append(f"{row.get('key', '?')}: {exc}"[:200])
    return ok, errs


def rebuild_components(changelog: pd.DataFrame) -> dict[str, list[str]]:
    comp = changelog[changelog["field"] == "Component"].sort_values("created")
    state: dict[str, list[str]] = defaultdict(list)
    for key, frm, to in zip(comp["key"], comp["fromString"], comp["toString"]):
        cur = state[key]
        if _none(frm) and frm in cur:
            cur.remove(frm)
        if _none(to) and to not in cur:
            cur.append(to)
    return {k: v for k, v in state.items() if v}


def _flags(bodies: list[str]) -> list[tuple]:
    out = []
    for b in bodies:
        f = mine_comment(b)
        out.append((f.contains_error, f.contains_stacktrace, f.contains_fix, f.contains_root_cause))
    return out


def _signatures(descs: list[str | None]) -> list[str | None]:
    out = []
    for d in descs:
        sig = error_signature(analyze(d)) if d else None
        out.append(sig[0] if sig else None)
    return out


def _parallel(fn, items: list, workers: int = 8, chunk: int = 20_000) -> list:
    parts = [items[i:i + chunk] for i in range(0, len(items), chunk)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return [x for part in ex.map(fn, parts) for x in part]


def load_all(db: Database, interim: Path, report_path: Path | None = None, log=print) -> dict:
    rep, t0 = Report(), time.time()
    with db.session() as s:
        for model in (IssueComment, StatusTransition, IssueLink, JiraIssue):
            s.execute(delete(model))

    # ------------------------------------------------------------------ changelog (needed for components)
    ch = pd.read_parquet(interim / "changelog.parquet")
    components = rebuild_components(ch)

    # ------------------------------------------------------------------ issues
    df = pd.read_parquet(interim / "issues.parquet")
    issues, errs = _validate(df, lambda r: {
        "id": r["id"], "key": r["key"], "summary": r["summary"], "description": _none(r["description"]),
        "issuetype": r["issuetype.name"], "priority": _none(r["priority.name"]), "status": r["status.name"],
        "status_category": _none(r["statusCategory.name"]), "resolution": _none(r["resolution.name"]),
        "project_key": r["project.key"], "project_name": r["project.name"], "reporter": _none(r["reporter"]),
        "assignee": _none(r["assignee"]), "labels": r["labels"], "components": components.get(r["key"], []),
        "created_at": r["created"], "updated_at": _none(r["updated"]), "resolved_at": _none(r["resolutiondate"]),
        "votes": r["votes.votes"], "watches": r["watches.watchCount"]}, JiraIssueRecord)
    rep.add("issues", len(df), len(issues), errs)
    latest: dict[str, dict] = {}
    for i in issues:   # the dump repeats 1,987 issues verbatim: keep one copy (the latest update)
        cur = latest.get(i["key"])
        if cur is None or (i["updated_at"] or i["created_at"]) > (cur["updated_at"] or cur["created_at"]):
            latest[i["key"]] = i
    rep.data["issues"]["duplicates_dropped"] = len(issues) - len(latest)
    issues = list(latest.values())
    log(f"issues validated: {len(issues):,}/{len(df):,} ({time.time() - t0:.0f}s)")
    sigs = _parallel(_signatures, [i["description"] for i in issues])
    for i, sig in zip(issues, sigs):
        i["signature_hash"] = sig
    keys = {i["key"] for i in issues}
    with db.session() as s:
        for b in range(0, len(issues), BATCH):
            s.execute(insert(JiraIssue), issues[b:b + BATCH])
    log(f"issues loaded ({time.time() - t0:.0f}s)")

    # ------------------------------------------------------------------ status transitions
    ch = ch[ch["key"].isin(keys)]
    trans, errs = _validate(ch, lambda r: {"issue_key": r["key"], "author": _none(r["author"]), "field": r["field"],
                                           "from_value": _none(r["fromString"]), "to_value": _none(r["toString"]),
                                           "created_at": r["created"]}, StatusTransitionRecord)
    rep.add("changelog", len(ch), len(trans), errs)
    with db.session() as s:
        for b in range(0, len(trans), BATCH):
            s.execute(insert(StatusTransition), trans[b:b + BATCH])
    log(f"transitions loaded: {len(trans):,} ({time.time() - t0:.0f}s)")
    del ch

    # ------------------------------------------------------------------ links
    lk = pd.read_parquet(interim / "issuelinks.parquet")
    rows = []
    for r in lk.to_dict("records"):
        direction = "inward" if _none(r.get("inwardIssue.key")) else "outward"
        p = f"{direction}Issue."
        rows.append({"jira_link_id": _none(r.get("issuelink.id")), "source_key": r["key"],
                     "target_key": _none(r.get(p + "key")) or "",
                     "link_type": LINK_TYPES.get(r["type.name"], r["type.name"]), "direction": direction,
                     "relation": _none(r.get("type." + direction)), "target_status": _none(r.get(p + "status.name")),
                     "target_priority": _none(r.get(p + "priority.name")),
                     "target_issuetype": _none(r.get(p + "issuetype.name"))})
    links, errs = [], []
    for r in rows:
        try:
            if not r["target_key"]:
                raise ValueError("link without a target issue")
            links.append(IssueLinkRecord(**r).model_dump())
        except (ValidationError, ValueError) as exc:
            errs.append(f"{r['source_key']}: {str(exc).splitlines()[-1][:160]}")
    rep.add("issuelinks", len(lk), len(links), errs)
    with db.session() as s:
        for b in range(0, len(links), BATCH):
            s.execute(insert(IssueLink), links[b:b + BATCH])
    log(f"links loaded: {len(links):,} ({time.time() - t0:.0f}s)")

    # ------------------------------------------------------------------ comments
    cm = pd.read_parquet(interim / "comments.parquet")
    cm = cm[cm["key"].isin(keys)]
    comments, errs = _validate(cm, lambda r: {"id": r["comment.id"], "issue_key": r["key"],
                                              "author": _none(r["comment.author"]),
                                              "body": _none(r["comment.body"]) or "", "created_at": r["comment.created"],
                                              "updated_at": _none(r["comment.updated"])}, IssueCommentRecord)
    rep.add("comments", len(cm), len(comments), errs)
    del cm
    log(f"comments validated: {len(comments):,} ({time.time() - t0:.0f}s)")
    flags = _parallel(_flags, [c["body"] for c in comments])
    for c, (e, st, fx, rc) in zip(comments, flags):
        c.update(contains_error=e, contains_stacktrace=st, contains_fix=fx, contains_root_cause=rc)
    seen: set[int] = set()
    uniq = [c for c in comments if not (c["id"] in seen or seen.add(c["id"]))]
    with db.session() as s:
        for b in range(0, len(uniq), BATCH):
            s.execute(insert(IssueComment), uniq[b:b + BATCH])
    log(f"comments loaded: {len(uniq):,} ({time.time() - t0:.0f}s)")

    out = {"files": rep.data, "components_rebuilt_for": len(components), "seconds": round(time.time() - t0, 1)}
    if report_path:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(out, indent=2))
    return out
