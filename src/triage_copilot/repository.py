"""Read access to the ingested JIRA data (issues, comments, transitions, links).

Two views of an issue's discussion matter for honest triage:

* triage_comments(): what a triager could know *before the fix*: human comments
  posted within N hours of creation and before the first fix signal (a comment
  flagged contains_fix, or a transition to Patch Available / Resolved / Closed).
  The Root Cause Analyst only ever sees this view.
* resolution_excerpt(): how the issue was actually resolved: resolution field +
  the human comments that describe the root cause or the fix. Used to build the
  knowledge base from *past* tickets and as ground truth in evaluation.
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta

from sqlalchemy import and_, func, select

from .db import Database, IssueComment, IssueLink, JiraIssue, StatusTransition
from .text_analysis import FIX_RE, ROOT_CAUSE_RE, STACK_FRAME_RE, is_bot_comment

FIX_STATUSES = {"Patch Available", "Resolved", "Closed"}
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
BOILERPLATE_RE = re.compile(r"(?i)^\W*(?:thanks|thank you|\+1|lgtm|committed|commited|merged|pushed|patch looks good|looks good|resolving|closing|fixed in|integrated in)\b[^.]{0,80}[.!]?$")


def _clean(body: str, limit: int) -> str:
    t = re.sub(r"\{(?:code|noformat|quote)(?::[^}]*)?\}.*?\{(?:code|noformat|quote)\}", " [code] ", body or "",
               flags=re.S)
    t = STACK_FRAME_RE.sub(" ", t)
    t = re.sub(r"\[~[^\]]+\]", "@user", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t[:limit]


def issue_dict(i: JiraIssue) -> dict:
    return {c.name: getattr(i, c.name) for c in JiraIssue.__table__.columns}


class IssueRepository:
    def __init__(self, db: Database):
        self.db = db

    # ------------------------------------------------------------------ issues
    def get(self, key: str) -> dict | None:
        with self.db.session() as s:
            i = s.scalar(select(JiraIssue).where(JiraIssue.key == key))
            return issue_dict(i) if i else None

    def get_many(self, keys: list[str]) -> dict[str, dict]:
        if not keys:
            return {}
        with self.db.session() as s:
            return {i.key: issue_dict(i) for i in s.scalars(select(JiraIssue).where(JiraIssue.key.in_(keys)))}

    def created_between(self, start: datetime, end: datetime, projects: list[str] | None = None,
                        bugs_only: bool = False) -> list[dict]:
        q = select(JiraIssue).where(and_(JiraIssue.created_at > start, JiraIssue.created_at <= end))
        if projects:
            q = q.where(JiraIssue.project_key.in_(projects))
        if bugs_only:
            q = q.where(JiraIssue.issuetype == "Bug")
        with self.db.session() as s:
            return [issue_dict(i) for i in s.scalars(q.order_by(JiraIssue.created_at))]

    def count_by_project(self) -> dict[str, int]:
        with self.db.session() as s:
            return dict(s.execute(select(JiraIssue.project_key, func.count()).group_by(JiraIssue.project_key)).all())

    # ------------------------------------------------------------------ children
    def comments(self, key: str, human_only: bool = True) -> list[dict]:
        with self.db.session() as s:
            rows = s.scalars(select(IssueComment).where(IssueComment.issue_key == key)
                             .order_by(IssueComment.created_at)).all()
        out = [{c.name: getattr(r, c.name) for c in IssueComment.__table__.columns} for r in rows]
        return [c for c in out if not (human_only and is_bot_comment(c["body"]))]

    def transitions(self, key: str, field: str | None = None) -> list[dict]:
        q = select(StatusTransition).where(StatusTransition.issue_key == key)
        if field:
            q = q.where(StatusTransition.field == field)
        with self.db.session() as s:
            return [{c.name: getattr(r, c.name) for c in StatusTransition.__table__.columns}
                    for r in s.scalars(q.order_by(StatusTransition.created_at))]

    def links(self, key: str) -> list[dict]:
        with self.db.session() as s:
            rows = s.scalars(select(IssueLink).where(IssueLink.source_key == key)).all()
            return [{c.name: getattr(r, c.name) for c in IssueLink.__table__.columns} for r in rows]

    # ------------------------------------------------------------------ triage-time view
    def fix_time(self, issue: dict, comments: list[dict] | None = None) -> datetime | None:
        """First moment a fix became visible: fix comment, Patch Available/Resolved/Closed, or resolution date."""
        times = [issue.get("resolved_at")]
        for t in self.transitions(issue["key"], "status"):
            if t["to_value"] in FIX_STATUSES:
                times.append(t["created_at"])
                break
        for c in comments if comments is not None else self.comments(issue["key"]):
            if c["contains_fix"]:
                times.append(c["created_at"])
                break
        times = [t for t in times if t]
        return min(times) if times else None

    def triage_comments(self, issue: dict, hours: float = 72.0, max_comments: int = 6) -> list[dict]:
        cs = self.comments(issue["key"])
        cutoff = issue["created_at"] + timedelta(hours=hours)
        fix = self.fix_time(issue, cs)
        if fix:
            cutoff = min(cutoff, fix)
        return [c for c in cs if c["created_at"] < cutoff and not c["contains_fix"]][:max_comments]

    # ------------------------------------------------------------------ resolution view
    def resolution_excerpt(self, issue: dict, limit: int = 900) -> str:
        """Root-cause / fix sentences from human comments: root-cause sentences first, then substantive fix
        sentences; commit boilerplate ("Committed, thanks!") is dropped."""
        cs = self.comments(issue["key"])
        rc, fix = [], []
        for c in cs:
            if not (c["contains_root_cause"] or c["contains_fix"]):
                continue
            for x in _SENT.split(_clean(c["body"], 1500)):
                x = x.strip()
                if ROOT_CAUSE_RE.search(x) and len(x) >= 30:
                    rc.append(x[:350])
                elif FIX_RE.search(x) and len(x) >= 45 and not BOILERPLATE_RE.match(x):
                    fix.append(x[:350])
        pick = list(dict.fromkeys(rc))[:3] + list(dict.fromkeys(fix))[:2]
        if not pick and cs:   # fall back to the last substantial human comment
            for c in reversed(cs):
                t = _clean(c["body"], 400)
                if len(t) > 60 and not BOILERPLATE_RE.match(t):
                    pick.append(t)
                    break
        res = issue.get("resolution") or "Unresolved"
        return (f"[{res}] " + " | ".join(pick))[:limit]

    def actual_resolution_thread(self, issue: dict, limit: int = 4000) -> str:
        """Full human thread after triage time (evaluation ground truth only)."""
        cs = self.comments(issue["key"])
        parts = [f"- {c['created_at']:%Y-%m-%d}: {_clean(c['body'], 700)}" for c in cs]
        return (f"Resolution: {issue.get('resolution')}\n" + "\n".join(parts))[:limit]
