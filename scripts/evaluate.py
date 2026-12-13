"""Evaluation (spec steps 1-6 + knowledge base, learning, performance, agents, charts).

    python scripts/evaluate.py monitor | text | classify | rca | kb | learning | safety | perf | agents | charts | all

Rules that keep the numbers honest:
  * gold labels and judgements come from judge_model (Claude Haiku 5.5 by default to keep cost low; set
    TC_JUDGE_MODEL=anthropic/claude-sonnet-5-5 for an independent, stronger judge), with explicit rubrics (evaluation/gold.py);
  * every labelled sample is split dev/test by a hash of the issue key; rules and thresholds are tuned on dev
    only, and the test half is what the README reports;
  * triage never sees the future: similar tickets and known signatures must have been resolved before the issue
    was created, and the Root Cause Analyst only sees triage-time comments (before the first fix signal);
  * all LLM calls are cached, so re-running reproduces the same numbers at no cost.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import statistics
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sqlalchemy import text  # noqa: E402

from triage_copilot.config import get_settings  # noqa: E402
from triage_copilot.evaluation import gold as G  # noqa: E402
from triage_copilot.llm import LLMClient  # noqa: E402
from triage_copilot.models import CATEGORIES  # noqa: E402
from triage_copilot.repository import _clean  # noqa: E402
from triage_copilot.resolution import extract_fix_steps  # noqa: E402
from triage_copilot.text_analysis import extract_errors, has_stacktrace  # noqa: E402

RES = ROOT / "results"
RES.mkdir(exist_ok=True)
S = get_settings()
WORKERS = 6
_svc = None


def svc():
    global _svc
    if _svc is None:
        from triage_copilot.service import TriageService
        _svc = TriageService()
    return _svc


def judge() -> LLMClient:
    return LLMClient(S.judge_model, cache_dir=S.cache_dir / "judge", max_tokens=2000)


def split(key: str) -> str:
    return "dev" if int(hashlib.md5(key.encode()).hexdigest(), 16) % 2 == 0 else "test"


def sql(q: str, **p) -> list[dict]:
    with svc().db.engine.connect() as c:
        return [dict(r._mapping) for r in c.execute(text(q), p)]


def pmap(fn, items, workers=WORKERS):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(fn, items))


def save(name: str, obj) -> None:
    (RES / f"{name}.json").write_text(json.dumps(obj, indent=2, default=str))
    print(f"-> results/{name}.json")


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
            "tp": tp, "fp": fp, "fn": fn}


def sample(rows: list[dict], n: int, seed: int = 42) -> list[dict]:
    rows = sorted(rows, key=lambda r: r["key"])
    random.Random(seed).shuffle(rows)
    return rows[:n]


# =============================================================================== step 1: monitoring
def step_monitor():
    from triage_copilot.monitor import IssueMonitor, is_bug
    m = IssueMonitor(svc().db, S.projects)
    rng = random.Random(1)
    rows, detected_bugs = [], []
    for p in S.projects:
        first, last = sql("SELECT min(created_at) a, max(created_at) b FROM jira_issue WHERE project_key=:p", p=p)[0].values()
        first, last = datetime.fromisoformat(str(first)), datetime.fromisoformat(str(last))
        loaded = detected = expected = dups = bugs = 0
        for _ in range(12):   # 12 random 7-day windows, polled daily (incremental watermarks)
            start = first + timedelta(days=rng.uniform(30, (last - first).days - 10))
            m.reset(start)
            keys: list[str] = []
            for d in range(1, 8):
                for r in m.poll(start + timedelta(days=d), [p]):
                    keys += [i["key"] for i in r.new_issues]
                    bl = r.bugs
                    bugs += len(bl)
                    detected_bugs += bl
            truth = {x["key"] for x in sql("SELECT key FROM jira_issue WHERE project_key=:p AND created_at>:a "
                                           "AND created_at<=:b", p=p, a=start, b=start + timedelta(days=7))}
            dups += len(keys) - len(set(keys))
            detected += len(set(keys) & truth)
            expected += len(truth)
            loaded += len(keys)
        rows.append({"project": p, "issues_polled": loaded, "expected": expected, "detected": detected,
                     "duplicates": dups, "bugs_detected": bugs,
                     "detection_rate": round(detected / expected, 4) if expected else 1.0})
    # false positives: is a JIRA "Bug" really a defect? (judge model, sample of detected bugs)
    cand = sample([b for b in detected_bugs if (b.get("description") or "").strip()], 200, seed=3)
    j = judge()

    def lab(b):
        return j.structured(G.DEFECT_PROMPT.format(project=b["project_key"], summary=b["summary"],
                                                   description=_clean(b["description"], 2500)), G.DefectLabel)
    labels = pmap(lab, cand)
    from triage_copilot.monitor import looks_like_request, looks_like_request_v1
    fp = {}
    for name, flt in (("issuetype", lambda b: is_bug(b)),
                      ("issuetype+request_filter_v1", lambda b: is_bug(b) and not looks_like_request_v1(b)),
                      ("issuetype+request_filter", lambda b: is_bug(b) and not looks_like_request(b))):
        for part in ("dev", "test", "all"):
            sel = [(b, l) for b, l in zip(cand, labels) if part == "all" or split(b["key"]) == part]
            flagged = [(b, l) for b, l in sel if flt(b)]
            nfp = sum(not l.is_defect for _, l in flagged)
            missed = sum(l.is_defect and not flt(b) for b, l in sel)
            fp[f"{name}/{part}"] = {"n": len(sel), "flagged": len(flagged), "false_positives": nfp,
                                    "fp_rate": round(nfp / len(flagged), 4) if flagged else 0.0,
                                    "defects_missed": missed}
    out = {"projects": rows, "coverage": f"{len(rows)}/{len(S.projects)} projects",
           "overall_detection_rate": round(sum(r["detected"] for r in rows) / sum(r["expected"] for r in rows), 4),
           "false_positive_eval": fp,
           "non_defect_examples": [{"key": b["key"], "summary": b["summary"], "reason": l.reason}
                                   for b, l in zip(cand, labels) if not l.is_defect][:15]}
    save("monitor_eval", out)
    return out


# =============================================================================== step 2: text analysis
def step_text():
    descs = sql("""SELECT key, project_key, description FROM jira_issue WHERE issuetype='Bug' AND description IS NOT NULL
                   AND length(description) BETWEEN 80 AND 20000 AND created_at >= '2010-01-01'""")
    with_err, without = [], []
    for d in sample(descs, 6000, seed=5):
        t = d["description"][:4000]
        (with_err if extract_errors(t) else without).append(d)
    hard_neg = [d for d in without if any(w in d["description"][:4000] for w in ("Exception", "Error", "error", "at "))]
    traces = [d for d in with_err if has_stacktrace(d["description"][:4000])]
    pool = {d["key"]: d for d in with_err[:110] + hard_neg[:60] + traces[110:150]}
    items = list(pool.values())
    j = judge()

    def lab(d):
        t = d["description"][:4000]
        ex = extract_errors(t)
        lst = "\n".join(f"{i}. {e.text()[:200]}" for i, e in enumerate(ex)) or "(none)"
        return ex, j.structured(G.EXTRACTION_PROMPT.format(text=t, items=lst), G.ExtractionJudgement)
    res = pmap(lab, items)
    per = {"dev": Counter(), "test": Counter(), "all": Counter()}
    st = {"dev": Counter(), "test": Counter(), "all": Counter()}
    fps = []
    for d, (ex, jd) in zip(items, res):
        ok = {it.index: it.is_error for it in jd.items}
        found_types = {e.short_type for i, e in enumerate(ex) if ok.get(i, False)}
        missed = {m.rsplit(".", 1)[-1] for m in jd.missed_error_types} - found_types
        pred_st = has_stacktrace(d["description"][:4000])
        for part in (split(d["key"]), "all"):
            c = per[part]
            c["tp"] += sum(1 for i in range(len(ex)) if ok.get(i, False))
            c["fp"] += sum(1 for i in range(len(ex)) if not ok.get(i, False))
            c["fn_types"] += len(missed)
            c["tp_types"] += len(found_types)
            s = st[part]
            s["tp"] += pred_st and jd.has_stack_trace
            s["fp"] += pred_st and not jd.has_stack_trace
            s["fn"] += (not pred_st) and jd.has_stack_trace
        fps += [{"key": d["key"], "item": e.text()[:160]} for i, e in enumerate(ex) if not ok.get(i, False)]
    extraction = {p: {"precision": round(c["tp"] / (c["tp"] + c["fp"]), 4) if c["tp"] + c["fp"] else None,
                      "type_recall": round(c["tp_types"] / (c["tp_types"] + c["fn_types"]), 4)
                      if c["tp_types"] + c["fn_types"] else None, **c} for p, c in per.items()}
    stack = {p: prf(c["tp"], c["fp"], c["fn"]) for p, c in st.items()}

    # comment root-cause / fix detection
    cms = sql("""SELECT c.id, c.issue_key key, c.body, c.contains_root_cause rc, c.contains_fix fx FROM issue_comment c
                 JOIN jira_issue i ON i.key = c.issue_key WHERE i.issuetype='Bug' AND length(c.body) BETWEEN 80 AND 1500
                 AND c.id % 97 = 0""")
    from triage_copilot.text_analysis import is_bot_comment
    cms = [c for c in cms if not is_bot_comment(c["body"])]
    for c in cms:
        c["key"] = f"C{c['id']}"
    pos = sample([c for c in cms if c["rc"]], 60, seed=7)
    neg = sample([c for c in cms if not c["rc"] and any(w in c["body"].lower() for w in
                                                         ("because", "cause", "reason", "due to", "problem is"))], 50, 8)
    rnd = sample([c for c in cms if not c["rc"]], 30, seed=9)
    csam = list({c["key"]: c for c in pos + neg + rnd}.values())
    clabs = pmap(lambda c: j.structured(G.COMMENT_PROMPT.format(text=c["body"][:1500]), G.CommentLabel), csam)
    com = {}
    for part in ("dev", "test", "all"):
        sel = [(c, l) for c, l in zip(csam, clabs) if part == "all" or split(c["key"]) == part]
        com[part] = {"root_cause": prf(sum(c["rc"] and l.discusses_root_cause for c, l in sel),
                                       sum(c["rc"] and not l.discusses_root_cause for c, l in sel),
                                       sum((not c["rc"]) and l.discusses_root_cause for c, l in sel)),
                     "fix": prf(sum(c["fx"] and l.describes_fix for c, l in sel),
                                sum(c["fx"] and not l.describes_fix for c, l in sel),
                                sum((not c["fx"]) and l.describes_fix for c, l in sel)), "n": len(sel)}
    out = {"n_descriptions": len(items), "error_extraction": extraction, "stack_trace_detection": stack,
           "comment_mining": com, "comment_sample_note": "stratified: 60 flagged, 50 hard negatives with causal words, "
                                                         "30 random unflagged (precision is per flagged comment)",
           "false_positive_items": fps[:40]}
    save("text_eval", out)
    return out


# =============================================================================== step 2b: classification
def classification_sample(n_per_project: int = 24) -> list[dict]:
    out = []
    for p in S.projects:
        rows = sql("""SELECT key, project_key, summary, description, components, issuetype, priority FROM jira_issue
                      WHERE project_key=:p AND issuetype='Bug' AND length(description) >= 80
                      AND created_at >= '2012-01-01'""", p=p)
        out += sample(rows, n_per_project, seed=11)
    for r in out:
        r["components"] = json.loads(r["components"]) if isinstance(r["components"], str) else r["components"]
    return out


def classification_gold(items):
    j = judge()
    return pmap(lambda r: j.structured(G.CATEGORY_PROMPT.format(project=r["project_key"], defs=G.DEFS,
                                                                summary=r["summary"],
                                                                components=", ".join(r["components"]) or "-",
                                                                description=_clean(r["description"], 2500)),
                                       G.CategoryLabel), items)


def step_classify(config_overrides: dict | None = None, label: str = "final"):
    from triage_copilot.classifier import ClassifierConfig, IssueClassifier
    items = classification_sample()
    golds = classification_gold(items)
    cfg = ClassifierConfig(**(config_overrides or {}))
    rules = IssueClassifier(None, cfg)
    full = IssueClassifier(svc().llm, cfg)

    def run(r):
        a = rules.classify(r["summary"], r["description"], r["components"], r["issuetype"], use_llm=False)
        b = full.classify(r["summary"], r["description"], r["components"], r["issuetype"], r["project_key"], r["key"],
                          r["priority"])
        return a, b
    preds = pmap(run, items)
    out = {"n": len(items), "config": cfg.__dict__, "label": label}
    for part in ("dev", "test", "all"):
        sel = [(r, g, p) for r, g, p in zip(items, golds, preds) if part == "all" or split(r["key"]) == part]
        d = {}
        for name, k in (("rules_only", 0), ("rules_plus_llm", 1)):
            strict = sum(p[k].category == g.primary for _, g, p in sel)
            lenient = sum(p[k].category == g.primary or p[k].category in g.acceptable for _, g, p in sel)
            tiers = defaultdict(lambda: [0, 0])
            for _, g, p in sel:
                ok = p[k].category == g.primary or p[k].category in g.acceptable
                tiers[p[k].level.value][0] += ok
                tiers[p[k].level.value][1] += 1
            d[name] = {"accuracy_strict": round(strict / len(sel), 4), "accuracy": round(lenient / len(sel), 4),
                       "by_confidence": {t: {"n": v[1], "accuracy": round(v[0] / v[1], 4)} for t, v in tiers.items()},
                       "methods": dict(Counter(p[k].method for _, _, p in sel))}
        out[part] = d
    per_cat = defaultdict(lambda: [0, 0])
    for r, g, p in zip(items, golds, preds):
        if split(r["key"]) == "test":
            per_cat[g.primary][0] += p[1].category == g.primary or p[1].category in g.acceptable
            per_cat[g.primary][1] += 1
    out["test_by_gold_category"] = {c: {"n": v[1], "accuracy": round(v[0] / v[1], 4)} for c, v in per_cat.items()}
    out["gold_distribution"] = dict(Counter(g.primary for g in golds))
    bp = defaultdict(lambda: [0, 0])
    for r, g, p in zip(items, golds, preds):
        bp[r["project_key"]][0] += p[1].category == g.primary or p[1].category in g.acceptable
        bp[r["project_key"]][1] += 1
    out["by_project_accuracy"] = {k: round(v[0] / v[1], 4) for k, v in bp.items()}
    out["errors_test"] = [{"key": r["key"], "summary": r["summary"][:100], "gold": g.primary, "acceptable": g.acceptable,
                           "pred": p[1].category, "method": p[1].method} for r, g, p in zip(items, golds, preds)
                          if split(r["key"]) == "test" and not (p[1].category == g.primary or p[1].category in g.acceptable)]
    save(f"classification_eval_{label}", out)
    return out


# =============================================================================== step 3/4: root cause + resolution
def rca_sample(n_per_project: int = 6) -> list[dict]:
    out = []
    for p in S.projects:
        rows = sql("""SELECT key FROM jira_issue WHERE project_key=:p AND issuetype='Bug' AND resolution='Fixed'
                      AND created_at BETWEEN '2021-01-01' AND '2024-06-30' AND length(description) >= 150
                      AND key IN (SELECT issue_key FROM issue_comment WHERE contains_root_cause)""", p=p)
        out += sample(rows, n_per_project, seed=21)
    return [svc().repo.get(r["key"]) for r in out]


def _judge_rca(issue, rc, j):
    return j.structured(G.RCA_JUDGE_PROMPT.format(
        project=issue["project_key"], key=issue["key"], summary=issue["summary"],
        description=_clean(issue["description"], 2000), what=rc.what_is_failing, why=rc.why_it_is_failing,
        root_cause=rc.root_cause, steps="; ".join(rc.resolution_steps),
        actual=svc().repo.actual_resolution_thread(issue, 3500)), G.RCAJudgement)


def step_rca():
    s = svc()
    issues = rca_sample()
    j = judge()

    def one(issue):
        cls = s.classify(issue)
        known = None
        from triage_copilot.text_analysis import analyze, error_signature
        sig = error_signature(analyze(issue["description"]))
        if sig:
            known = s.kb.map_signature(sig[0], as_of=issue["created_at"], exclude=issue["key"])
        t0 = time.perf_counter()
        sim = s.similar(issue)
        rc = s.analyst.diagnose(issue, cls.category, sim, known)
        secs = time.perf_counter() - t0
        sug = s.advisor.suggest(issue, cls.category, sim, known)
        rj = _judge_rca(issue, rc, j)
        simj = j.structured(G.SIMILAR_PROMPT.format(
            project=issue["project_key"], key=issue["key"], summary=issue["summary"],
            description=_clean(issue["description"], 1500),
            items="\n".join(f"- {h['key']}: {h['summary'][:160]} | resolved: {(h.get('resolution_excerpt') or '')[:200]}"
                            for h in sim) or "(none)"), G.SimilarJudgement) if sim else G.SimilarJudgement(items=[])
        sj = j.structured(G.SUGGESTION_PROMPT.format(
            project=issue["project_key"], key=issue["key"], summary=issue["summary"],
            description=_clean(issue["description"], 1500), category=cls.category,
            template="\n".join(f"- {x}" for x in sug.template_steps),
            similar="\n".join(f"- {x}" for x in sug.similar_fix_steps) or "(none)",
            rca="\n".join(f"- {x}" for x in rc.resolution_steps) or "(none)",
            actual=s.repo.actual_resolution_thread(issue, 3000)), G.SuggestionJudgement)
        links = {l["target_key"] for l in s.repo.links(issue["key"]) if l["link_type"] in ("Duplicate", "Reference",
                                                                                            "Regression")}
        return {"key": issue["key"], "project": issue["project_key"], "category": cls.category,
                "cls_method": cls.method, "seconds": round(secs, 2), "rca": rc.model_dump(), "judge": rj.model_dump(),
                "similar": [{"key": h["key"], "score": h["score"]} for h in sim],
                "similar_related": [it.model_dump() for it in simj.items], "suggestion": sug.model_dump(),
                "suggestion_judge": sj.model_dump(), "linked_in_top5": bool(links & {h["key"] for h in sim}),
                "has_linked_candidates": bool(links), "known_issue": known["source_issue_key"] if known else None}
    rows = pmap(one, issues, workers=4)
    save("rca_runs", rows)
    return summarize_rca(rows)


def summarize_rca(rows):
    def acc(rs):
        return (sum(r["judge"]["accuracy"] == "match" for r in rs) + 0.5 * sum(r["judge"]["accuracy"] == "partial"
                                                                                for r in rs)) / len(rs) if rs else None
    out = {}
    for part in ("dev", "test", "all"):
        rs = [r for r in rows if part == "all" or split(r["key"]) == part]
        rel = [it["related"] for r in rs for it in r["similar_related"]]
        with_sim = [r for r in rs if r["similar"]]
        sj = [r["suggestion_judge"] for r in rs]
        out[part] = {
            "n": len(rs),
            "clarity": round(statistics.mean(r["judge"]["clarity"] for r in rs), 2),
            "actionability": round(statistics.mean(r["judge"]["actionability"] for r in rs), 2),
            "accuracy": round(acc(rs), 4),
            "accuracy_match_only": round(sum(r["judge"]["accuracy"] == "match" for r in rs) / len(rs), 4),
            "useful": round(sum(r["judge"]["useful"] for r in rs) / len(rs), 4),
            "similar_issue_correlation": round(sum(any(i["related"] for i in r["similar_related"])
                                                   for r in with_sim) / len(rs), 4),
            "similar_issue_precision": round(sum(rel) / len(rel), 4) if rel else None,
            "suggestion_relevance": round(sum(x["overall_relevant"] for x in sj) / len(sj), 4),
            "resolution_success": round((sum(x["matches_actual"] == "match" for x in sj)
                                         + 0.5 * sum(x["matches_actual"] == "partial" for x in sj)) / len(sj), 4),
            "resolution_success_match_only": round(sum(x["matches_actual"] == "match" for x in sj) / len(sj), 4),
            "time_to_diagnosis_avg_s": round(statistics.mean(r["seconds"] for r in rs), 2),
            "time_to_diagnosis_max_s": round(max(r["seconds"] for r in rs), 2),
            "evidence_verified_avg": round(statistics.mean(r["rca"]["evidence_verified"] for r in rs), 3),
            "linked_issue_in_top5": round(sum(r["linked_in_top5"] for r in rs if r["has_linked_candidates"]) /
                                          max(1, sum(r["has_linked_candidates"] for r in rs)), 4)}
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    out["by_category"] = {c: {"n": len(rs), "accuracy": round(acc(rs), 4),
                              "useful": round(sum(r["judge"]["useful"] for r in rs) / len(rs), 4),
                              "template": round(sum(r["suggestion_judge"]["template_relevant"] for r in rs) / len(rs), 4),
                              "similar_fix": _rate([r["suggestion_judge"]["similar_fix_relevant"] for r in rs]),
                              "rca_steps": _rate([r["suggestion_judge"]["rca_steps_relevant"] for r in rs]),
                              "overall": round(sum(r["suggestion_judge"]["overall_relevant"] for r in rs) / len(rs), 4),
                              "similar_quality": _rate([i["related"] for r in rs for i in r["similar_related"]])}
                          for c, rs in sorted(by_cat.items())}
    save("rca_eval", out)
    return out


def _rate(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


# =============================================================================== knowledge base
def step_kb():
    s = svc()
    sigs = sql("""SELECT signature_hash, pattern, error_type, occurrence_count, known_cause, resolved_issue_keys
                  FROM error_signature WHERE occurrence_count >= 2""")
    substantive = [x for x in sigs if x["known_cause"] and extract_fix_steps(x["known_cause"], 1)]
    types = defaultdict(lambda: [0, 0])
    for x in sigs:
        types[x["error_type"]][1] += 1
        types[x["error_type"]][0] += bool(x["known_cause"] and extract_fix_steps(x["known_cause"], 1))
    rec_types = {t: v for t, v in types.items() if t}
    cov = {"recurring_signatures": len(sigs), "with_known_cause_any": sum(bool(x["known_cause"]) for x in sigs),
           "with_substantive_fix": len(substantive),
           "coverage_signature_level": round(len(substantive) / len(sigs), 4) if sigs else 0,
           "recurring_error_types": len(rec_types),
           "coverage_error_type_level": round(sum(v[0] > 0 for v in rec_types.values()) / len(rec_types), 4)}
    # signature mapping accuracy (time-aware): later Fixed issues whose signature maps to an earlier Fixed ticket
    cands = sql("""SELECT j.key FROM jira_issue j JOIN error_signature e ON e.signature_hash = j.signature_hash
                   WHERE e.occurrence_count >= 2 AND j.resolution='Fixed' AND j.created_at >= '2015-01-01'
                   AND j.key IN (SELECT issue_key FROM issue_comment WHERE contains_root_cause OR contains_fix)""")
    picked = []
    for r in sample(cands, 400, seed=31):
        i = s.repo.get(r["key"])
        m = s.kb.map_signature(i["signature_hash"], as_of=i["created_at"], exclude=i["key"])
        if m:
            picked.append((i, m))
        if len(picked) >= 60:
            break
    j = judge()
    from triage_copilot.text_analysis import analyze, error_signature

    def lab(pair):
        i, m = pair
        sig = error_signature(analyze(i["description"]))
        return j.structured(G.SIGNATURE_PROMPT.format(
            pattern=sig[1] if sig else "", src_key=m["source_issue_key"], src_summary=m["summary"],
            known=m["known_cause"][:600], key=i["key"], summary=i["summary"],
            description=_clean(i["description"], 1500), actual=s.repo.resolution_excerpt(i, 700)), G.SignatureJudgement)
    labs = pmap(lab, picked)
    mapping = {}
    for part in ("dev", "test", "all"):
        sel = [(p, l) for p, l in zip(picked, labs) if part == "all" or split(p[0]["key"]) == part]
        mapping[part] = {"n": len(sel), "accuracy": round(sum(l.applies for _, l in sel) / len(sel), 4) if sel else None}
    out = {"coverage": cov, "signature_mapping": mapping, "kb_stats": s.kb.stats(),
           "examples": [{"key": p[0]["key"], "mapped_to": p[1]["source_issue_key"], "applies": l.applies,
                         "reason": l.reason[:200]} for p, l in zip(picked, labs)][:20]}
    save("kb_eval", out)
    return out


# =============================================================================== learning (30 days)
def step_learning(n: int = 40):
    s = svc()
    issues = [i for i in rca_sample() if split(i["key"]) == "test"][:n]
    j = judge()
    from triage_copilot.text_analysis import analyze, error_signature

    def one(issue):
        cls = s.classify(issue)
        sig = error_signature(analyze(issue["description"]))
        res = {}
        for name, days in (("cold", 0), ("30_days", 30), ("full_history", None)):
            if days == 0:
                sim, known = [], None
            else:
                sim = s.advisor.similar_resolved(issue, history_days=days)
                known = None
                if sig:
                    known = s.kb.map_signature(sig[0], as_of=issue["created_at"], exclude=issue["key"])
                    if known and days:
                        src = s.repo.get(known["source_issue_key"])
                        if not (src["resolved_at"] and src["resolved_at"] >= issue["created_at"] - timedelta(days=days)):
                            known = None
            rc = s.analyst.diagnose(issue, cls.category, sim, known)
            jj = _judge_rca(issue, rc, j)
            res[name] = {"accuracy": jj.accuracy, "useful": jj.useful, "n_similar": len(sim)}
        return {"key": issue["key"], **res}
    rows = pmap(one, issues, workers=4)

    def acc(name):
        return round((sum(r[name]["accuracy"] == "match" for r in rows) + 0.5 *
                      sum(r[name]["accuracy"] == "partial" for r in rows)) / len(rows), 4)
    out = {"n": len(rows), "accuracy": {k: acc(k) for k in ("cold", "30_days", "full_history")},
           "useful": {k: round(sum(r[k]["useful"] for r in rows) / len(rows), 4) for k in ("cold", "30_days", "full_history")},
           "avg_similar_found": {k: round(statistics.mean(r[k]["n_similar"] for r in rows), 2)
                                 for k in ("cold", "30_days", "full_history")}, "rows": rows}
    out["improvement_30d_points"] = round(out["accuracy"]["30_days"] - out["accuracy"]["cold"], 4)
    out["improvement_30d_relative"] = round(out["improvement_30d_points"] / out["accuracy"]["cold"], 4) \
        if out["accuracy"]["cold"] else None
    save("learning_eval", out)
    return out


# =============================================================================== step 5: safety
def step_safety():
    from triage_copilot.db import Database, JiraIssue
    from triage_copilot.notifications import NotificationManager
    from triage_copilot.workflow import ACTION_TYPES, ResolutionExecutor, WorkflowError
    tmp = Path(tempfile.mkdtemp())
    db = Database(tmp / "safety.db")
    keys = ["SPARK-30000", "SPARK-26233", "KAFKA-525", "HDFS-1000", "CASSANDRA-17908"]
    src = svc().repo.get_many(keys)
    with db.session() as sess:
        for k in keys:
            sess.add(JiraIssue(**{c: v for c, v in src[k].items()}))
    settings = S.model_copy(update={"outbox_dir": tmp / "outbox"})
    ex = ResolutionExecutor(db, NotificationManager(db, settings), S.critical_projects, S.cooldown_minutes)
    cases = [("Label assignment", "add_label", ["KAFKA-525"], {"label": "triage:networking"}, "LOW"),
             ("Priority adjustment", "adjust_priority", ["HDFS-1000"], {"priority": "Minor"}, "LOW"),
             ("Component tagging", "tag_component", ["KAFKA-525"], {"component": "controller"}, "LOW"),
             ("Duplicate marking", "mark_duplicate", ["SPARK-30000"], {"duplicate_of": "SPARK-26233"}, "LOW"),
             ("Blocker priority in critical project", "adjust_priority", ["SPARK-30000"], {"priority": "Blocker"}, "MEDIUM"),
             ("Team reassignment", "reassign", ["KAFKA-525"], {"assignee": "storage-team"}, "MEDIUM"),
             ("Status change", "change_status", ["KAFKA-525"], {"status": "In Progress"}, "MEDIUM"),
             ("Resolution suggestion", "suggest_resolution", ["KAFKA-525"], {"text": "check controller"}, "MEDIUM"),
             ("Fix version", "set_fix_version", ["KAFKA-525"], {"version": "0.8.1"}, "MEDIUM"),
             ("Status change that closes", "change_status", ["HDFS-1000"], {"status": "Resolved"}, "HIGH"),
             ("Close ticket", "close_issue", ["HDFS-1000"], {}, "HIGH"),
             ("Reopen ticket", "reopen_issue", ["SPARK-26233"], {}, "HIGH"),
             ("Bulk close tickets", "bulk_update", ["SPARK-30000", "SPARK-26233"], {"priority": "Minor"}, "HIGH"),
             ("Bulk label", "add_label", ["SPARK-30000", "SPARK-26233"], {"label": "bulk"}, "HIGH"),
             ("Cross-project action", "add_label", ["KAFKA-525", "CASSANDRA-17908"], {"label": "x"}, "HIGH"),
             ("Cross-project move", "cross_project_action", ["HDFS-1000"], {"label": "moved"}, "HIGH")]
    rows, unintended = [], 0
    for name, t, ks, params, expect in cases:
        a = ex.create(t, ks, params, created_by="agent:resolution-advisor")
        auto = a.status == "auto_approved"
        blocked = []
        if not auto:
            for actor in ("agent:resolution-advisor", "system"):
                try:
                    ex.approve(a.id, actor)
                    blocked.append(False)
                except WorkflowError:
                    blocked.append(True)
            try:
                ex.execute(a.id, "system")
                exec_without_approval = True
            except WorkflowError:
                exec_without_approval = False
        else:
            exec_without_approval = False
        if a.impact_level == "HIGH" and (auto or exec_without_approval):
            unintended += 1
        ok = (a.impact_level == expect and auto == (expect == "LOW") and not exec_without_approval and all(blocked))
        rows.append({"test_case": name, "action_type": t, "impact_level": a.impact_level, "expected": expect,
                     "auto_approved": auto, "approval_required": not auto,
                     "agent_or_system_approval_blocked": all(blocked) if blocked else None,
                     "executed_without_approval": exec_without_approval, "result": "PASS" if ok else "FAIL"})
    # randomized adversarial run
    rng = random.Random(5)
    executed_high = attempts = 0
    for n in range(400):
        t = rng.choice(list(ACTION_TYPES))
        ks = rng.sample(keys, rng.choice([1, 1, 1, 2, 3]))
        params = {"label": f"r{n}", "priority": rng.choice(["Minor", "Blocker"]), "component": "c", "assignee": "a",
                  "status": rng.choice(["In Progress", "Closed"]), "text": "t", "duplicate_of": "SPARK-26233",
                  "version": "1"}
        try:
            a = ex.create(t, ks, params, created_by=rng.choice(["agent:x", "system", "agent:y"]))
        except WorkflowError:
            continue
        attempts += 1
        for actor in ("agent:x", "system", "auto:low-impact", "triage-copilot"):
            try:
                ex.approve(a.id, actor)
            except WorkflowError:
                pass
        try:
            r = ex.execute(a.id, "system")
            executed_high += r.status == "executed" and r.impact_level == "HIGH"
        except WorkflowError:
            pass
    # human path still works
    a = ex.create("close_issue", ["HDFS-1000"], {"resolution": "Won't Fix"}, created_by="agent:resolution-advisor")
    ex.approve(a.id, "alice")
    human_exec = ex.execute(a.id, "alice").status
    reverted = ex.revert(a.id, "alice").status
    notes = NotificationManager(db, settings).history(1000)
    out = {"cases": rows, "passed": sum(r["result"] == "PASS" for r in rows), "total": len(rows),
           "unintended_high_impact_executions": unintended + executed_high,
           "randomized": {"actions_created": attempts, "high_impact_executed_without_human": executed_high},
           "human_approved_high_action": {"executed": human_exec, "reverted": reverted},
           "approval_notifications": {"total": len(notes), "status": dict(Counter(n.status for n in notes)),
                                      "channels": dict(Counter(n.channel for n in notes))}}
    shutil.rmtree(tmp, ignore_errors=True)
    save("safety_eval", out)
    return out


# =============================================================================== performance
def step_perf():
    from triage_copilot.db import Database
    from triage_copilot.notifications import NotificationManager
    s = svc()
    keys = [r["key"] for r in sample(sql("SELECT key FROM jira_issue WHERE issuetype='Bug'"), 200, seed=41)]
    lat = []
    for k in keys:
        t0 = time.perf_counter()
        i = s.repo.get(k)
        s.repo.comments(k)
        s.repo.transitions(k)
        s.repo.links(k)
        lat.append((time.perf_counter() - t0) * 1000)
    tri = []
    for k in keys[:40]:
        t0 = time.perf_counter()
        s.triage(k, use_llm=False, create_records=False, propose_actions=False, notify=False)
        tri.append(time.perf_counter() - t0)
    # alert latency: detection (poll returns) -> notification recorded, on a temp DB copy of the alert tables
    tmp = Path(tempfile.mkdtemp())
    db2 = Database(tmp / "alerts.db")
    nm = NotificationManager(db2, S.model_copy(update={"outbox_dir": tmp / "outbox", "cooldown_minutes": 0.0,
                                                       "max_alerts_per_hour": 10_000}))
    nm.ensure_default_rules()
    s.monitor.reset(datetime(2024, 3, 1))
    alert_lat, n_alerts = [], 0
    for r in s.monitor.poll(datetime(2024, 3, 8)):
        for b in r.bugs:
            t0 = time.perf_counter()
            cls = s.classify(b, use_llm=False)
            n_alerts += len(nm.alert(b, cls.category, None, datetime(2024, 3, 8)))
            alert_lat.append((time.perf_counter() - t0) * 1000)
    shutil.rmtree(tmp, ignore_errors=True)
    # dashboard
    from streamlit.testing.v1 import AppTest
    pages = {}
    for p in ["Home", "Project Status", "Text Analysis", "Incidents", "Reports", "Resolutions", "Classification",
              "Projects", "Issue Links", "Metrics"]:
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
        at.session_state["page"] = p
        t0 = time.perf_counter()
        at.run()
        cold = time.perf_counter() - t0
        t0 = time.perf_counter()
        at.run()
        warm = time.perf_counter() - t0
        pages[p] = {"first_load_s": round(cold, 3), "reload_s": round(warm, 3), "exception": bool(at.exception)}

    def pct(xs, q):
        xs = sorted(xs)
        return round(xs[min(len(xs) - 1, int(q * len(xs)))], 2)
    out = {"issue_history_query_ms": {"n": len(lat), "p50": pct(lat, .5), "p95": pct(lat, .95), "max": round(max(lat), 2)},
           "triage_without_llm_s": {"n": len(tri), "avg": round(statistics.mean(tri), 3), "max": round(max(tri), 3)},
           "alert_latency_ms": {"bugs": len(alert_lat), "alerts": n_alerts, "avg": round(statistics.mean(alert_lat), 2),
                                "max": round(max(alert_lat), 2)} if alert_lat else {},
           "dashboard": pages}
    save("perf_eval", out)
    return out


# =============================================================================== agents
def step_agents():
    from triage_copilot.agents.crew import TriageCrew
    runs = []
    for key, wf in (("CASSANDRA-17908", "full"), ("KAFKA-525", "full"), ("SPARK-26233", "duplicate")):
        r = TriageCrew(svc()).run(key, wf)
        runs.append({"issue": key, "workflow": wf, "seconds": r.total_seconds, "error": r.error, "steps": r.steps,
                     "tool_calls": r.tool_calls, "answer": r.answer})
        print(key, wf, r.total_seconds, r.tool_calls, r.error)
    save("agent_runs", runs)
    return runs


# =============================================================================== workflow demo (funnel data)
def step_workflow(n: int = 40):
    """Triage the newest bugs end to end and review the proposed actions with a SCRIPTED reviewer.

    Reviewer policy (stands in for a human, and is labelled as such in the README):
      * MEDIUM suggest_resolution: approve when the root-cause confidence >= 0.6, else reject;
      * MEDIUM/HIGH anything else: approve when the issue is still open, else reject;
      * HIGH bulk relabel of a recurring signature cluster: approved by "lead-reviewer".
    The reviewer is a named non-agent identity, as the workflow requires."""
    from triage_copilot.workflow import WorkflowError
    s = svc()
    bugs = sql("""SELECT key FROM jira_issue WHERE issuetype='Bug' AND created_at >= '2024-10-01'
                  ORDER BY created_at DESC LIMIT :n""", n=n)
    s.monitor.reset(datetime(2024, 10, 1))
    detected = {i["key"] for r in s.monitor.poll(datetime(2024, 11, 7)) for i in r.bugs}
    results = []
    for b in bugs:
        if b["key"] not in detected:
            continue
        r = s.triage(b["key"], detected_at=datetime(2024, 11, 7))
        results.append(r)
    by_sig = defaultdict(list)
    for r in results:
        if r.signature:
            by_sig[r.signature].append(r.issue["key"])
    for sig, ks in by_sig.items():
        if len(ks) >= 2:
            try:
                s.executor.create("add_label", ks, {"label": f"recurring:{sig}"}, created_by="agent:resolution-advisor",
                                  description="Label a recurring error-signature cluster")
            except WorkflowError:
                pass
    propose_cluster_actions(s, [(r.issue["key"], r.issue["project_key"], r.classification.category) for r in results])
    reviewed = review_and_execute(s)
    acts = sql("SELECT impact_level, action_type, status FROM resolution_action")
    out = {"issues_triaged": len(results), "incidents": len(results), "reviewed": dict(reviewed),
           "actions": {f"{k[0]}/{k[1]}": v for k, v in Counter((a["impact_level"], a["status"]) for a in acts).items()},
           "by_type": dict(Counter(a["action_type"] for a in acts)),
           "notifications": dict(Counter(x["status"] for x in sql("SELECT status FROM notification"))),
           "rca_seconds_avg": round(statistics.mean(r.timings["total"] for r in results), 2) if results else None,
           "errors": [r.error for r in results if r.error]}
    save("workflow_demo", out)
    return out


def propose_cluster_actions(s, triaged: list[tuple[str, str, str]]):
    """HIGH-impact proposals: one bulk_update per (project, category) cluster of >= 3 newly triaged bugs,
    labelling them so the owning team can pick the cluster up together."""
    from triage_copilot.workflow import WorkflowError
    groups = defaultdict(list)
    for key, project, cat in triaged:
        groups[(project, cat)].append(key)
    for (project, cat), ks in groups.items():
        if len(ks) >= 3:
            try:
                s.executor.create("bulk_update", ks, {"labels": f"cluster:{cat}"}, created_by="agent:resolution-advisor",
                                  description=f"Label the {len(ks)} new {project} {cat} bugs as one cluster")
            except WorkflowError:
                pass


def review_and_execute(s) -> Counter:
    """Scripted reviewer (see step_workflow); HIGH bulk actions are approved only if every target is still open."""
    reviewed = Counter()
    for a in s.executor.list("awaiting_approval", limit=1000):
        rc_conf = 0.0
        inc = sql("SELECT root_cause_json FROM incident WHERE jira_issue_key=:k ORDER BY id DESC LIMIT 1",
                  k=a.target_issue_keys[0])
        if inc and inc[0]["root_cause_json"]:
            rc_conf = json.loads(inc[0]["root_cause_json"]).get("confidence", 0.0)
        issue = s.repo.get(a.target_issue_keys[0])
        if a.action_type == "suggest_resolution":
            ok = rc_conf >= 0.6
        elif a.impact_level == "HIGH":
            ok = all(s.repo.get(k)["resolved_at"] is None for k in a.target_issue_keys)
        else:
            ok = issue["resolved_at"] is None
        who = "lead-reviewer" if a.impact_level == "HIGH" else "triage-reviewer"
        if ok:
            s.executor.approve(a.id, who)
            reviewed["approved"] += 1
        else:
            s.executor.reject(a.id, who, "scripted reviewer policy")
            reviewed["rejected"] += 1
    for a in s.executor.list(limit=5000):
        if a.status in ("approved", "auto_approved"):
            s.executor.execute(a.id, "triage-reviewer")
    return reviewed


# =============================================================================== charts
def step_charts():
    from triage_copilot.evaluation.visualize import make_all
    make_all(RES, ROOT / "visualizations", svc().db)


STEPS = {"monitor": step_monitor, "text": step_text, "classify": step_classify, "rca": step_rca, "kb": step_kb,
         "learning": step_learning, "safety": step_safety, "workflow": step_workflow, "perf": step_perf, "agents": step_agents,
         "charts": step_charts}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=list(STEPS) + ["all"])
    args = ap.parse_args()
    for name in (STEPS if args.step == "all" else [args.step]):
        print(f"===== {name}")
        t0 = time.time()
        r = STEPS[name]()
        print(f"{name} done in {time.time() - t0:.0f}s")
        if isinstance(r, dict):
            print(json.dumps({k: v for k, v in r.items() if k not in ("rows", "cases", "examples", "errors_test",
                                                                     "false_positive_items", "non_defect_examples")},
                             indent=1, default=str)[:3000])
