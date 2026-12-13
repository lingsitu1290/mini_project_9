"""Project Health Tracker + Reporting Agent's report generator.

Health metrics per project over a period (computed in SQL, so they are fast on
265k issues): new issues, bug rate, resolved bugs, median time to resolution,
open-bug backlog, high-priority share, top categories and error types, the
share of bugs whose error signature was already known (recurring), and
knowledge-base coverage. A 0-100 health score combines them.
"""
from __future__ import annotations

import statistics
from collections import Counter
from datetime import datetime, timedelta

from sqlalchemy import func, select

from .db import Database, ErrorSignature, JiraIssue, Report
from .text_analysis import analyze


class HealthTracker:
    def __init__(self, db: Database, projects: list[str]):
        self.db, self.projects = db, projects

    def project_metrics(self, project: str, start: datetime, end: datetime) -> dict:
        with self.db.session() as s:
            rows = s.execute(select(JiraIssue.issuetype, JiraIssue.priority, JiraIssue.created_at,
                                    JiraIssue.resolved_at, JiraIssue.resolution, JiraIssue.classification,
                                    JiraIssue.signature_hash, JiraIssue.description)
                             .where(JiraIssue.project_key == project, JiraIssue.created_at > start,
                                    JiraIssue.created_at <= end)).all()
            open_bugs = s.scalar(select(func.count()).select_from(JiraIssue).where(
                JiraIssue.project_key == project, JiraIssue.issuetype == "Bug", JiraIssue.created_at <= end,
                (JiraIssue.resolved_at.is_(None)) | (JiraIssue.resolved_at > end))) or 0
            sigs = [r.signature_hash for r in rows if r.signature_hash]
            known = set()
            if sigs:
                for chunk in range(0, len(sigs), 900):
                    known |= {h for (h,) in s.execute(select(ErrorSignature.signature_hash).where(
                        ErrorSignature.signature_hash.in_(sigs[chunk:chunk + 900]), ErrorSignature.is_resolved,
                        ErrorSignature.first_seen_at < start))}
        bugs = [r for r in rows if r.issuetype == "Bug"]
        res_days = [(r.resolved_at - r.created_at).total_seconds() / 86400 for r in bugs
                    if r.resolved_at and r.resolved_at <= end + timedelta(days=3650)]
        cats = Counter(r.classification for r in bugs if r.classification)
        errs = Counter()
        for r in bugs:
            if r.signature_hash and (e := analyze(r.description).primary_error):
                errs[e.short_type] += 1
        bug_sigs = [r.signature_hash for r in bugs if r.signature_hash]
        m = {"project": project, "period_start": start.isoformat(), "period_end": end.isoformat(),
             "new_issues": len(rows), "new_bugs": len(bugs),
             "bug_rate": round(len(bugs) / len(rows), 3) if rows else 0.0,
             "high_priority_bugs": sum(r.priority in ("Blocker", "Critical") for r in bugs),
             "resolved_bugs": len(res_days), "fixed_bugs": sum(r.resolution == "Fixed" for r in bugs),
             "median_resolution_days": round(statistics.median(res_days), 1) if res_days else None,
             "open_bug_backlog": open_bugs, "top_categories": cats.most_common(5),
             "top_errors": errs.most_common(5), "bugs_with_error_signature": len(bug_sigs),
             "recurring_share": round(sum(h in known for h in bug_sigs) / len(bug_sigs), 3) if bug_sigs else 0.0}
        m["health_score"] = self.health_score(m)
        return m

    @staticmethod
    def health_score(m: dict) -> float:
        """0-100: higher is healthier. Penalises high bug rate, slow resolution, high-priority share."""
        if not m["new_issues"]:
            return 100.0
        bug_pen = 30 * m["bug_rate"]
        hp_pen = 25 * (m["high_priority_bugs"] / m["new_bugs"]) if m["new_bugs"] else 0
        days = m["median_resolution_days"] if m["median_resolution_days"] is not None else 60
        speed_pen = 25 * min(1.0, days / 60)
        fix_bonus = 20 * (m["fixed_bugs"] / m["new_bugs"]) if m["new_bugs"] else 20
        return round(max(0.0, min(100.0, 100 - bug_pen - hp_pen - speed_pen - (20 - fix_bonus))), 1)

    def compare(self, start: datetime, end: datetime) -> list[dict]:
        return [self.project_metrics(p, start, end) for p in self.projects]


class ReportGenerator:
    def __init__(self, db: Database, health: HealthTracker, llm=None):
        self.db, self.health, self.llm = db, health, llm

    def generate(self, report_type: str, end: datetime, project: str | None = None, save: bool = True) -> dict:
        days = 1 if report_type == "daily" else 7
        start = end - timedelta(days=days)
        projects = [project] if project else self.health.projects
        metrics = [self.health.project_metrics(p, start, end) for p in projects]
        lines = [f"# {report_type.title()} triage report: {start:%Y-%m-%d} to {end:%Y-%m-%d}", "",
                 "| Project | New | Bugs | Bug rate | High-prio | Fixed | Median days to resolve | Open backlog | "
                 "Recurring | Health |", "|---|---|---|---|---|---|---|---|---|---|"]
        for m in sorted(metrics, key=lambda m: m["health_score"]):
            lines.append(f"| {m['project']} | {m['new_issues']} | {m['new_bugs']} | {m['bug_rate']:.0%} | "
                         f"{m['high_priority_bugs']} | {m['fixed_bugs']} | {m['median_resolution_days']} | "
                         f"{m['open_bug_backlog']} | {m['recurring_share']:.0%} | {m['health_score']} |")
        worst = min(metrics, key=lambda m: m["health_score"]) if metrics else None
        cats = Counter()
        for m in metrics:
            cats.update(dict(m["top_categories"]))
        summary = (f"{sum(m['new_bugs'] for m in metrics)} new bugs across {len(metrics)} projects; "
                   f"most common categories: {', '.join(c for c, _ in cats.most_common(3)) or 'none'}; "
                   + (f"lowest health: {worst['project']} ({worst['health_score']})." if worst else ""))
        lines += ["", "**Summary.** " + summary]
        for m in metrics:
            if m["top_errors"]:
                lines.append(f"- {m['project']} top errors: " + ", ".join(f"{e} ({n})" for e, n in m["top_errors"]))
        content = "\n".join(lines)
        title = f"{report_type.title()} report {end:%Y-%m-%d}" + (f" ({project})" if project else "")
        out = {"title": title, "content": content, "summary": summary, "metrics": metrics,
               "period_start": start, "period_end": end}
        if save:
            with self.db.session() as s:
                s.add(Report(report_type=report_type, title=title, content=content, summary=summary,
                             period_start=start, period_end=end, metrics_json={"projects": metrics},
                             project_key=project))
        return out
