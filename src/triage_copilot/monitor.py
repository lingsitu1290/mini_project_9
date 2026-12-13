"""Issue Monitor: timestamp polling over the static dataset.

The dataset is a snapshot, so "now" is a simulated clock. Each poll returns the
issues created in (watermark, now] for each configured project and advances the
per-project watermark stored in monitor_state, exactly like polling JIRA's
`created > -Xm` JQL. Bugs are identified by JIRA's own issuetype == "Bug"
(the spec's recommended filter; evaluation measures how often a "Bug" is
really a defect).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from sqlalchemy import and_, func, select

from .db import Database, JiraIssue, MonitorState
from .repository import issue_dict


@dataclass
class PollResult:
    project: str
    window_start: datetime | None
    window_end: datetime
    new_issues: list[dict] = field(default_factory=list)

    @property
    def bugs(self) -> list[dict]:
        return [i for i in self.new_issues if is_bug(i)]


def is_bug(issue: dict) -> bool:
    return issue.get("issuetype") == "Bug"


class IssueMonitor:
    def __init__(self, db: Database, projects: list[str]):
        self.db, self.projects = db, projects

    def reset(self, start: datetime | None = None) -> None:
        with self.db.session() as s:
            for p in self.projects:
                st = s.get(MonitorState, p) or MonitorState(project_key=p)
                st.watermark, st.last_polled_at, st.issues_seen = start, None, 0
                s.merge(st)

    def watermark(self, project: str) -> datetime | None:
        with self.db.session() as s:
            st = s.get(MonitorState, project)
            return st.watermark if st else None

    def poll(self, now: datetime, projects: list[str] | None = None, limit: int = 5000) -> list[PollResult]:
        out = []
        with self.db.session() as s:
            for p in projects or self.projects:
                st = s.get(MonitorState, p) or MonitorState(project_key=p, issues_seen=0)
                q = select(JiraIssue).where(JiraIssue.project_key == p, JiraIssue.created_at <= now)
                if st.watermark:
                    q = q.where(JiraIssue.created_at > st.watermark)
                rows = s.scalars(q.order_by(JiraIssue.created_at).limit(limit)).all()
                res = PollResult(p, st.watermark, now, [issue_dict(r) for r in rows])
                # advance only to the newest issue actually returned (so a hit limit never skips issues)
                st.watermark = rows[-1].created_at if len(rows) == limit else max(now, st.watermark or now)
                st.last_polled_at = now
                st.issues_seen = (st.issues_seen or 0) + len(rows)
                s.merge(st)
                out.append(res)
        return out

    def expected(self, project: str, start: datetime | None, end: datetime) -> int:
        """Ground truth for a window, straight from SQL (used by the detection-rate evaluation)."""
        with self.db.session() as s:
            q = select(func.count()).select_from(JiraIssue).where(JiraIssue.project_key == project,
                                                                  JiraIssue.created_at <= end)
            if start:
                q = q.where(JiraIssue.created_at > start)
            return s.scalar(q) or 0

    def data_range(self) -> tuple[datetime, datetime]:
        with self.db.session() as s:
            return tuple(s.execute(select(func.min(JiraIssue.created_at), func.max(JiraIssue.created_at))
                                   .where(and_(JiraIssue.project_key.in_(self.projects)))).one())


_REQUEST = __import__("re").compile(
    r"^\s*(?:\[[^\]]+\]\s*)*(?:add|support|allow|implement|introduce|improve|refactor|remove|upgrade|bump|update|"
    r"make|enable|provide|expose|document|clean ?up|deprecate|migrate|rename|move|use|create|expand|extend|"
    r"optimi[sz]e|simplify|reduce|avoid|replace)\b", __import__("re").IGNORECASE)
_DEFECT_WORDS = __import__("re").compile(
    r"(?i)\b(?:fail|fails|failed|failing|failure|error|exception|wrong|incorrect|broken|crash|npe|bug|"
    r"doesn'?t|does not|cannot|can'?t|not work|hang|leak|lost|corrupt|throws?|invalid|missing|regression)\b")


_REQUEST_ANYWHERE = __import__("re").compile(
    r"(?i)\b(?:refactor\w*|clean ?up|cleanups?|enhance\w*|improvements?|coding improvement|unit tests?|"
    r"add (?:a |an |the )?(?:tests?|option|support|config\w*)|should (?:be removed|support|use|track|implement)|"
    r"no need to|nice to have|would be nice|split out|toString)\b")


def looks_like_request(issue: dict, check_description: bool = True) -> bool:
    """A 'Bug' whose summary reads like a feature/improvement/refactoring request and reports no failure.

    v1 (summary starts with a request verb) and v2 (+ request phrases anywhere in the summary, and no
    extracted error in the description) are compared on the dev half of the monitor sample; see ITERATION_LOG."""
    s = issue.get("summary") or ""
    if _DEFECT_WORDS.search(s):
        return False
    if not (_REQUEST.match(s) or _REQUEST_ANYWHERE.search(s)):
        return False
    if check_description:
        from .text_analysis import extract_errors
        if extract_errors((issue.get("description") or "")[:4000]):
            return False
    return True


def looks_like_request_v1(issue: dict) -> bool:
    s = issue.get("summary") or ""
    return bool(_REQUEST.match(s)) and not _DEFECT_WORDS.search(s)
