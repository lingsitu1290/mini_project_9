"""TriageService: wires the core services and runs the triage pipeline for one issue.

    detect -> text analysis -> classify -> fingerprint / duplicate check
           -> signature mapping (known issue?) -> similar resolved tickets
           -> LLM root cause -> resolution suggestion -> incident + resolution
           -> proposed triage actions (preview; LOW auto-approved) -> alerts

The CrewAI agents call the same methods through their tools; this class is also
the fast path used by the dashboard, the CLI and the evaluation.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from sqlalchemy import func, select

from .classifier import ClassifierConfig, IssueClassifier
from .config import ROOT, Settings, get_settings
from .db import Database, Incident, Resolution
from .knowledge_base import KnowledgeBaseService
from .models import PRIORITY_ORDER, Classification, ResolutionSuggestion, RootCause
from .monitor import IssueMonitor
from .notifications import NotificationManager
from .rca import RootCauseAnalyst
from .reporting import HealthTracker, ReportGenerator
from .repository import IssueRepository
from .resolution import ResolutionAdvisor
from .text_analysis import analyze, error_signature, fingerprint
from .workflow import ResolutionExecutor, WorkflowError

SEVERITY = {"Blocker": "critical", "Critical": "high", "Major": "medium", "Minor": "low", "Trivial": "low"}


@dataclass
class TriageResult:
    issue: dict
    analysis: dict
    classification: Classification
    signature: str | None
    signature_pattern: str | None
    recurring: bool
    known_issue: dict | None
    duplicate_of: dict | None
    similar: list[dict]
    root_cause: RootCause | None
    suggestion: ResolutionSuggestion
    incident_id: str | None = None
    actions: list[dict] = field(default_factory=list)
    notifications: int = 0
    timings: dict = field(default_factory=dict)
    error: str | None = None


class TriageService:
    def __init__(self, settings: Settings | None = None, db: Database | None = None, llm=None, index=None,
                 clock=datetime.utcnow, load_index: bool = True):
        self.settings = s = settings or get_settings()
        self.db = db or Database(s.db_path)
        if llm is None:
            from .llm import LLMClient
            llm = LLMClient(s.llm_model, cache_dir=s.cache_dir / "llm", max_tokens=1500)
        self.llm = llm
        if index is None and load_index and (ROOT / "data" / "index" / "vectors.npy").exists():
            from .similarity import Embedder, SimilarityIndex
            index = SimilarityIndex.load(ROOT / "data" / "index", Embedder(s.embedding_model),
                                         semantic_weight=s.similarity_semantic_weight,
                                         same_project_boost=s.same_project_boost)
        self.index = index
        self.repo = IssueRepository(self.db)
        self.classifier = IssueClassifier(llm, ClassifierConfig(llm_fallback=s.llm_fallback, llm_below=s.llm_fallback_below))
        self.kb = KnowledgeBaseService(self.db, self.repo, IssueClassifier(None))
        self.advisor = ResolutionAdvisor(self.repo, self.index, self.kb, k=s.rca_similar_issues)
        self.analyst = RootCauseAnalyst(llm, self.repo, comment_hours=s.rca_comment_hours, max_comments=s.rca_max_comments)
        self.notifier = NotificationManager(self.db, s, clock=clock)
        self.executor = ResolutionExecutor(self.db, self.notifier, s.critical_projects, s.cooldown_minutes, clock=clock)
        self.monitor = IssueMonitor(self.db, s.projects)
        self.health = HealthTracker(self.db, s.projects)
        self.reports = ReportGenerator(self.db, self.health, llm)
        self.clock = clock

    # ------------------------------------------------------------------ building blocks
    def classify(self, issue: dict, use_llm: bool | None = None) -> Classification:
        return self.classifier.classify(issue["summary"], issue.get("description"), issue.get("components"),
                                        issue.get("issuetype"), issue["project_key"], issue["key"],
                                        issue.get("priority"), use_llm=use_llm)

    def similar(self, issue: dict, k: int | None = None) -> list[dict]:
        return self.advisor.similar_resolved(issue, k=k or self.settings.rca_similar_issues)

    def find_duplicate(self, issue: dict) -> dict | None:
        """Earlier issue that is near-identical: same fingerprint, or cosine >= duplicate_threshold."""
        if self.index is None:
            return None
        hits = self.index.search(key=issue["key"], k=3, before=issue["created_at"], project=issue["project_key"])
        fp = fingerprint(issue["summary"], issue.get("description"))
        meta = self.repo.get_many([h["key"] for h in hits])
        for h in hits:
            m = meta.get(h["key"])
            if not m:
                continue
            same_fp = fingerprint(m["summary"], m.get("description")) == fp
            if same_fp or h["semantic"] >= self.settings.duplicate_threshold:
                return {"key": h["key"], "summary": m["summary"], "semantic": h["semantic"],
                        "method": "fingerprint" if same_fp else "similarity", "status": m["status"]}
        return None

    # ------------------------------------------------------------------ pipeline
    def triage(self, key: str, use_llm: bool = True, create_records: bool = True, propose_actions: bool = True,
               notify: bool = True, detected_at: datetime | None = None) -> TriageResult:
        t0 = time.perf_counter()
        timings = {}
        issue = self.repo.get(key)
        if issue is None:
            raise KeyError(key)
        a = analyze(issue.get("description"))
        timings["text_analysis"] = time.perf_counter() - t0
        cls = self.classify(issue, use_llm=use_llm)
        timings["classify"] = time.perf_counter() - t0
        sig = error_signature(a)
        sig_hash, sig_pat = (sig if sig else (None, None))
        known = self.kb.map_signature(sig_hash, as_of=issue["created_at"], exclude=key)
        recurring = self.kb.is_recurring(sig_hash, issue["created_at"], exclude=key)
        dup = self.find_duplicate(issue)
        similar = self.similar(issue)
        timings["retrieval"] = time.perf_counter() - t0
        rc, err = None, None
        if use_llm:
            try:
                rc = self.analyst.diagnose(issue, cls.category, similar, known)
            except Exception as exc:          # LLM outage: triage still returns rules + similar issues
                err = f"root cause analysis failed: {type(exc).__name__}: {exc}"
        timings["root_cause"] = time.perf_counter() - t0
        sug = self.advisor.suggest(issue, cls.category, similar, known)
        res = TriageResult(issue=issue, analysis={"errors": [e.text()[:200] for e in a.errors[:8]],
                                                  "has_stacktrace": a.has_stacktrace, "config_keys": a.config_keys},
                           classification=cls, signature=sig_hash, signature_pattern=sig_pat, recurring=recurring,
                           known_issue=known, duplicate_of=dup, similar=similar, root_cause=rc, suggestion=sug,
                           error=err)
        if create_records:
            res.incident_id = self._record(res, detected_at)
        if propose_actions:
            res.actions = self._propose(res)
        if notify:
            res.notifications = len(self.notifier.alert(issue, cls.category, rc.root_cause if rc else None,
                                                        detected_at or issue["created_at"]))
        timings["total"] = time.perf_counter() - t0
        res.timings = {k: round(v, 3) for k, v in timings.items()}
        return res

    def _record(self, r: TriageResult, detected_at: datetime | None) -> str:
        with self.db.session() as s:
            n = (s.scalar(select(func.count()).select_from(Incident)) or 0) + 1
            inc = Incident(external_id=f"INC-{n:03d}", title=r.issue["summary"][:300],
                           description=(r.issue.get("description") or "")[:2000],
                           severity=SEVERITY.get(r.issue.get("priority") or "", "medium"), status="open",
                           source_project=r.issue["project_key"], detected_at=detected_at or self.clock(),
                           root_cause=r.root_cause.root_cause if r.root_cause else None,
                           root_cause_json=r.root_cause.model_dump() if r.root_cause else None,
                           classification=r.classification.category, error_signature=r.signature,
                           is_recurring=r.recurring, jira_issue_key=r.issue["key"])
            s.add(inc)
            s.flush()
            steps = (r.root_cause.resolution_steps if r.root_cause else []) + r.suggestion.similar_fix_steps + \
                r.suggestion.template_steps
            s.add(Resolution(external_id=f"RES-{n:03d}", incident_id=inc.id, title=r.suggestion.title,
                             description=r.root_cause.root_cause if r.root_cause else None, steps_json=steps[:10],
                             priority=r.issue.get("priority"), confidence=r.suggestion.confidence,
                             based_on_issues=r.suggestion.based_on_issues))
            return inc.external_id

    def _propose(self, r: TriageResult) -> list[dict]:
        key, out = r.issue["key"], []

        def make(t, params, desc):
            try:
                a = self.executor.create(t, [key], params, desc, created_by="agent:resolution-advisor")
                out.append({"id": a.id, "type": t, "impact": a.impact_level, "status": a.status})
                if a.status == "auto_approved" and self.settings.auto_execute_low:
                    self.executor.execute(a.id, actor="auto:low-impact")
                    out[-1]["status"] = "executed"
            except WorkflowError as exc:
                out.append({"type": t, "status": "skipped", "reason": str(exc)})

        if f"triage:{r.classification.category}" not in (r.issue.get("labels") or []):
            make("add_label", {"label": f"triage:{r.classification.category}"},
                 f"Label with category {r.classification.category} ({r.classification.method}, "
                 f"confidence {r.classification.confidence:.2f})")
        if r.duplicate_of:
            make("mark_duplicate", {"duplicate_of": r.duplicate_of["key"]},
                 f"Possible duplicate of {r.duplicate_of['key']} ({r.duplicate_of['method']}, "
                 f"cos {r.duplicate_of['semantic']:.2f})")
        corrupt = any(w in (r.issue["summary"] or "").lower() for w in ("data loss", "corrupt", "lost data"))
        if corrupt and PRIORITY_ORDER.get(r.issue.get("priority") or "", 0) < PRIORITY_ORDER["Critical"]:
            make("adjust_priority", {"priority": "Critical"}, "Data loss/corruption reports are Critical")
        if r.root_cause or r.suggestion.similar_fix_steps:
            text = "Triage copilot suggestion:\n" + ((r.root_cause.root_cause + "\n") if r.root_cause else "") + \
                "\n".join(f"- {s}" for s in ((r.root_cause.resolution_steps if r.root_cause else []) +
                                             r.suggestion.similar_fix_steps)[:6])
            make("suggest_resolution", {"text": text}, "Post the suggested resolution as a comment")
        return out


def default_service(**kw) -> TriageService:
    return TriageService(**kw)


__all__ = ["TriageService", "TriageResult", "default_service", "Path"]
