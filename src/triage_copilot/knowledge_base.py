"""Knowledge base, error-signature mapper and pattern database.

* ErrorSignature rows: one per normalised error signature (exception type +
  normalised message + top application frame), with occurrence counts, the
  projects it appears in, and, once some issue with that signature has been
  resolved as Fixed, its known cause and suggested fix (extracted from that
  ticket's root-cause/fix comments).
* KnowledgeBase rows:
    resolution_pattern  one per Fixed bug that has fix/root-cause comments
    known_issue         one per recurring signature with a known cause
    doc                 the category resolution templates
* Lookups are time-aware (as_of=...), so evaluation and the 30-day learning
  experiment only see knowledge that existed before the issue being triaged.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime

from sqlalchemy import delete, func, insert, select

from .classifier import IssueClassifier
from .db import Database, ErrorSignature, JiraIssue, KnowledgeBase
from .repository import IssueRepository
from .text_analysis import analyze, error_signature


class KnowledgeBaseService:
    def __init__(self, db: Database, repo: IssueRepository, classifier: IssueClassifier | None = None):
        self.db, self.repo = db, repo
        self.classifier = classifier or IssueClassifier(llm=None)

    # ------------------------------------------------------------------ build
    def build_signatures(self, log=print) -> int:
        """(Re)build the error_signature table from every issue that has a signature."""
        with self.db.session() as s:
            rows = s.execute(select(JiraIssue.key, JiraIssue.description, JiraIssue.project_key, JiraIssue.created_at,
                                    JiraIssue.resolved_at, JiraIssue.resolution, JiraIssue.signature_hash,
                                    JiraIssue.summary, JiraIssue.components, JiraIssue.issuetype)
                             .where(JiraIssue.signature_hash.is_not(None))).all()
        groups: dict[str, list] = defaultdict(list)
        for r in rows:
            groups[r.signature_hash].append(r)
        out = []
        for sig, rs in groups.items():
            rs.sort(key=lambda r: r.created_at)
            a = analyze(rs[0].description)
            hp = error_signature(a)
            pattern = hp[1] if hp else sig
            e = a.primary_error
            fixed = [r for r in rs if r.resolution == "Fixed" and r.resolved_at]
            cls = self.classifier.classify_rules(rs[0].summary, rs[0].description, rs[0].components, rs[0].issuetype)
            cause = fix = None
            if fixed and len(rs) >= 2:      # excerpts only for recurring signatures (cost)
                ex = self.repo.resolution_excerpt({"key": fixed[0].key, "resolution": fixed[0].resolution})
                cause, fix = ex, ex
            out.append({"signature_hash": sig, "pattern": pattern[:500],
                        "sample_message": (e.text() if e else "")[:500], "error_type": e.short_type if e else None,
                        "classification": cls.category, "known_cause": cause, "suggested_fix": fix,
                        "first_seen_at": rs[0].created_at, "last_seen_at": rs[-1].created_at,
                        "occurrence_count": len(rs), "projects": sorted({r.project_key for r in rs}),
                        "issue_keys": [r.key for r in rs][:50], "resolved_issue_keys": [r.key for r in fixed][:50],
                        "is_resolved": bool(fixed)})
        with self.db.session() as s:
            s.execute(delete(ErrorSignature))
            for b in range(0, len(out), 5000):
                s.execute(insert(ErrorSignature), out[b:b + 5000])
        log(f"error signatures: {len(out):,} ({sum(o['occurrence_count'] >= 2 for o in out):,} recurring)")
        return len(out)

    def build_entries(self, projects: list[str] | None = None, limit: int | None = None, log=print) -> int:
        """Resolution patterns from Fixed bugs with fix/root-cause comments, + known issues + templates."""
        from .db import IssueComment
        from .resolution import RESOLUTION_TEMPLATES
        with self.db.session() as s:
            q = (select(JiraIssue).where(JiraIssue.issuetype == "Bug", JiraIssue.resolution == "Fixed")
                 .where(JiraIssue.key.in_(select(IssueComment.issue_key).where(IssueComment.contains_root_cause))))
            if projects:
                q = q.where(JiraIssue.project_key.in_(projects))
            issues = s.scalars(q.order_by(JiraIssue.resolved_at).limit(limit)).all()
            issues = [{c.name: getattr(i, c.name) for c in JiraIssue.__table__.columns} for i in issues]
        entries = []
        for i in issues:
            cls = self.classifier.classify_rules(i["summary"], i["description"], i["components"], i["issuetype"])
            a = analyze(i["description"])
            entries.append({"title": i["summary"][:300], "content": self.repo.resolution_excerpt(i),
                            "entry_type": "resolution_pattern", "category": cls.category,
                            "tags_json": [i["project_key"], cls.category] + i["components"][:3],
                            "error_patterns": [e.short_type for e in a.errors[:5] if e.kind == "exception"],
                            "source_issue_key": i["key"], "project_key": i["project_key"],
                            "resolved_at": i["resolved_at"], "is_active": True})
        with self.db.session() as s:
            known = s.scalars(select(ErrorSignature).where(ErrorSignature.occurrence_count >= 2,
                                                           ErrorSignature.known_cause.is_not(None))).all()
            for k in known:
                entries.append({"title": f"Known issue: {k.pattern[:200]}", "content": k.known_cause or "",
                                "entry_type": "known_issue", "category": k.classification,
                                "tags_json": k.projects, "error_patterns": [k.signature_hash, k.error_type or ""],
                                "source_issue_key": (k.resolved_issue_keys or [None])[0],
                                "project_key": (k.projects or [None])[0], "resolved_at": None, "is_active": True})
            for cat, tpl in RESOLUTION_TEMPLATES.items():
                entries.append({"title": f"Resolution template: {cat}", "content": " ".join(tpl), "entry_type": "doc",
                                "category": cat, "tags_json": [cat], "error_patterns": [], "is_active": True})
            s.execute(delete(KnowledgeBase))
            for b in range(0, len(entries), 5000):
                s.execute(insert(KnowledgeBase), entries[b:b + 5000])
        log(f"knowledge base: {len(entries):,} entries")
        return len(entries)

    # ------------------------------------------------------------------ lookups (time-aware)
    def signature_matches(self, signature_hash: str, as_of: datetime | None = None, exclude: str | None = None,
                          fixed_only: bool = True, limit: int = 5) -> list[dict]:
        """Earlier issues with the same error signature (resolved before as_of when fixed_only)."""
        q = select(JiraIssue).where(JiraIssue.signature_hash == signature_hash)
        if fixed_only:
            q = q.where(JiraIssue.resolution == "Fixed")
            if as_of:
                q = q.where(JiraIssue.resolved_at < as_of)
        elif as_of:
            q = q.where(JiraIssue.created_at < as_of)
        if exclude:
            q = q.where(JiraIssue.key != exclude)
        with self.db.session() as s:
            rows = s.scalars(q.order_by(JiraIssue.resolved_at.desc()).limit(limit)).all()
            return [{c.name: getattr(r, c.name) for c in JiraIssue.__table__.columns} for r in rows]

    def map_signature(self, signature_hash: str | None, as_of: datetime | None = None,
                      exclude: str | None = None, index=None, min_semantic: float | None = None) -> dict | None:
        """Signature mapper: known cause + fix from an earlier Fixed issue with the same error signature.

        v1: the most recent such issue. v2 (index given): among up to 50 such issues with a substantive fix
        excerpt, the one whose text is most similar to the new issue (cosine on the issue embeddings), and no
        mapping at all if that similarity is below min_semantic. See ITERATION_LOG."""
        if not signature_hash:
            return None
        if index is None or exclude is None or exclude not in index.pos:
            m = self.signature_matches(signature_hash, as_of, exclude)
            if not m:
                return None
            src, sem = m[0], None
        else:
            from .resolution import extract_fix_steps
            m = [x for x in self.signature_matches(signature_hash, as_of, exclude, limit=50) if x["key"] in index.pos]
            if not m:
                return None
            q = index.vector_for(exclude)
            scored = []
            for x in m:
                exc = self.repo.resolution_excerpt(x)
                if extract_fix_steps(exc, 1):
                    scored.append((float(index.vector_for(x["key"]) @ q), x, exc))
            if not scored:
                return None
            sem, src, _ = max(scored, key=lambda t: t[0])
            if min_semantic is not None and sem < min_semantic:
                return None
        return {"signature_hash": signature_hash, "source_issue_key": src["key"], "summary": src["summary"],
                "known_cause": self.repo.resolution_excerpt(src), "matches": [x["key"] for x in m],
                "semantic": None if sem is None else round(sem, 4)}

    def is_recurring(self, signature_hash: str | None, as_of: datetime, exclude: str | None = None) -> bool:
        if not signature_hash:
            return False
        return bool(self.signature_matches(signature_hash, as_of, exclude, fixed_only=False))

    def search(self, category: str | None = None, error_type: str | None = None, entry_type: str | None = None,
               as_of: datetime | None = None, limit: int = 5) -> list[dict]:
        q = select(KnowledgeBase).where(KnowledgeBase.is_active)
        if category:
            q = q.where(KnowledgeBase.category == category)
        if entry_type:
            q = q.where(KnowledgeBase.entry_type == entry_type)
        if error_type:
            q = q.where(func.json_array_length(KnowledgeBase.error_patterns) > 0,
                        KnowledgeBase.error_patterns.like(f'%"{error_type}"%'))
        if as_of:
            q = q.where((KnowledgeBase.resolved_at.is_(None)) | (KnowledgeBase.resolved_at < as_of))
        with self.db.session() as s:
            rows = s.scalars(q.order_by(KnowledgeBase.usage_count.desc(), KnowledgeBase.id.desc()).limit(limit)).all()
            return [{c.name: getattr(r, c.name) for c in KnowledgeBase.__table__.columns} for r in rows]

    def stats(self) -> dict:
        with self.db.session() as s:
            by_type = dict(s.execute(select(KnowledgeBase.entry_type, func.count()).group_by(KnowledgeBase.entry_type)).all())
            recurring = s.scalar(select(func.count()).select_from(ErrorSignature)
                                 .where(ErrorSignature.occurrence_count >= 2)) or 0
            covered = s.scalar(select(func.count()).select_from(ErrorSignature)
                               .where(ErrorSignature.occurrence_count >= 2, ErrorSignature.known_cause.is_not(None))) or 0
        return {"entries": by_type, "recurring_signatures": recurring, "recurring_with_known_cause": covered,
                "coverage": covered / recurring if recurring else 0.0}
