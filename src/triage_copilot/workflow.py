"""Resolution Executor: 12 triage action types with impact-based approval.

Lifecycle (state machine):

    create ──preview──► pending ─┬─ LOW ──────────────► auto_approved ─┐
                                 └─ MEDIUM/HIGH ─notify─► awaiting_approval
                                        approve(human) ─► approved ─────┤
                                        reject(human)  ─► rejected      │
    execute ◄───────────────────────────────────────────────────────────┘
       ├─ still relevant? (fields unchanged since preview) ─ no ─► failed (stale)
       ├─ apply ─► executed (revert data stored)                 └► revert ─► reverted
       └─ error ─► failed

Safety rules (spec Challenge 5, pitfall #2):
  * only auto_approved / approved actions can execute; everything else raises;
  * HIGH impact always needs a *human* approver (not an agent, not the system,
    not the action's creator); MEDIUM needs any human approval;
  * impact is escalated, never lowered, by: several target issues (bulk), several
    projects or a project different from the issue's own (cross-project), closing
    or reopening, and Blocker/Critical priority changes in critical projects;
  * cooldown: an identical action on the same issue within cooldown_minutes is
    rejected (no spam), and every step is written to the audit log.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from enum import Enum

from sqlalchemy import select

from .db import AuditLog, Database, IssueComment, IssueLink, JiraIssue, ResolutionAction


class Impact(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


ORDER = {Impact.LOW: 0, Impact.MEDIUM: 1, Impact.HIGH: 2}

# action type -> (base impact, fields it changes, description)
ACTION_TYPES: dict[str, tuple[Impact, list[str], str]] = {
    "adjust_priority":    (Impact.LOW, ["priority"], "Change the issue priority"),
    "add_label":          (Impact.LOW, ["labels"], "Add a label"),
    "tag_component":      (Impact.LOW, ["components"], "Add a component"),
    "mark_duplicate":     (Impact.LOW, ["labels"], "Link as duplicate of an earlier issue (does not close it)"),
    "reassign":           (Impact.MEDIUM, ["assignee"], "Reassign to another person/team"),
    "suggest_resolution": (Impact.MEDIUM, [], "Post a resolution suggestion as a comment"),
    "change_status":      (Impact.MEDIUM, ["status"], "Change workflow status (non-closing)"),
    "set_fix_version":    (Impact.MEDIUM, ["labels"], "Target a fix version"),
    "close_issue":        (Impact.HIGH, ["status", "resolution", "resolved_at"], "Close/resolve the issue"),
    "reopen_issue":       (Impact.HIGH, ["status", "resolution", "resolved_at"], "Reopen a closed issue"),
    "bulk_update":        (Impact.HIGH, ["priority", "labels"], "Apply a field change to many issues"),
    "cross_project_action": (Impact.HIGH, ["labels"], "Action spanning several projects (e.g. move/link)"),
}
CLOSING = {"Closed", "Resolved", "Done"}
NON_HUMAN = ("agent:", "system", "auto", "triage-copilot", "bot")


class WorkflowError(RuntimeError):
    pass


def is_human(actor: str | None) -> bool:
    return bool(actor) and not actor.lower().startswith(NON_HUMAN)


def assess_impact(action_type: str, target_keys: list[str], target_project: str, issue_projects: list[str],
                  params: dict, critical_projects: list[str]) -> tuple[Impact, list[str]]:
    if action_type not in ACTION_TYPES:
        raise WorkflowError(f"unknown action type {action_type!r}")
    level, reasons = ACTION_TYPES[action_type][0], [f"base impact of {action_type}"]

    def esc(to: Impact, why: str):
        nonlocal level
        if ORDER[to] > ORDER[level]:
            level = to
        reasons.append(why)

    if len(target_keys) > 1:
        esc(Impact.HIGH, f"bulk: {len(target_keys)} issues")
    projects = set(issue_projects) | {target_project}
    if len(projects) > 1:
        esc(Impact.HIGH, f"cross-project: {sorted(projects)}")
    if action_type == "change_status" and params.get("status") in CLOSING:
        esc(Impact.HIGH, "status change closes the ticket")
    if action_type == "adjust_priority" and params.get("priority") in ("Blocker", "Critical") and \
            target_project in critical_projects:
        esc(Impact.MEDIUM, f"raises priority to {params.get('priority')} in critical project {target_project}")
    return level, reasons


class ResolutionExecutor:
    def __init__(self, db: Database, notifier=None, critical_projects: list[str] | None = None,
                 cooldown_minutes: float = 5.0, clock=datetime.utcnow):
        self.db, self.notifier = db, notifier
        self.critical = critical_projects or []
        self.cooldown = timedelta(minutes=cooldown_minutes)
        self.clock = clock

    # ------------------------------------------------------------------ helpers
    def _audit(self, s, actor: str, event: str, action: ResolutionAction | None, details: dict | None = None):
        s.add(AuditLog(ts=self.clock(), actor=actor, event=event, action_id=action.id if action else None,
                       issue_key=(action.target_issue_keys or [None])[0] if action else None,
                       details_json=details or {}))

    @staticmethod
    def _snapshot(i: JiraIssue, fields: list[str]) -> dict:
        snap = {}
        for f in fields:
            v = getattr(i, f)
            snap[f] = v.isoformat() if isinstance(v, datetime) else (list(v) if isinstance(v, list) else v)
        return snap

    def _after(self, action_type: str, before: dict, params: dict) -> dict:
        after = dict(before)
        if action_type in ("adjust_priority", "bulk_update") and "priority" in params:
            after["priority"] = params["priority"]
        if action_type in ("add_label", "bulk_update", "cross_project_action", "set_fix_version", "mark_duplicate"):
            label = params.get("label") or (f"fix-version:{params['version']}" if "version" in params else None) or \
                (f"duplicate-of:{params['duplicate_of']}" if "duplicate_of" in params else None)
            if label and "labels" in after:
                after["labels"] = sorted(set(after.get("labels") or []) | {label})
        if action_type == "tag_component":
            after["components"] = sorted(set(after.get("components") or []) | {params["component"]})
        if action_type == "reassign":
            after["assignee"] = params["assignee"]
        if action_type == "change_status":
            after["status"] = params["status"]
        if action_type == "close_issue":
            after.update(status="Closed", resolution=params.get("resolution", "Fixed"),
                         resolved_at=self.clock().isoformat())
        if action_type == "reopen_issue":
            after.update(status="Reopened", resolution=None, resolved_at=None)
        return after

    # ------------------------------------------------------------------ create (preview)
    def create(self, action_type: str, target_issue_keys: list[str], params: dict | None = None,
               description: str = "", created_by: str = "agent:resolution-advisor",
               resolution_id: int | None = None, target_project: str | None = None) -> ResolutionAction:
        params = params or {}
        if not target_issue_keys:
            raise WorkflowError("an action needs at least one target issue")
        with self.db.session() as s:
            issues = s.scalars(select(JiraIssue).where(JiraIssue.key.in_(target_issue_keys))).all()
            if len(issues) != len(set(target_issue_keys)):
                missing = set(target_issue_keys) - {i.key for i in issues}
                raise WorkflowError(f"unknown issues: {sorted(missing)}")
            projects = sorted({i.project_key for i in issues})
            tproj = target_project or projects[0]
            level, reasons = assess_impact(action_type, target_issue_keys, tproj, projects, params, self.critical)
            now = self.clock()
            # cooldown: same type + same targets + same params recently -> refuse
            recent = s.scalars(select(ResolutionAction).where(
                ResolutionAction.action_type == action_type, ResolutionAction.created_at >= now - self.cooldown,
                ResolutionAction.status.notin_(["rejected"]))).all()
            for r in recent:
                if sorted(r.target_issue_keys) == sorted(target_issue_keys) and r.params_json == params:
                    raise WorkflowError(f"cooldown: identical action #{r.id} created {r.created_at:%H:%M:%S}")
            fields = ACTION_TYPES[action_type][1]
            preview = {}
            for i in issues:
                before = self._snapshot(i, fields)
                preview[i.key] = {"before": before, "after": self._after(action_type, before, params)}
            if action_type == "suggest_resolution":
                for k in preview:
                    preview[k]["comment"] = params.get("text", "")[:2000]
            a = ResolutionAction(resolution_id=resolution_id, action_type=action_type,
                                 description=description or ACTION_TYPES[action_type][2], target_project=tproj,
                                 target_issue_keys=list(target_issue_keys), params_json=params,
                                 impact_level=level.value, impact_reasons=reasons, status="pending",
                                 preview_json=preview, created_at=now, created_by=created_by)
            s.add(a)
            s.flush()
            self._audit(s, created_by, "created", a, {"impact": level.value, "reasons": reasons})
            if level == Impact.LOW:
                a.status, a.approved_at, a.approved_by = "auto_approved", now, "auto:low-impact"
                self._audit(s, "auto:low-impact", "auto_approved", a)
            else:
                a.status = "awaiting_approval"
                self._audit(s, "system", "approval_requested", a)
            aid = a.id
        a = self.get(aid)
        if a.status == "awaiting_approval" and self.notifier:
            self.notifier.approval_request(a)
        return a

    # ------------------------------------------------------------------ approval
    def get(self, action_id: int) -> ResolutionAction:
        with self.db.session() as s:
            a = s.get(ResolutionAction, action_id)
            if a is None:
                raise WorkflowError(f"no action #{action_id}")
            return a

    def approve(self, action_id: int, approver: str) -> ResolutionAction:
        with self.db.session() as s:
            a = s.get(ResolutionAction, action_id)
            if a.status != "awaiting_approval":
                raise WorkflowError(f"action #{action_id} is {a.status}, not awaiting approval")
            if not is_human(approver):
                self._audit(s, approver, "approval_denied", a, {"why": "approver is not a human"})
                raise WorkflowError(f"{approver!r} cannot approve: approvals must come from a human")
            if a.impact_level == Impact.HIGH.value and approver == a.created_by:
                raise WorkflowError("HIGH-impact actions need a second person: creator cannot approve")
            a.status, a.approved_at, a.approved_by = "approved", self.clock(), approver
            self._audit(s, approver, "approved", a)
        return self.get(action_id)

    def reject(self, action_id: int, approver: str, reason: str = "") -> ResolutionAction:
        with self.db.session() as s:
            a = s.get(ResolutionAction, action_id)
            if a.status not in ("awaiting_approval", "auto_approved", "approved"):
                raise WorkflowError(f"action #{action_id} is {a.status}")
            a.status, a.error_message = "rejected", reason or None
            self._audit(s, approver, "rejected", a, {"reason": reason})
        return self.get(action_id)

    # ------------------------------------------------------------------ execute / revert
    def execute(self, action_id: int, actor: str = "system") -> ResolutionAction:
        with self.db.session() as s:
            a = s.get(ResolutionAction, action_id)
            if a.status not in ("approved", "auto_approved"):
                self._audit(s, actor, "execution_blocked", a, {"status": a.status})
                raise WorkflowError(f"action #{action_id} is {a.status}: only approved actions can execute")
            if a.impact_level == Impact.HIGH.value and not (a.approved_by and is_human(a.approved_by)):
                self._audit(s, actor, "execution_blocked", a, {"why": "HIGH impact without human approval"})
                raise WorkflowError("HIGH-impact action without a human approval cannot execute")
        try:
            result = self._apply(action_id, actor)
        except WorkflowError as exc:
            with self.db.session() as s:
                a = s.get(ResolutionAction, action_id)
                a.status, a.error_message, a.executed_at = "failed", str(exc), self.clock()
                self._audit(s, actor, "execution_failed", a, {"error": str(exc)})
            return self.get(action_id)
        return result

    def _apply(self, action_id: int, actor: str) -> ResolutionAction:
        with self.db.session() as s:
            a = s.get(ResolutionAction, action_id)
            fields = ACTION_TYPES[a.action_type][1]
            issues = {i.key: i for i in s.scalars(select(JiraIssue).where(JiraIssue.key.in_(a.target_issue_keys)))}
            # still relevant? the fields must be unchanged since the preview
            for k, pv in (a.preview_json or {}).items():
                now = self._snapshot(issues[k], fields)
                if now != pv["before"]:
                    raise WorkflowError(f"stale: {k} changed since preview ({now} != {pv['before']})")
            revert, changed = {}, 0
            for k, pv in (a.preview_json or {}).items():
                i = issues[k]
                revert[k] = pv["before"]
                for f, v in pv["after"].items():
                    if f == "resolved_at" and v:
                        v = datetime.fromisoformat(v)
                    if getattr(i, f) != v:
                        setattr(i, f, v)
                        changed += 1
                if a.action_type == "suggest_resolution":
                    s.add(IssueComment(id=-(a.id * 1000 + len(revert)), issue_key=k, author="triage-copilot",
                                       body=pv.get("comment", ""), created_at=self.clock(), contains_fix=False))
                if a.action_type == "mark_duplicate" and a.params_json.get("duplicate_of"):
                    s.add(IssueLink(source_key=k, target_key=a.params_json["duplicate_of"], link_type="Duplicate",
                                    direction="outward", relation="duplicates (triage-copilot)"))
            a.status, a.executed_at, a.revert_json = "executed", self.clock(), revert
            a.execution_result = {"issues": len(revert), "fields_changed": changed}
            self._audit(s, actor, "executed", a, a.execution_result)
        return self.get(action_id)

    def revert(self, action_id: int, actor: str) -> ResolutionAction:
        with self.db.session() as s:
            a = s.get(ResolutionAction, action_id)
            if a.status != "executed" or not a.revert_json:
                raise WorkflowError(f"action #{action_id} cannot be reverted ({a.status})")
            for k, before in a.revert_json.items():
                i = s.scalar(select(JiraIssue).where(JiraIssue.key == k))
                for f, v in before.items():
                    if f == "resolved_at" and v:
                        v = datetime.fromisoformat(v)
                    setattr(i, f, v)
            if a.action_type == "suggest_resolution":
                for c in s.scalars(select(IssueComment).where(IssueComment.id <= -(a.id * 1000),
                                                              IssueComment.id > -(a.id * 1000 + 1000))):
                    s.delete(c)
            if a.action_type == "mark_duplicate":
                for l in s.scalars(select(IssueLink).where(IssueLink.relation == "duplicates (triage-copilot)",
                                                           IssueLink.source_key.in_(a.target_issue_keys))):
                    s.delete(l)
            a.status = "reverted"
            self._audit(s, actor, "reverted", a)
        return self.get(action_id)

    def list(self, status: str | None = None, limit: int = 200) -> list[ResolutionAction]:
        q = select(ResolutionAction)
        if status:
            q = q.where(ResolutionAction.status == status)
        with self.db.session() as s:
            return list(s.scalars(q.order_by(ResolutionAction.id.desc()).limit(limit)))
