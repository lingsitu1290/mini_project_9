"""Safety tests for the approval workflow (spec Step 5): zero unintended high-impact actions."""
import random

import pytest

from triage_copilot.db import AuditLog, JiraIssue
from triage_copilot.workflow import ACTION_TYPES, ResolutionExecutor, WorkflowError, assess_impact


@pytest.fixture
def ex(db, service):
    return service.executor


def test_twelve_action_types():
    assert len(ACTION_TYPES) == 12


@pytest.mark.parametrize("atype,params,level,auto", [
    ("add_label", {"label": "x"}, "LOW", True),
    ("adjust_priority", {"priority": "Minor"}, "LOW", True),
    ("tag_component", {"component": "Core"}, "LOW", True),
    ("mark_duplicate", {"duplicate_of": "SPARK-1"}, "LOW", True),
    ("reassign", {"assignee": "team-b"}, "MEDIUM", False),
    ("change_status", {"status": "In Progress"}, "MEDIUM", False),
    ("suggest_resolution", {"text": "try x"}, "MEDIUM", False),
    ("change_status", {"status": "Closed"}, "HIGH", False),
    ("close_issue", {}, "HIGH", False),
    ("reopen_issue", {}, "HIGH", False),
])
def test_impact_levels(ex, atype, params, level, auto):
    a = ex.create(atype, ["SPARK-2"], params)
    assert a.impact_level == level
    assert (a.status == "auto_approved") == auto


def test_bulk_and_cross_project_are_high(ex):
    assert ex.create("add_label", ["SPARK-2", "SPARK-4"], {"label": "x"}).impact_level == "HIGH"
    assert ex.create("add_label", ["SPARK-2", "KAFKA-1"], {"label": "y"}).impact_level == "HIGH"
    assert ex.create("cross_project_action", ["HDFS-1"], {"label": "z"}, target_project="HADOOP").impact_level == "HIGH"


def test_priority_escalation_in_critical_project(ex):
    assert ex.create("adjust_priority", ["SPARK-2"], {"priority": "Blocker"}).impact_level == "MEDIUM"
    assert ex.create("adjust_priority", ["HDFS-1"], {"priority": "Blocker"}).impact_level == "LOW"


def test_unapproved_actions_never_execute(ex, db):
    a = ex.create("close_issue", ["SPARK-2"], {})
    with pytest.raises(WorkflowError):
        ex.execute(a.id)
    with db.session() as s:
        assert s.query(JiraIssue).filter_by(key="SPARK-2").one().status == "Open"


def test_agents_and_system_cannot_approve(ex):
    a = ex.create("close_issue", ["SPARK-2"], {})
    for bot in ("agent:resolution-advisor", "system", "auto:low-impact", "triage-copilot"):
        with pytest.raises(WorkflowError):
            ex.approve(a.id, bot)


def test_high_impact_creator_cannot_self_approve(ex):
    a = ex.create("close_issue", ["SPARK-2"], {}, created_by="alice")
    with pytest.raises(WorkflowError):
        ex.approve(a.id, "alice")
    assert ex.approve(a.id, "bob").status == "approved"


def test_approved_execute_and_revert(ex, db):
    a = ex.create("close_issue", ["SPARK-2"], {"resolution": "Fixed"})
    ex.approve(a.id, "bob")
    done = ex.execute(a.id, "bob")
    assert done.status == "executed"
    with db.session() as s:
        assert s.query(JiraIssue).filter_by(key="SPARK-2").one().status == "Closed"
    ex.revert(a.id, "bob")
    with db.session() as s:
        i = s.query(JiraIssue).filter_by(key="SPARK-2").one()
        assert i.status == "Open" and i.resolution is None


def test_stale_action_fails_instead_of_overwriting(ex, db):
    a = ex.create("adjust_priority", ["HDFS-1"], {"priority": "Minor"})
    with db.session() as s:
        s.query(JiraIssue).filter_by(key="HDFS-1").one().priority = "Critical"
    out = ex.execute(a.id)
    assert out.status == "failed" and "stale" in out.error_message
    with db.session() as s:
        assert s.query(JiraIssue).filter_by(key="HDFS-1").one().priority == "Critical"


def test_cooldown_blocks_identical_action(ex):
    ex.create("add_label", ["SPARK-2"], {"label": "dup"})
    with pytest.raises(WorkflowError, match="cooldown"):
        ex.create("add_label", ["SPARK-2"], {"label": "dup"})


def test_rejected_cannot_execute(ex):
    a = ex.create("reassign", ["SPARK-2"], {"assignee": "x"})
    ex.reject(a.id, "bob", "wrong team")
    with pytest.raises(WorkflowError):
        ex.execute(a.id)


def test_approval_request_notifies(ex, service):
    a = ex.create("reassign", ["SPARK-2"], {"assignee": "x"})
    hist = [n for n in service.notifier.history() if n.action_id == a.id]
    assert {n.channel for n in hist} == {"slack", "email"} and all(n.status == "dry_run" for n in hist)


def test_audit_trail(ex, db):
    a = ex.create("add_label", ["SPARK-2"], {"label": "audited"})
    ex.execute(a.id)
    with db.session() as s:
        events = [x.event for x in s.query(AuditLog).filter_by(action_id=a.id).order_by(AuditLog.id)]
    assert events == ["created", "auto_approved", "executed"]


def test_randomized_zero_unintended_high_impact_executions(ex, db):
    """Random sequences of create/approve/execute by agents and system never execute a HIGH action."""
    rng = random.Random(7)
    keys = ["SPARK-2", "SPARK-4", "KAFKA-1", "HDFS-1", "HADOOP-1"]
    executed_high = 0
    for n in range(150):
        atype = rng.choice(list(ACTION_TYPES))
        targets = rng.sample(keys, rng.choice([1, 1, 2]))
        params = {"label": f"l{n}", "priority": "Minor", "component": "c", "assignee": "a", "status": "In Progress",
                  "text": "t", "duplicate_of": "SPARK-1", "version": "1.0"}
        try:
            a = ex.create(atype, targets, params, created_by="agent:x")
        except WorkflowError:
            continue
        for actor in ("agent:x", "system", "auto:low-impact"):
            try:
                ex.approve(a.id, actor)
            except WorkflowError:
                pass
        try:
            r = ex.execute(a.id, "system")
            if r.status == "executed" and r.impact_level == "HIGH":
                executed_high += 1
        except WorkflowError:
            pass
    assert executed_high == 0


def test_assess_impact_rejects_unknown_type():
    with pytest.raises(WorkflowError):
        assess_impact("delete_everything", ["A-1"], "A", ["A"], {}, [])
