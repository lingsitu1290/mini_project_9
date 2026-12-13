"""Integration test of the full triage pipeline, and unit tests of each agent's tools in isolation."""
import json

import pytest

from triage_copilot.agents.crew import AGENT_SPECS, TriageCrew
from triage_copilot.db import Incident, Resolution


def test_full_triage_pipeline(service):
    r = service.triage("SPARK-2", detected_at=None)
    assert r.classification.category                              # classified
    assert r.signature and r.recurring                            # same NPE signature as SPARK-1
    assert r.known_issue and r.known_issue["source_issue_key"] == "SPARK-1"
    assert [h["key"] for h in r.similar][:1] == ["SPARK-1"]       # similar *resolved earlier* ticket
    assert r.root_cause and r.root_cause.evidence_verified == 1.0
    assert "SPARK-1" in r.suggestion.based_on_issues
    assert r.incident_id == "INC-001"
    with service.db.session() as s:
        assert s.query(Incident).count() == 1 and s.query(Resolution).count() == 1
    kinds = {a["type"]: a for a in r.actions}
    assert kinds["add_label"]["status"] == "auto_approved"        # LOW: approved, not executed by default
    assert kinds["suggest_resolution"]["status"] == "awaiting_approval"


def test_triage_never_sees_the_future(service):
    r = service.triage("SPARK-1", create_records=False, propose_actions=False, notify=False)
    assert r.similar == [] and r.known_issue is None and not r.recurring


def test_rca_context_has_triage_time_comments_only(service):
    issue = service.repo.get("SPARK-1")
    prompt, _ = service.analyst.build_context(issue, "data_processing", [])
    assert "root cause is that the task end event" in prompt       # day-1 discussion: visible
    assert "Committed to master" not in prompt                     # the fix itself: hidden


def test_llm_outage_degrades_gracefully(settings, db, index):
    from triage_copilot.llm import FakeLLM
    from triage_copilot.service import TriageService
    svc = TriageService(settings=settings, db=db, llm=FakeLLM(fail=True), index=index)
    r = svc.triage("SPARK-2", create_records=False, propose_actions=False, notify=False)
    assert r.root_cause is None and "failed" in r.error and r.suggestion.template_steps


def test_hallucinated_evidence_lowers_confidence(service):
    v = service.analyst.verify_evidence(["this sentence is not in the issue at all"], "NPE in DAGScheduler")
    assert v == 0.0


def test_duplicate_detector(service):
    dup = service.find_duplicate(service.repo.get("SPARK-2"))
    assert dup and dup["key"] == "SPARK-1"
    assert service.find_duplicate(service.repo.get("KAFKA-1")) is None


def test_reports_and_health(service):
    from datetime import datetime
    out = service.reports.generate("weekly", datetime(2020, 2, 5))
    assert "| SPARK |" in out["content"] and 0 <= out["metrics"][0]["health_score"] <= 100


# ----------------------------------------------------------------------- agents
def test_five_agents_have_role_goal_backstory():
    assert list(AGENT_SPECS) == ["Issue Monitor", "Issue Text Analyzer", "Root Cause Analyst", "Resolution Advisor",
                                 "Reporting"]
    assert all({"role", "goal", "backstory"} <= set(s) for s in AGENT_SPECS.values())


@pytest.fixture
def tools(service):
    crew = TriageCrew(service)
    return {t.name: t for ts in crew.tools().values() for t in ts}, crew


def test_each_agent_has_its_own_tools(service):
    t = TriageCrew(service).tools()
    assert set(t) == set(AGENT_SPECS) and all(t.values())
    assert "propose_triage_action" not in [x.name for x in t["Root Cause Analyst"]]


def test_monitor_agent_tools(tools):
    t, _ = tools
    out = json.loads(t["scan_new_issues"].run(project="spark", start="2019-12-31", end="2020-02-15"))
    assert [x["key"] for x in out] == ["SPARK-1", "SPARK-3", "SPARK-2"]
    assert json.loads(t["get_issue"].run(issue_key="KAFKA-1"))["priority"] == "Blocker"


def test_text_analyzer_agent_tools(tools):
    t, _ = tools
    a = json.loads(t["analyze_description"].run(issue_key="SPARK-2"))
    assert a["has_stacktrace"] and "NullPointerException" in a["signature"]
    assert json.loads(t["mine_comments"].run(issue_key="SPARK-2"))[0]["text"].startswith("Seeing this")


def test_root_cause_agent_tools(tools):
    t, _ = tools
    assert json.loads(t["classify_issue"].run(issue_key="KAFKA-1"))["category"] == "concurrency"
    assert json.loads(t["find_similar_issues"].run(issue_key="SPARK-2"))[0]["key"] == "SPARK-1"
    assert json.loads(t["lookup_known_issue"].run(issue_key="SPARK-2"))["known_issue"]["source_issue_key"] == "SPARK-1"
    assert json.loads(t["diagnose_root_cause"].run(issue_key="SPARK-2"))["confidence"] > 0


def test_resolution_agent_can_only_propose(tools, service):
    t, _ = tools
    out = json.loads(t["propose_triage_action"].run(issue_key="SPARK-2", action_type="close_issue", params_json="{}"))
    assert out["impact"] == "HIGH" and out["status"] == "awaiting_approval"
    assert service.repo.get("SPARK-2")["status"] == "Open"
    assert "SPARK-1" in json.loads(t["suggest_resolution"].run(issue_key="SPARK-2"))["based_on_issues"]


def test_reporting_agent_tool(tools):
    t, _ = tools
    assert json.loads(t["project_health"].run(project="SPARK", days=60, end="2020-02-10"))["new_bugs"] == 3


def test_unknown_issue_is_reported_not_raised(tools):
    t, _ = tools
    assert t["get_issue"].run(issue_key="NOPE-1").startswith("unknown issue")
