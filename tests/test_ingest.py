"""Pydantic validation of raw records and the changelog component replay."""
import pandas as pd
import pytest
from pydantic import ValidationError

from triage_copilot.ingest import rebuild_components
from triage_copilot.models import IssueCommentRecord, JiraIssueRecord, StatusTransitionRecord


def base(**kw):
    d = dict(id=1, key="SPARK-1", issuetype="Bug", status="Open", project_key="SPARK", project_name="Spark",
             created_at="2020-01-02 03:04:05")
    d.update(kw)
    return d


def test_valid_issue_record_parses_types():
    r = JiraIssueRecord(**base(labels="['a', 'b']", votes="3.0", resolved_at=None))
    assert r.labels == ["a", "b"] and r.votes == 3 and r.created_at.year == 2020


@pytest.mark.parametrize("bad", [{"key": "not a key"}, {"created_at": "10-04-03 23:21:30"}, {"created_at": None}])
def test_invalid_issue_records_rejected(bad):
    with pytest.raises(ValidationError):
        JiraIssueRecord(**base(**bad))


def test_comment_and_transition_records():
    assert IssueCommentRecord(id=1, issue_key="KAFKA-2", body=None, created_at="2020-01-01 00:00:00").body == ""
    with pytest.raises(ValidationError):
        StatusTransitionRecord(issue_key="KAFKA-2", field="status", created_at="garbage")


def test_components_replay_adds_and_removes():
    ch = pd.DataFrame([
        {"key": "A-1", "field": "Component", "fromString": None, "toString": "Core", "created": "2020-01-01"},
        {"key": "A-1", "field": "Component", "fromString": None, "toString": "SQL", "created": "2020-01-02"},
        {"key": "A-1", "field": "Component", "fromString": "Core", "toString": None, "created": "2020-01-03"},
        {"key": "A-2", "field": "status", "fromString": "Open", "toString": "Closed", "created": "2020-01-01"}])
    assert rebuild_components(ch) == {"A-1": ["SQL"]}
