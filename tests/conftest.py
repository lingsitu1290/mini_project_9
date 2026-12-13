"""Offline fixtures: a migrated temp database with a handful of synthetic issues in the
real schema, a hash-embedding similarity index and a scripted fake LLM."""
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from triage_copilot.config import Settings  # noqa: E402
from triage_copilot.db import Database, IssueComment, IssueLink, JiraIssue  # noqa: E402
from triage_copilot.llm import FakeLLM  # noqa: E402
from triage_copilot.similarity import HashEmbedder, SimilarityIndex  # noqa: E402
from triage_copilot.text_analysis import analyze, error_signature  # noqa: E402


def _sig(desc):
    sig = error_signature(analyze(desc))
    return sig[0] if sig else None

T0 = datetime(2020, 1, 1)
NPE_TRACE = """Job fails:
java.lang.NullPointerException: null
	at org.apache.spark.scheduler.DAGScheduler.handleTaskCompletion(DAGScheduler.scala:1234)
	at org.apache.spark.scheduler.DAGScheduler.onReceive(DAGScheduler.scala:2210)
"""
OOM = """Executors die with java.lang.OutOfMemoryError: Java heap space when caching a large table.
	at java.util.Arrays.copyOf(Arrays.java:3236)
	at org.apache.spark.storage.MemoryStore.putIterator(MemoryStore.scala:220)
"""

ISSUES = [
    # key, project, type, priority, status, resolution, summary, description, created offset (days), resolved offset
    ("SPARK-1", "SPARK", "Bug", "Major", "Closed", "Fixed", "NPE in DAGScheduler.handleTaskCompletion", NPE_TRACE, 0, 3),
    ("SPARK-2", "SPARK", "Bug", "Major", "Open", None, "NullPointerException in DAGScheduler handleTaskCompletion again",
     NPE_TRACE.replace("1234", "1250"), 30, None),
    ("SPARK-3", "SPARK", "Bug", "Critical", "Resolved", "Fixed", "Executor OOM when caching large table", OOM, 5, 9),
    ("SPARK-4", "SPARK", "Improvement", "Minor", "Open", None, "Add support for new Parquet option",
     "It would be nice to support the option.", 31, None),
    ("KAFKA-1", "KAFKA", "Bug", "Blocker", "Open", None, "Deadlock between controller and request handler threads",
     "Thread dump shows a deadlock between the controller thread and request handler.", 32, None),
    ("KAFKA-2", "KAFKA", "Bug", "Major", "Closed", "Fixed", "Connection refused when broker restarts",
     "Producer fails with java.net.ConnectException: Connection refused", 2, 4),
    ("HDFS-1", "HDFS", "Bug", "Major", "Open", None, "Block corruption after datanode restart causes data loss",
     "Corrupt blocks reported by fsck after restart.", 33, None),
    ("HADOOP-1", "HADOOP", "Bug", "Minor", "Open", None, "Typo in core-default.xml documentation",
     "The javadoc for fs.defaultFS has a typo.", 34, None),
]


def make_settings(tmp_path: Path) -> Settings:
    return Settings(db_path=tmp_path / "t.db", cache_dir=tmp_path / "cache", outbox_dir=tmp_path / "outbox",
                    projects=["SPARK", "KAFKA", "HDFS", "HADOOP"], critical_projects=["SPARK", "KAFKA"])


@pytest.fixture
def settings(tmp_path):
    return make_settings(tmp_path)


@pytest.fixture
def db(settings):
    d = Database(settings.db_path)
    with d.session() as s:
        for i, (k, p, t, pr, st, res, summ, desc, c, r) in enumerate(ISSUES, start=1):
            s.add(JiraIssue(id=i, key=k, summary=summ, description=desc, issuetype=t, priority=pr, status=st,
                            status_category="Done" if res else "To Do", resolution=res, project_key=p,
                            project_name=p.title(), reporter="u1", assignee="u2", labels=[], components=[],
                            created_at=T0 + timedelta(days=c), updated_at=T0 + timedelta(days=c),
                            resolved_at=T0 + timedelta(days=r) if r is not None else None, votes=0, watches=1,
                            signature_hash=_sig(desc)))
        s.add(IssueComment(id=1, issue_key="SPARK-1", author="u3", created_at=T0 + timedelta(days=1),
                           body="The root cause is that the task end event arrives after the stage was removed.",
                           contains_root_cause=True))
        s.add(IssueComment(id=2, issue_key="SPARK-1", author="u4", created_at=T0 + timedelta(days=3),
                           body="Committed to master. The fix checks whether the stage still exists before updating it.",
                           contains_fix=True))
        s.add(IssueComment(id=3, issue_key="SPARK-2", author="u5", created_at=T0 + timedelta(days=30, hours=2),
                           body="Seeing this on 3.0 too, same stack trace."))
        s.add(IssueLink(source_key="SPARK-2", target_key="SPARK-1", link_type="Reference", direction="outward",
                        relation="relates to", target_status="Closed", target_priority="Major", target_issuetype="Bug"))
    return d


@pytest.fixture
def index(db):
    from sqlalchemy import select
    with db.session() as s:
        rows = [dict(r._mapping) for r in s.execute(select(
            JiraIssue.key, JiraIssue.summary, JiraIssue.description, JiraIssue.project_key, JiraIssue.created_at,
            JiraIssue.resolution, JiraIssue.issuetype).order_by(JiraIssue.created_at))]
    return SimilarityIndex.build(rows, HashEmbedder())


def rca_json(prompt: str) -> str:
    if "Analyze the root cause" in prompt:
        return json.dumps({"what_is_failing": "DAGScheduler.handleTaskCompletion throws NPE",
                           "why_it_is_failing": "a task completion arrives for a removed stage",
                           "evidence": ["java.lang.NullPointerException", "handleTaskCompletion"],
                           "root_cause": "Late task-completion events for an already removed stage.",
                           "resolution_steps": ["Check the stage exists before updating it", "Add a regression test"],
                           "confidence": 0.8, "related_issue_keys": ["SPARK-1"]})
    if "Classify it into exactly one category" in prompt:
        return json.dumps({"category": "data_processing", "confidence": 0.7, "reason": "query semantics"})
    return "ok"


@pytest.fixture
def fake_llm():
    return FakeLLM(rca_json)


@pytest.fixture
def service(settings, db, index, fake_llm):
    from triage_copilot.service import TriageService
    return TriageService(settings=settings, db=db, llm=fake_llm, index=index, clock=lambda: T0 + timedelta(days=40))
