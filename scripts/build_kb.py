"""Step 3: rule-classify every issue, build the error-signature table and the knowledge base.

    python scripts/build_kb.py

Bulk classification uses the rules only (no LLM): it is a background label for
dashboards and charts. Issues that go through the triage pipeline are classified
again with the LLM fallback.
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sqlalchemy import select, update  # noqa: E402

from triage_copilot.classifier import IssueClassifier  # noqa: E402
from triage_copilot.config import get_settings  # noqa: E402
from triage_copilot.db import Database, JiraIssue  # noqa: E402
from triage_copilot.knowledge_base import KnowledgeBaseService  # noqa: E402
from triage_copilot.repository import IssueRepository  # noqa: E402


def _classify(rows):
    clf = IssueClassifier(llm=None)
    out = []
    for key, summary, desc, comps, itype in rows:
        c = clf.classify_rules(summary, desc, comps, itype)
        out.append((key, c.category, c.confidence, c.method))
    return out


if __name__ == "__main__":
    s = get_settings()
    db = Database(s.db_path, migrate=False)
    t0 = time.time()
    skip = "--skip-classify" in sys.argv
    with db.session() as sess:
        rows = [tuple(r) for r in sess.execute(select(JiraIssue.key, JiraIssue.summary, JiraIssue.description,
                                                      JiraIssue.components, JiraIssue.issuetype))]
    rows = [] if skip else rows
    parts = [rows[i:i + 10_000] for i in range(0, len(rows), 10_000)]
    with ProcessPoolExecutor(8) as ex:
        res = [x for p in ex.map(_classify, parts) for x in p]
    with db.session() as sess:
        for b in range(0, len(res), 20_000):
            sess.connection().exec_driver_sql(
                "UPDATE jira_issue SET classification=?, classification_confidence=?, classification_method=? "
                "WHERE key=?", [(c, conf, m, k) for k, c, conf, m in res[b:b + 20_000]])
    print(f"classified {len(res):,} issues ({time.time() - t0:.0f}s)")
    kb = KnowledgeBaseService(db, IssueRepository(db))
    kb.build_signatures()
    print(f"signatures done ({time.time() - t0:.0f}s)")
    kb.build_entries()
    print(kb.stats(), f"({time.time() - t0:.0f}s)")
