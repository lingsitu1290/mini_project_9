"""Step 2: embed every issue (summary + description start) into data/index/.

    python scripts/build_index.py        # ~263k issues, local all-MiniLM-L6-v2
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sqlalchemy import select  # noqa: E402

from triage_copilot.config import get_settings  # noqa: E402
from triage_copilot.db import Database, JiraIssue  # noqa: E402
from triage_copilot.similarity import Embedder, SimilarityIndex  # noqa: E402

if __name__ == "__main__":
    s = get_settings()
    db = Database(s.db_path, migrate=False)
    t0 = time.time()
    with db.session() as sess:
        rows = [dict(r._mapping) for r in sess.execute(select(
            JiraIssue.key, JiraIssue.summary, JiraIssue.description, JiraIssue.project_key, JiraIssue.created_at,
            JiraIssue.resolution, JiraIssue.issuetype).order_by(JiraIssue.created_at))]
    print(f"{len(rows):,} issues read ({time.time() - t0:.0f}s)")
    idx = SimilarityIndex.build(rows, Embedder(s.embedding_model))
    idx.save(ROOT / "data" / "index")
    print(f"index built: {idx.vectors.shape} in {time.time() - t0:.0f}s")
