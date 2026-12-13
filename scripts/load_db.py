"""Step 1: create the database with Alembic migrations and load the filtered data.

    python scripts/prepare_data.py     # raw CSV -> data/interim/*.parquet (10 projects)
    python scripts/load_db.py          # alembic upgrade head + validated load -> data/triage.db
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from triage_copilot.config import get_settings  # noqa: E402
from triage_copilot.db import Database  # noqa: E402
from triage_copilot.ingest import load_all  # noqa: E402

if __name__ == "__main__":
    db = Database(get_settings().db_path)
    out = load_all(db, ROOT / "data" / "interim", ROOT / "results" / "ingestion_report.json")
    for name, r in out["files"].items():
        print(f"{name:11s} {r['valid']:>9,} / {r['rows']:>9,} valid ({r['valid_pct']}%)  {r['sample_errors'][:2]}")
