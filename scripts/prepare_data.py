"""Step 0: filter the 8 GB Apache JIRA CSV dump down to the 10 target projects.

    python scripts/prepare_data.py               # all four files -> data/interim/*.parquet

The raw files are read in chunks (the spec's pitfall #1) and only rows whose
issue key belongs to a target project are kept. Changelog rows for free-text
fields (comment / description edits, attachments, worklogs) are dropped: they
duplicate comments.csv and make up most of the 2.7 GB file.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from triage_copilot.config import get_settings  # noqa: E402

RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "interim"
CHUNK = 200_000

ISSUE_COLS = ["id", "key", "summary", "description", "issuetype.name", "priority.name", "status.name",
              "statusCategory.name", "resolution.name", "project.key", "project.name", "reporter", "assignee",
              "labels", "created", "updated", "resolutiondate", "votes.votes", "watches.watchCount"]
CHANGELOG_KEEP = {"status", "resolution", "priority", "assignee", "Component", "Fix Version", "Version",
                  "labels", "issuetype", "Link", "Sprint"}


def _project(key: pd.Series) -> pd.Series:
    return key.astype(str).str.split("-", n=1).str[0]


def filter_file(name: str, projects: set[str], usecols=None, extra=None) -> int:
    t0, kept, frames = time.time(), 0, []
    reader = pd.read_csv(RAW / f"{name}.csv", chunksize=CHUNK, usecols=usecols, dtype=str,
                         keep_default_na=False, na_values=[""], on_bad_lines="warn", engine="c")
    for i, chunk in enumerate(reader):
        chunk = chunk[_project(chunk["key"]).isin(projects)]
        if extra is not None:
            chunk = extra(chunk)
        frames.append(chunk)
        kept += len(chunk)
        if i % 10 == 0:
            print(f"  {name}: {(i + 1) * CHUNK:>10,} rows read, {kept:>9,} kept ({time.time() - t0:.0f}s)", flush=True)
    df = pd.concat(frames, ignore_index=True)
    df.to_parquet(OUT / f"{name}.parquet", index=False)
    print(f"{name}: kept {len(df):,} rows in {time.time() - t0:.0f}s", flush=True)
    return len(df)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="*", default=["issues", "issuelinks", "comments", "changelog"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    projects = set(get_settings().projects)
    for f in args.files:
        if f == "issues":
            filter_file(f, projects, usecols=ISSUE_COLS,
                        extra=lambda c: c[c["project.key"].isin(projects)])
        elif f == "changelog":
            filter_file(f, projects, usecols=["key", "author", "created", "field", "fromString", "toString"],
                        extra=lambda c: c[c["field"].isin(CHANGELOG_KEEP)])
        else:
            filter_file(f, projects)


if __name__ == "__main__":
    main()
