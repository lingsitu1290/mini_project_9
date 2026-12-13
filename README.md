# Mini Project 9: Apache JIRA Triage Copilot

A multi-agent triage copilot for Apache JIRA bug reports. For each new bug it does six things:
- **Monitor:** detects new bug reports in 10 Apache projects.
- **Text analysis:** extracts errors, stack traces and config keys, and computes an error signature.
- **Classification:** assigns one of 13 categories, with a high/medium/low confidence tier.
- **Diagnosis:** finds similar resolved tickets and known issues, then asks an LLM for a root cause with evidence quoted from the ticket.
- **Resolution:** suggests a fix and proposes JIRA actions behind a LOW/MEDIUM/HIGH approval workflow.
- **Alerts and reports:** sends alerts (dry-run) and reports project health.

**Data.** The Kaggle dataset [`tedlozzo/apaches-jira-issues`](https://www.kaggle.com/datasets/tedlozzo/apaches-jira-issues)
is 4 CSV files, 8.2 GB unpacked. It is filtered in chunks to SPARK, FLINK, HBASE, HIVE, AMBARI, IGNITE, CASSANDRA,
HADOOP, HDFS and KAFKA, then loaded into SQLite through Alembic migrations:

| Table | Rows |
|---|---|
| Issues | 263,167 (after dedupe) |
| Comments | 1,586,750 |
| Status transitions | 1,314,921 |
| Issue links | 131,302 |

- 99.89% of records pass Pydantic validation. The 289 rejected records have malformed dates.
- 1,987 issues appear twice in the dump; the most recently updated copy is kept.
- Details are in `results/ingestion_report.json`.

---

## Architecture

![Architecture](docs/architecture.png)

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
flowchart TB
    KG[("Kaggle apaches-jira-issues<br/>4 CSVs, 8.2 GB")] -->|"prepare_data.py<br/>10 projects → parquet"| PQ[("data/interim/*.parquet")]
    PQ -->|"load_db.py<br/>Pydantic validation"| DB
    UI["Streamlit · app.py<br/>10 pages"] --> TS
    CLI["Typer CLI · triage"] --> TS
    CLI --> CREW

    subgraph CREW["TriageCrew (CrewAI, Process.sequential)"]
        direction LR
        A1["Issue Monitor<br/>scan_new_issues<br/>get_issue"] --> A2["Text Analyzer<br/>analyze_description<br/>mine_comments"] --> A3["Root Cause Analyst<br/>classify · similar<br/>known issue · diagnose"] --> A4["Resolution Advisor<br/>suggest_resolution<br/>propose_triage_action"] --> A5["Reporting<br/>project_health"]
    end

    TS["TriageService · service.py<br/>triage(key) → incident + resolution"]
    CREW -->|"agents call tools"| TS

    subgraph SVC["Core services"]
        direction TB
        subgraph AN["Analysis"]
            direction LR
            MON["IssueMonitor<br/>watermark polling"] ~~~ TA["Text analysis<br/>errors · traces · signatures"] ~~~ CL["Classifier<br/>13 categories<br/>rules + LLM fallback"] ~~~ SIM["SimilarityIndex<br/>0.7 cosine + 0.3 Jaccard<br/>time-aware"] ~~~ KB["KnowledgeBase<br/>signatures → known causes"]
        end
        subgraph AC["Diagnosis and action"]
            direction LR
            RCA["RootCauseAnalyst<br/>evidence verified"] ~~~ RA["ResolutionAdvisor<br/>13 templates + similar fixes"] ~~~ WF["ResolutionExecutor<br/>12 actions · LOW/MED/HIGH<br/>human approval · revert"] ~~~ NT["NotificationManager<br/>Slack · Email · PagerDuty<br/>dry-run outbox"] ~~~ RP["Reporting<br/>health · daily/weekly"]
        end
        AN ~~~ AC
    end
    TS --> SVC

    subgraph STORE["Storage"]
        direction LR
        DB[("triage.db · SQLite<br/>14 tables, Alembic")]
        IX[("data/index<br/>MiniLM embeddings")]
        OB[("data/outbox/*.jsonl")]
    end
    subgraph MOD["Models"]
        direction LR
        EMB["all-MiniLM-L6-v2 (local)"]
        LLM["Claude Haiku 5.5<br/>LiteLLM + Instructor, cached"]
    end
    SVC --> STORE
    SVC -.-> MOD
    CREW -.-> LLM
```

</details>

**Agents (CrewAI, `Process.sequential`)**

Each agent has only its own tools, and every tool calls `TriageService`:

| Agent | Tools | Job |
|---|---|---|
| Issue Monitor | `scan_new_issues`, `get_issue` | Polls by `created` watermark per project; reads the ticket |
| Issue Text Analyzer | `analyze_description`, `mine_comments`, `error_profile` | Errors, stack traces, config keys, signature; root-cause and fix comments |
| Root Cause Analyst | `classify_issue`, `find_similar_issues`, `lookup_known_issue`, `diagnose_root_cause` | 13-category classification, similar resolved tickets, signature → known cause, LLM diagnosis |
| Resolution Advisor | `suggest_resolution`, `lookup_known_issue`, `propose_triage_action` | Template + similar-fix steps; proposes actions to the approval workflow |
| Reporting | `project_health` | Health metrics and trends |

**Key design decisions**
- **No hindsight.** Similar tickets, knowledge-base entries and signature mappings come only from tickets
  *resolved* before the new issue was *created*. The root-cause prompt sees only comments from the first 72
  hours that precede the first fix signal (a fix comment, a Patch Available/Resolved status, or `resolved_at`),
  with bot comments removed.
- **Evidence is checked.** Each quote the LLM gives as evidence is checked against the ticket text, and the
  diagnosis confidence is scaled by the share of quotes it can verify (87% on average).
- **Safety by construction.** There are 12 action types:
  - LOW, auto-approved: `adjust_priority`, `add_label`, `tag_component`, `mark_duplicate`.
  - MEDIUM: `reassign`, `suggest_resolution`, `change_status`, `set_fix_version`.
  - HIGH: `close_issue`, `reopen_issue`, `bulk_update`, `cross_project_action`.

  The impact level can only go up:
  - bulk targets, cross-project targets and closing statuses escalate it;
  - so do Blocker/Critical issues in SPARK/KAFKA/HDFS.

  HIGH-impact actions need a named human approver who is not the creator; agent or system identities are
  rejected. Every execution has a preview, a stale check, an audit log entry and a revert path.
- **Notifications are dry-run.** Slack, Email and PagerDuty payloads are written to `data/outbox/*.jsonl`
  unless real credentials are configured. Rules cover severity, category and project, with a cooldown and an
  hourly limit; approval requests are never rate-limited.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
cp .env.example .env           # add ANTHROPIC_API_KEY (needed for LLM fallback, root-cause analysis and evaluation)

# data (about 1 hour in total; data/ is gitignored)
kaggle datasets download tedlozzo/apaches-jira-issues -p data/raw --unzip
python scripts/prepare_data.py   # 8.2 GB CSV -> 10 projects -> data/interim/*.parquet
python scripts/load_db.py        # validation + SQLite (Alembic migrations), about 10 min
python scripts/build_index.py    # MiniLM embeddings for 263k issues, about 35 min on CPU
python scripts/build_kb.py       # rule classification, error signatures, knowledge base

# use it
triage poll --start 2024-10-01 --end 2024-10-08       # new bugs per project
triage triage CASSANDRA-17908                          # full pipeline -> incident + proposed actions
triage crew KAFKA-525                                  # the five CrewAI agents
triage actions --status awaiting_approval
triage approve 12 --as alice && triage execute 12 --as alice   # shows the preview and asks first
streamlit run app.py                                   # 10-page dashboard

pytest -q                                              # 83 offline tests (fake LLM, hash embedder, synthetic DB)
python scripts/evaluate.py all                         # every evaluation in results/, then the charts
```

Models are set in `.env` / `TC_*` variables:
- `TC_LLM_MODEL` (default `anthropic/claude-haiku-5-5`): the copilot's model.
- `TC_JUDGE_MODEL` (default `anthropic/claude-haiku-5-5`): the evaluation judge.
- `TC_LLM_MODEL=groq/llama-3.3-70b-versatile` switches the copilot to the spec's Groq model.

LLM responses are cached on disk (`data/cache/`), so re-running costs nothing. A full evaluation run from an
empty cache makes about 1,300 Haiku calls, which I estimate at about $1–2.

## Results against the success criteria

Every number that depends on a judgement comes from the **test half** of a labelled sample, split by a hash of
the issue key. Changes were tuned on the dev half only (see [ITERATION_LOG.md](ITERATION_LOG.md)). Gold labels
and judgements come from **Claude Haiku 5.5** with written rubrics (`src/triage_copilot/evaluation/gold.py`).
That is the same model the copilot uses, chosen to keep the cost down. A model grading its own kind of output
tends to be generous, so treat the LLM-judged numbers as optimistic. `TC_JUDGE_MODEL=anthropic/claude-sonnet-5-5`
re-runs the evaluation with a stronger, independent judge.

| Step | Metric | Target | Result | |
|---|---|---|---|---|
| 1 Monitoring | Detection rate (120 random 7-day windows, polled daily) | 100% | **100%** (10/10 projects, 0 duplicates) | ✅ |
| 1 Monitoring | False-positive rate (filed as "Bug" but not a defect; n=104) | < 5% | **7.4%** with the request filter (12.5% without) | ❌ |
| 2 Text analysis | Error extraction precision (130 extracted items) | > 95% | **97.7%** | ✅ |
| 2 Text analysis | Stack trace recall | > 94% | **100%** (precision 100%) | ✅ |
| 3 Classification | Accuracy, primary or acceptable label (n=125) | > 85% | **86.4%** (strict primary-only 68.0%; rules only 60.0%) | ✅ |
| 3 Root cause | Diagnosis accuracy (match + ½ partial, n=27) | > 70% | **66.7%** (exact match 40.7%; useful 88.9%) | ❌ |
| 3 Root cause | Time to diagnosis | < 30 s | **12.2 s** avg, 17.5 s max | ✅ |
| 4 Similar issues | Correlation (≥ 1 related ticket in top 5) | > 70% | **66.7%** | ❌ |
| 4 Similar issues | Similar-issue accuracy (share of top-5 judged related) | > 85% | **27.4%** | ❌ |
| 4 Resolution | Suggestion relevance | > 80% | **77.8%** | ❌ |
| 4 Resolution | Resolution success (suggestion matches the actual fix, match + ½ partial) | > 60% | **61.1%** (exact match 37.0%) | ✅ |
| 5 Knowledge base | Coverage of recurring signatures with a known fix | > 50% | **58.3%** (error-type level 71.3%) | ✅ |
| 5 Knowledge base | Signature → known-issue mapping accuracy (n=33) | > 70% | **0%** | ❌ |
| 5 Knowledge base | Pattern learning, 30 days of history vs none (n=27) | > 10% | **+0.0 points** (full history +3.7) | ❌ |
| 6 Workflow | Unintended high-impact actions | 0 | **0** (16/16 safety cases, 400 randomized actions) | ✅ |
| 7 Performance | Dashboard load | < 2 s | **≤ 0.98 s** first load on all 10 pages | ✅ |
| 7 Performance | Alert latency | < 1 min | **2.5 ms** avg (116 bugs) | ✅ |
| 7 Performance | Query latency (issue + history) | < 500 ms | **p95 3.0 ms** | ✅ |

**Score: 10 of 18 targets met.** What the misses mean:

- **Monitoring false positives.** About 1 in 8 tickets filed as "Bug" is really a refactor or feature request
  (e.g. "Refactoring of ZookeeperWrapper"). An optional summary-based filter (`looks_like_request`) brings this
  to 7.4%, but it also drops 3% of real bugs. Tightening it further would trade missed bugs for the metric.
- **Similar issues and signature mapping.** The judge accepts a ticket only if it has the same bug, the same root
  cause, or the same component *and* failure mode. Few past tickets clear that bar:
  - Retrieval is limited to the same project, to Fixed tickets, and to tickets resolved before the new one was
    filed.
  - Error signatures such as `MetaException:` or `OutOfMemoryError` are too generic to imply the same cause.

  Score thresholds, component/error re-ranking and a similarity-filtered mapper were all tried on dev, and none
  helped (ITERATION_LOG #4–6). Most of the root-cause and suggestion quality comes from the LLM reading the
  ticket itself:
  - Root-cause steps were judged relevant in 98% of cases.
  - Steps taken from similar tickets were judged relevant in 5% of cases.
- **Learning.** The diagnosis LLM already explains most bugs from the ticket text alone, so adding 30 days of
  history did not change accuracy (63% → 63%). Full history adds 3.7 points.
- **Diagnosis accuracy and suggestion relevance** fall 3 and 2 points short. With n=27, that is within one or
  two tickets of the target.

### Agents (`results/agent_runs.json`)

All five agents ran end to end on real tickets:

| Run | Ticket | Time | Tools called |
|---|---|---|---|
| Full workflow | CASSANDRA-17908 | 73 s | 11 |
| Full workflow | KAFKA-525 | 52 s | 11 |
| Duplicate workflow | SPARK-26233 | 32 s | 6 |

The extra time over the 12 s pipeline is CrewAI's own reasoning turns between tool calls. The same diagnosis
through `triage triage` takes 12 s.

### Workflow demo (`results/workflow_demo.json`)

The 40 newest bugs (from 2024-10-01) were triaged end to end:
- 40 incidents created.
- 82 actions:
  - 42 LOW actions auto-executed.
  - 40 MEDIUM `suggest_resolution` actions: 25 approved and executed, 15 rejected.
- 4 HIGH `bulk_update` cluster labels, all rejected (each cluster contained an already-resolved ticket).

The reviewer here is a **scripted policy** standing in for a human, using a named non-agent identity:
- Approve a MEDIUM suggestion if the root-cause confidence is at least 0.6.
- Approve a HIGH action only if every target is still open.

All 80 notifications went to the dry-run outbox.

## Visualizations (`visualizations/`)

| | |
|---|---|
| ![](visualizations/1_classification_distribution.png) | ![](visualizations/2_error_pattern_frequency.png) |
| ![](visualizations/3_root_cause_accuracy_by_category.png) | ![](visualizations/4_resolution_relevance_heatmap.png) |
| ![](visualizations/5_approval_workflow_funnel.png) | ![](visualizations/6_project_health_radar.png) |

## Deviations from the spec

- **LLM:** Claude Haiku 5.5 through LiteLLM + Instructor instead of Groq Llama; one environment variable switches
  back.
- **Judge:** Claude Haiku 5.5 grades Claude Haiku 5.5 (cost). See the caveat above.
- **Notifications** are dry-run (outbox files). Nothing is sent unless credentials are configured.
- **Components:** the CSVs have no components column. Components are rebuilt from changelog history, so they
  exist for 25,542 issues only.
- **"Successful" in the funnel** means executed without a stale-check failure. Nobody verifies the outcome in
  JIRA itself, because the database is a snapshot.

## Project layout

```
app.py                         Streamlit dashboard (10 pages)
src/triage_copilot/
  config.py  db.py  models.py  Settings (TC_*), 14 SQLAlchemy tables, Pydantic records
  ingest.py  repository.py     validation + bulk load; issue/comment/link queries, triage-time comments
  monitor.py                   watermark polling, request filter
  text_analysis.py             errors, stack traces, config keys, signatures, comment mining
  classifier.py                13 categories: keyword / pattern / LLM fallback
  similarity.py                MiniLM embeddings + Jaccard hybrid, time-aware search
  knowledge_base.py            signatures, known issues, resolution patterns
  rca.py  resolution.py        LLM root cause with evidence check; 13 templates + similar fixes
  workflow.py  notifications.py  12 actions, approval/execute/revert; Slack/Email/PagerDuty (dry-run)
  reporting.py  service.py  cli.py  agents/crew.py
  evaluation/gold.py visualize.py
alembic/                       migrations (0001_initial_schema)
scripts/                       prepare_data, load_db, build_index, build_kb, evaluate
tests/                         83 tests
results/                       every evaluation output (JSON)
```
