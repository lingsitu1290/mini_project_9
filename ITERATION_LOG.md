# Iteration log

Every change below was decided on the **dev** half of a labelled sample. A sample's dev/test split comes from
`md5(issue key)` parity. The **test** half was looked at only after the choice was fixed. Gold labels and
judgements come from Claude Haiku 5.5 using the rubrics in `src/triage_copilot/evaluation/gold.py`. The cached
results are in `results/`.

| # | Component | Problem seen | Change | Dev before → after | Test (reported) | Decision |
|---|---|---|---|---|---|---|
| 1 | Monitor: false positives | 13% of JIRA "Bug" tickets are really refactors or feature requests (e.g. "Refactoring of ZookeeperWrapper", "Enhance Kafka Service Check") | v1 filter: summary starts with a request verb and contains no defect word | FP 13.5% → 12.2%, 4 defects missed | 12.5% → 11.0% | Too weak; kept only as a baseline |
| 2 | Monitor: false positives | v1 missed "should be removed", "add unit tests", "no need to…", "coding improvement" | v2 filter: request phrases anywhere in the summary, and no error extracted from the description | FP 13.5% → **7.1%**, 4 of 83 defects missed | 12.5% → **7.4%**, 3 of 91 defects missed | Kept as an optional filter (`looks_like_request`). Still above the 5% target; tightening further would drop real bugs |
| 3 | Classification | The medium-confidence pattern tier was right only 79% of the time on dev; the LLM tier was right 89% | LLM fallback threshold 0.6 → 0.75 (0.9 also tried) | 85.2% → **87.8%** (0.9 gave 93.0%) | 82.4% → **86.4%** | Kept 0.75. Bigger LLM gains are partly the same model agreeing with itself (Haiku judges Haiku), so the rule tiers were kept for most issues |
| 4 | Similar issues | Only 17% of retrieved tickets were judged related | Score threshold 0.5–0.75 | Precision 17% → 18–20% until too few results were left | — | Rejected: no real gain |
| 5 | Similar issues | Same | Re-rank 30 candidates, +0.05 each for a shared component and a shared primary error type | Precision 17.2% → 17.2%; correlation 58.6% → 55.2% | — | Rejected; code kept behind `rerank=False` |
| 6 | Signature mapping | 0 of 60 signature-based mappings applied (judge: "shares only the surface error text") | v2 mapper: among up to 50 same-signature fixed tickets with a real fix excerpt, pick the most similar text, with an optional similarity floor | 0% → 1.8% (floors 0.4–0.8: 0–2.9%) | — | Rejected. Signatures such as `MetaException:` or `OutOfMemoryError` are too coarse to imply the same root cause in these projects. A genuine miss |
| 7 | LLM client (engineering) | Parallel evaluation crashed (`Mode MD_JSON is not registered`) | One shared Instructor client, with its lazily loaded mode handlers loaded under a lock | — | — | Fixed |
| 8 | LLM client (engineering) | Some root-cause outputs exceeded 1,500 tokens and failed | Retry once with double `max_tokens`; the cache key is unchanged | — | — | Fixed |
| 9 | Evaluation cost | Sonnet 5.5 as judge would cost about $15–25 | Judge model → Haiku 5.5 (`TC_JUDGE_MODEL` switches it back) | — | — | About $1–2 per full run. Caveat: the judge and the model under test are the same |

Earlier fixes made while building, before the labelled evaluation existed (no before/after numbers):
- Text extraction counted class names inside stack frames as errors, and reported the same exception both with
  and without its package. Fixed by skipping matches inside stack frames and de-duplicating by short type name.
- Resolution excerpts were mostly "Committed, thanks!". Fixed by putting root-cause sentences first, adding a
  boilerplate filter, and adding Spark's pull-request bot to the bot filter.
