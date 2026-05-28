# Change 0017: RQ1 Effectiveness Table

## Summary

Adds the RQ1 method-level effectiveness evaluator and exposes the mean baseline through the shared model factory.

## Changes

- Adds `mean`, `constant`, and `mean_baseline` aliases to `make_regressor`.
- Adds `scripts/prepare_rq1_effectiveness_table.py`.
  - Evaluates Range and BatchPoint-256 tasks.
  - Compares Mean, TCM, WO-ML, SA-ML, and LL-Static.
  - Runs repeated pooled random holdout splits.
  - Exports per-split metrics, summary metrics, improvement metrics, Markdown report, and LaTeX tables.

## Rationale

RQ1 should establish overall prediction effectiveness without repeating the RQ2 representation ablation. A method-level table over strong and weak baselines separates the two questions cleanly.
