# Change 0013: Batch Point Lookup Experiment

## Summary

Adds a batch-level point lookup prediction path for evaluating whether aggregating multiple point queries yields a more stable cost prediction target than single-query microsecond latency.

## Changes

- Adds `scripts/build_batch_point_features.py`.
  - Reads raw `query_trace.csv` and `state_snapshots.csv`.
  - Groups point lookups within each window into configured batch sizes.
  - Exports batch-level samples with `target_latency_us`, `target_avg_latency_us`, and `target_p95_latency_us`.
  - Builds workload, global structural, level-wise structural, query-conditioned structural, and runtime feature groups.
- Adds `scripts/run_batch_point_experiment.py`.
  - Generates synthetic datasets and point-only LevelDB workloads.
  - Runs XGBoost feature ablations over `W`, `W+G`, `W+L`, `W+Q`, and `Full`.
  - Reports fixed batch-size and mixed batch-size results.
  - Exports summary CSVs, prediction samples, error CDF data, feature importances, metadata, and a Markdown report.
- Adds `scripts/evaluate_batch_point_pooled.py`.
  - Re-evaluates the generated per-run batch samples after pooling all datasets and seeds.
  - Supports strict window-based splits and random holdout splits.
  - Exports pooled summary, prediction, error CDF, and feature-importance CSVs.

## Rationale

Single point lookup latency is often too short for stable regression because measurement noise, cache behavior, and scheduling effects can dominate the signal. Batch-level total latency averages out part of that noise while preserving the effects of hit/miss mix, candidate SSTables, per-level layout, and drifted LSM state.

## Notes

- The benchmark runner is not changed; this experiment reuses existing raw point lookup traces and performs batch aggregation in Python.
- Train/validation/test assignment is based on windows to avoid mixing samples from the same runtime phase across splits.
- Pooled random holdout is provided as a complementary diagnostic for intrinsic batch-level predictability; strict window split remains useful for drift extrapolation analysis.
- Diagnostic runtime columns such as `latency_us` are not included in the feature manifest.
