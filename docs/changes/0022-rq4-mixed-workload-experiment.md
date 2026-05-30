# Change 0022: RQ4 Mixed Workload Experiment

## Summary

Adds an RQ4 experiment runner for evaluating whether the complete LSM-Learn framework achieves a favorable accuracy-overhead trade-off under mixed dynamic workloads.

## Changes

- Adds `scripts/run_rq4_mixed_experiment.py`.
  - Generates mixed dynamic workload runs with point lookups, range scans, hotspot shift, and write bursts.
  - Reuses LevelDB trace collection, feature construction, and online replay.
  - Adds TCM as a reference baseline while keeping Static, Periodic, Always-update, and LSM-Learn as the main lifecycle-policy comparison.
  - Exports per-window metrics, per-run trade-off metrics, aggregate summary tables, figure-source CSVs, metadata, and a Markdown experiment report.
  - Produces PNG figures for accuracy-overhead trade-off, update-count/error trade-off, mixed workload window-level MAPE, and CBR comparison.
  - Adds dataset-wise grouped-bar source data and preview figures for MAE, overhead ratio, update count, and CBR.
  - Includes a built-in PNG fallback for environments without matplotlib, with visible titles, axis labels, and legends.
  - Writes a Chinese Markdown experiment report for direct paper-analysis drafting.
- Updates `configs/experiments/rq4.yaml`.
  - Documents the mixed dynamic workload setting.
  - Uses paper-facing method labels, including `LSM-Learn` for the complete `LL-Full` variant.
  - Tracks RQ4 metrics focused on prediction accuracy and learning overhead.
  - Uses the tuned default lifecycle thresholds `update_threshold=0.12` and `replace_threshold=1.0` for the mixed workload experiment.

## Rationale

The previous RQ4 framing overlapped with RQ3 because both reported online update behavior. The new RQ4 framing makes the mixed workload the stress scenario and makes accuracy-overhead trade-off the primary evidence. This keeps RQ3 focused on drift validity and recovery, while RQ4 asks whether the complete LSM-Learn system is worthwhile under a realistic combination of query mix, writes, workload drift, and layout drift.

## Verification

- Ran Python syntax checks for `scripts/run_rq4_mixed_experiment.py`.
- Ran a smoke RQ4 experiment on `Syn-U`, `seed=0`, and 40 queries/window.
- Ran a medium RQ4 experiment on `Syn-U`, `Syn-P`, `Syn-G`, `Syn-H`, `seed=0`, 100 queries/window, `update_threshold=0.12`, and `replace_threshold=1.0`.
- Verified that experiment settings, CSV data, and PNG figures were produced under `outputs/rq4_mixed_tuned_012_noreplace`.
- Ran threshold sanity checks at `update_threshold` values 0.08, 0.10, and 0.12.

## Notes

The tuned medium run shows that LSM-Learn can match Always-update on MAE/R2 while using fewer updates and lower overhead. A paper-quality RQ4 run should still use multiple seeds before final interpretation.
