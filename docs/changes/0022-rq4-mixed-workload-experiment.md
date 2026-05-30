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
  - Includes a built-in PNG fallback for environments without matplotlib.
- Updates `configs/experiments/rq4.yaml`.
  - Documents the mixed dynamic workload setting.
  - Uses paper-facing method labels, including `LSM-Learn` for the complete `LL-Full` variant.
  - Tracks RQ4 metrics focused on prediction accuracy and learning overhead.

## Rationale

The previous RQ4 framing overlapped with RQ3 because both reported online update behavior. The new RQ4 framing makes the mixed workload the stress scenario and makes accuracy-overhead trade-off the primary evidence. This keeps RQ3 focused on drift validity and recovery, while RQ4 asks whether the complete LSM-Learn system is worthwhile under a realistic combination of query mix, writes, workload drift, and layout drift.

## Verification

- Ran Python syntax checks for `scripts/run_rq4_mixed_experiment.py`.
- Ran a smoke RQ4 experiment on `Syn-U`, `seed=0`, and 40 queries/window.
- Ran a medium RQ4 experiment on `Syn-U`, `Syn-P`, `Syn-G`, `Syn-H`, `seed=0`, and 100 queries/window.
- Verified that experiment settings, CSV data, and PNG figures were produced under `outputs/rq4_mixed_001`.
- Ran a threshold sanity check on `Syn-U`, `seed=0`, 150 queries/window, `update_threshold=0.5`, and `replace_threshold=0.8`.

## Notes

The medium run is a reproducibility artifact and not yet a polished paper result. It shows that the current online replay policy can keep LSM-Learn overhead far below Always-update, but its accuracy benefit is not yet stable across all four synthetic distributions. A paper-quality RQ4 run should use multiple seeds and may need threshold or lifecycle-policy tuning before final interpretation.
