# Change 0021: RQ3-v2 Layout Drift Controls and Figure Sources

## Summary

Extends the RQ3 lifecycle experiment runner so stronger layout-drift variants can be configured from the command line and so each run exports source tables and PNG illustration figures for the planned RQ3 subsection.

## Changes

- Adds configurable workload and LevelDB intensity parameters to `scripts/run_rq3_drift_experiment.py`.
  - Point/range mix can be controlled with `--point-ratio`.
  - Range-length buckets can be controlled with `--range-short`, `--range-medium`, `--range-long`, and `--range-very-long`.
  - Layout drift write intensity can be controlled with `--drift-writes`, `--post-writes`, and `--write-value-size`.
  - File-generation pressure can be controlled with `--write-buffer-mb`, `--max-file-size-mb`, and `--block-cache-mb`.
- Adds figure source data exports.
  - `figure_source/fig1_window_mape_curve.csv`
  - `figure_source/fig2_drift_score_actions.csv`
  - `figure_source/fig3_update_cost_tradeoff.csv`
- Adds PNG fallback plotting without external plotting dependencies.
  - This keeps the experiment reproducible even on systems without matplotlib.
  - The PNGs are intended as quick visual previews; the CSV source tables are the authoritative data for final plotting.

## Rationale

The first RQ3 run showed a strong workload-drift result, but layout-only drift did not sufficiently invalidate the static model. RQ3-v2 needs range-heavy workloads and stronger write bursts to make LSM-tree layout evolution more visible in query latency and in lifecycle behavior.

## Verification

- Ran Python syntax checks for `scripts/run_rq3_drift_experiment.py`.
- Ran an RQ3-v2 smoke experiment on `Syn-U`, `layout`, `seed=0`, and 10 queries per window with range-only queries and stronger write bursts.
- Verified that summary CSVs, figure source CSVs, and PNG preview figures were produced under `outputs/rq3_v2_smoke`.
