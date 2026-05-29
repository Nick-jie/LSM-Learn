# Change 0020: RQ3 Drift Lifecycle Experiment

## Summary

Adds the RQ3 drift-aware lifecycle experiment pipeline for evaluating whether model lifecycle management maintains query-cost prediction validity under workload and LSM-tree layout drift.

## Changes

- Adds hotspot-shift query sampling to `bench/lsm_bench.cc`.
  - Workload and mixed drift scenarios can move the queried key range from a pre-drift percentile band to drift/post-drift percentile bands.
  - Layout-only drift keeps query sampling unchanged and uses write bursts to perturb the LSM-tree state.
- Strengthens `scripts/online_replay.py`.
  - Supports explicit initial training windows and evaluation start windows.
  - Adds `LL-Always` as a high-update-cost reference.
  - Computes feature shift, pre-drift error degradation, drift score, update actions, and detection delay fields.
  - Includes run id and seed in RQ3 window-level output.
- Adds `scripts/run_rq3_drift_experiment.py`.
  - Runs workload, layout, and mixed drift scenarios across configured datasets and seeds.
  - Exports per-window replay metrics, per-run lifecycle metrics, aggregated summary tables, LaTeX output, and RQ3 curve figures.
- Updates `configs/experiments/rq3.yaml` with the default lifecycle methods and window boundaries.

## Rationale

RQ3 is about prediction validity under temporal evolution rather than static offline accuracy. The experiment therefore uses window-based replay: a model is trained on early windows, evaluated over later windows, and updated only according to each lifecycle policy. This separates static prediction quality from lifecycle behavior such as drift detection, recovery speed, and retraining cost.

## Verification

- Built `lsm_bench` with CMake.
- Ran Python syntax checks for the modified RQ3 scripts.
- Ran a smoke RQ3 pipeline on `Syn-U`, `workload` drift, `seed=0`, and 20 queries per window. The run produced replay metrics, lifecycle summaries, LaTeX output, and figures under `outputs/rq3_smoke_test`.
