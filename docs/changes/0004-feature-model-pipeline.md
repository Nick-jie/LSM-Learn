# 0004 - Feature and Model Pipeline

## Summary

Adds the first Python implementation for dataset generation, feature construction, and offline RQ1/RQ2 evaluation.

## Changes

- Adds `scripts/gen_datasets.py` for synthetic datasets and configuration-driven industrial CSV import.
- Adds `scripts/build_features.py` to join raw query traces with state snapshots and emit `samples.csv` plus `feature_manifest.json`.
- Keeps post-execution diagnostic counters out of feature columns.
- Adds lightweight metrics and model helpers with dependency-free fallbacks when scientific Python packages are unavailable.
- Adds `scripts/train_eval.py` for RQ1 and RQ2 result CSVs.

## Notes

The default model name remains `xgboost`, but the implementation falls back to standard libraries or a local linear regressor if optional ML packages are not installed.
