# 0010 - RQ2 Batch Figures

## Summary

Adds reusable scripts for running the point/range RQ2 batch experiment and producing publication-style source CSVs and figures.

## Changes

- Adds `scripts/run_rq2_batch.py`.
- Adds `scripts/plot_rq2_batch.py`.
- Exports per-run ablation metrics, aggregated mean/std/SE summaries, prediction errors, CDF data, and XGBoost feature importance data.
- Generates a Markdown report with experiment settings and short result-analysis scaffolding.

## Outputs

The batch script writes:

- `summary/rq2_ablation_all.csv`
- `summary/rq2_ablation_summary.csv`
- `summary/rq2_dataset_summary.csv`
- `summary/rq2_feature_importance_all.csv`
- `summary/rq2_feature_importance_summary.csv`
- `summary/rq2_predictions.csv`
- `summary/rq2_error_cdf.csv`
- `RQ2实验设置与结果分析.md`
