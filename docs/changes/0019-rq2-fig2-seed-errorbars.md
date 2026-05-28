# Change 0019: RQ2 Fig2 Seed-Based Error Bars

## Summary

Fixes the RQ2 Fig. 2 BatchPoint-256 ablation aggregation so that its error bars are based on dataset-specific LevelDB seeds.

## Changes

- Updates `scripts/prepare_rq2_plot_source_tables.py` so Fig. 2 evaluates each `dataset_seed` run separately, then reports mean, standard deviation, and standard error across the three runs.
- Keeps Fig. 2 fixed to `batch_size=256` and uses the configured random split seed inside each run.
- Updates the generated report text to state that Fig. 1 and Fig. 2 both use dataset-specific seed variation, while Fig. 3 still uses pooled random holdout split variation.

## Rationale

The previous error-bar export pooled the three BatchPoint-256 runs per dataset and averaged across several random holdout splits. For small batch-point test sets, R2 can become unstable when a split has very low target variance, which caused misleading negative R2 values for Syn-G. Using the three LevelDB seeds as repeats matches the Range aggregation protocol and better reflects workload/layout seed variation.
