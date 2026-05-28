# Change 0016: RQ2 Long Table and MLP Stability

## Summary

Fixes the RQ2 long-format source table schema and stabilizes the MLP baseline used in model-comparison data generation.

## Changes

- Writes `rq2_figures_long_metrics.csv` with the union of all row fields so Fig. 3 model labels are retained.
- Wraps the MLP baseline in `TransformedTargetRegressor` so both input features and target latency are standardized during training.

## Rationale

The long-format table mixes feature-ablation rows and model-comparison rows. Using only the first row's columns dropped model-comparison fields. Target scaling also avoids unstable MLP optimization on latency values with different task scales.
