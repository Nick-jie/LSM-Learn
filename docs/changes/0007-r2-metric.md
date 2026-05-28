# 0007 - R2 Evaluation Metric

## Summary

Adds coefficient of determination (`R2`) to regression evaluation outputs.

## Changes

- Adds a dependency-free `r2_score` helper to `scripts/utils/metrics.py`.
- Includes `R2` in RQ1 and RQ2 result CSVs.
- Includes `R2` in RQ3 window-level replay metrics for consistency.

## Motivation

MAE, RMSE, MAPE, and P95APE describe error magnitude and tail behavior, while `R2` helps report how much latency variance the model explains.
