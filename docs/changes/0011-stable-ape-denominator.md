# 0011 - Stable APE Denominator

## Summary

Stabilizes APE/MAPE calculations for microsecond-level point query latencies.

## Changes

- Uses `max(1.0, observed_latency)` as the denominator for absolute percentage error.
- Applies the same denominator in the RQ2 prediction/CDF export.

## Motivation

Point queries can complete within the one-microsecond timer resolution and appear as `0 us`. Dividing by a near-zero denominator makes MAPE numerically meaningless. A one-microsecond floor keeps the metric stable while preserving the relative-error interpretation for measured latencies.
