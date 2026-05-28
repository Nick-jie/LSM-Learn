# 0012 - Point Negative Lookup Features

## Summary

Adds explicit positive/negative lookup labels and features for point-query experiments.

## Changes

- Adds `point_lookup_kind` and `point_lookup_found` to `query_trace.csv`.
- Adds workload features `feature_point_lookup_positive` and `feature_point_lookup_negative`.
- Updates the default and RQ2 batch workload to use `point_positive_ratio: 0.5`, producing approximately 50% negative point lookups.

## Motivation

Negative point lookups expose more structure-sensitive read-path behavior because LevelDB must rule out candidate SSTables before returning NotFound. Making positive/negative status explicit helps the model separate lookup modes without using post-execution latency-derived information.
