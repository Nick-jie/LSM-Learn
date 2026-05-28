# 0008 - Complex Range Runner Support

## Summary

Enhances the LSM-Learn benchmark runner and feature builder for more complex range-query experiments.

## Changes

- Adds optional `workload.range_lengths.very_long` bucket support.
- Adds configurable `workload.write_burst` controls for pre-drift, drift, and post-drift windows.
- Keeps inserted burst keys in the benchmark's sampling key set so later ranges can cross newly flushed data.
- Extends `query_trace.csv` with per-level candidate SSTable counts and candidate bytes.
- Adds per-level candidate SSTable features and candidate bytes to `samples.csv` under `query_conditioned_structural`.

## Motivation

These features make it easier to create experiments where range queries cross more levels and where level-wise layout and query-conditioned structure both affect latency.
