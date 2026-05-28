# 0009 - Configured Drift Windows

## Summary

Fixes benchmark drift phase handling so both the start and end of `drift.drift_windows` come from configuration.

## Changes

- Parses `drift.drift_windows: [begin, end]` in `lsm_bench`.
- Updates key sampling after configured write bursts so newly inserted keys can be selected by later queries.

## Motivation

Complex layout-drift experiments need precise window boundaries and need post-burst queries to observe the newly created key ranges.
