# 0003 - LSM Benchmark Runner

## Summary

Adds `lsm_bench`, a LevelDB-backed workload runner that exports raw query traces and LSM-tree state snapshots for the Python experiment pipeline.

## Changes

- Adds `bench/lsm_bench.cc` with a lightweight YAML-subset config reader.
- Loads `key,value` CSV datasets into LevelDB with configurable write batching.
- Executes point and range queries across configured windows.
- Emits fixed-schema `raw/query_trace.csv` and `raw/state_snapshots.csv`.
- Uses the internal state exporter to estimate candidate SSTables, level checks, range overlaps, iterator count, and merge fan-in before query execution.
- Preserves low-intrusion counters that are not yet collected as `NA` and records them in `metadata.json`.
- Adds a CMake `lsm_bench` target under `LEVELDB_BUILD_BENCHMARKS`.

## Validation

Build with:

```bash
cmake -S . -B build -DLEVELDB_BUILD_TESTS=OFF -DLEVELDB_BUILD_BENCHMARKS=ON
cmake --build build --target lsm_bench
```
