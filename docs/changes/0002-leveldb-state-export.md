# 0002 - LevelDB State Export

## Summary

Adds an internal, read-only export layer for the LSM-Learn experiment runner. The public `leveldb::DB` API is unchanged.

## Changes

- Adds `db/lsm_export.{h,cc}` with structures for SSTable metadata, compaction stats, state snapshots, and query overlap estimates.
- Adds internal `DBImpl` methods to export current live SSTable metadata, level-wise file/byte counts, compaction counters, memtable size, immutable memtable state, and compaction pressure indicators.
- Adds `Version` and `VersionSet` helpers that expose live SSTable file number, size, level, and user-key range to the internal exporter.
- Adds query interval overlap estimation for candidate SSTables, per-level candidate counts, L0 overlap degree, iterator count, and merge fan-in.

## Notes

The exporter is designed for research instrumentation and benchmark code in this repository. It intentionally avoids adding public LevelDB API surface.
