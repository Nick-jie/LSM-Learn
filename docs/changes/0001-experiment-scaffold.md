# 0001 - LSM-Learn Experiment Scaffold

## Summary

Adds the initial experiment-facing project structure for the LSM-Learn prototype without changing LevelDB runtime behavior.

## Changes

- Adds YAML configs for datasets, LevelDB options, default runs, and RQ1-RQ4 experiments.
- Adds Python utility modules for config loading, output directories, JSON/CSV writing, and run logging.
- Adds `scripts/run_all.py --dry-run` as the first pipeline entrypoint.
- Adds dependency and README notes for the research workflow.
- Extends `.gitignore` to keep generated datasets, run outputs, temporary DBs, and Python caches out of source control.

## Validation

Run:

```bash
python scripts/run_all.py --dry-run --config configs/run_default.yaml
```
