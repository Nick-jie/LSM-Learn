# 0005 - Online Replay and Plotting

## Summary

Adds the first online replay and plotting layer for RQ3/RQ4, and wires the full pipeline into `scripts/run_all.py`.

## Changes

- Adds `scripts/online_replay.py` for drift-aware window replay and cost-aware update summaries.
- Adds `scripts/plot_results.py` for the four core paper figures.
- Extends `scripts/run_all.py` beyond dry-run so it can generate datasets, build `lsm_bench`, run raw trace collection, build features, run RQ1-RQ4, and create figures.
- Keeps plotting dependency-light: if matplotlib is unavailable, placeholder figure files are written so the pipeline still completes and missing visualization dependencies are explicit.

## Validation

Use a small config first:

```bash
python scripts/run_all.py --config <tiny-run-config> --out <tiny-output-dir>
```
