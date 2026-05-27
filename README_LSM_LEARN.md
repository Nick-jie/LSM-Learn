# LSM-Learn Experiment Prototype

This repository keeps LevelDB as the source of real LSM-tree runtime behavior and adds a lightweight research pipeline around it.

The C++ layer is responsible for loading key-value data, executing point and range workloads, exporting query traces, and snapshotting LSM-tree state. The Python layer is responsible for dataset generation, feature construction, model training, drift replay, cost-aware update analysis, and plotting.

Start with:

```bash
python scripts/run_all.py --dry-run --config configs/run_default.yaml
```

Large generated artifacts are intentionally ignored by Git:

- `data/`
- `outputs/`
- `tmp/`

Every non-trivial implementation change should be documented under `docs/changes/` and committed separately.
