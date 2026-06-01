# LSM-Learn

LSM-Learn is a research prototype built on top of LevelDB for studying runtime behavior in dynamic LSM-tree systems. It instruments LevelDB to collect query, write, flush, compaction, layout, and latency-related process data, then uses a lightweight Python pipeline to evaluate training-cost-aware and drift-aware model management strategies.

This repository is intended as a reproducible research artifact, not a general-purpose fork of LevelDB.

## What Is Included

- LevelDB source code with low-intrusion LSM-state export support.
- `bench/lsm_bench.cc`, a LevelDB-backed workload runner that exports query traces and state snapshots.
- Synthetic dataset generation for public, self-contained experiments.
- Feature construction, model training, evaluation, drift replay, and plotting scripts.
- Experiment configurations for RQ1-RQ4.
- Reproducibility documentation and exact commands for artifact review.

## Repository Map

| Path | Purpose |
| --- | --- |
| `bench/lsm_bench.cc` | LevelDB-backed workload, trace, and state-snapshot runner |
| `db/lsm_export.cc`, `db/lsm_export.h` | Internal LSM-tree state export helpers |
| `configs/` | Dataset, LevelDB, workload, drift, and experiment configurations |
| `scripts/` | Data generation, feature building, training, evaluation, replay, and plotting |
| `docs/reproducibility.md` | Main reproducibility notes for artifact review |
| `docs/changes/` | Change log for research-prototype modifications |
| `README_LSM_LEARN.md` | Extended artifact README with checklist mapping |

Generated experiment artifacts are intentionally ignored by Git:

- `data/`
- `outputs/`
- `tmp/`
- `build/`

## Quick Start

Validate the default configuration without running the full experiment:

```bash
python scripts/run_all.py --dry-run --config configs/run_default.yaml
```

Install Python dependencies and build the LevelDB benchmark runner:

```bash
python -m pip install -r requirements.txt
cmake -S . -B build -DLEVELDB_BUILD_TESTS=OFF -DLEVELDB_BUILD_BENCHMARKS=ON
cmake --build build --target lsm_bench
```

Run the default end-to-end pipeline:

```bash
python scripts/run_all.py --config configs/run_default.yaml --out outputs/run_001
```

## Exact Result Commands

Run individual research-question pipelines:

```bash
python scripts/run_all.py --config configs/run_default.yaml --out outputs/rq1 --only rq1
python scripts/run_all.py --config configs/run_default.yaml --out outputs/rq2 --only rq2
python scripts/run_all.py --config configs/run_default.yaml --out outputs/rq3 --only rq3
python scripts/run_all.py --config configs/run_default.yaml --out outputs/rq4 --only rq4
```

Expected output files:

| Result | Output |
| --- | --- |
| RQ1 model effectiveness | `outputs/rq1/results/rq1_summary.csv` |
| RQ2 feature ablation | `outputs/rq2/results/rq2_ablation.csv` |
| RQ3 drift replay | `outputs/rq3/results/rq3_window_metrics.csv` |
| RQ4 cost-aware update overhead | `outputs/rq4/results/rq4_overhead.csv` |

The repository also includes seed-based experiment drivers for result tables with variation estimates:

```bash
python scripts/run_rq2_batch.py --out outputs/rq2_point_range_batch_001 --seeds 0,1,2
python scripts/run_rq3_drift_experiment.py --out outputs/rq3_drift_lifecycle_001 --seeds 0,1,2
python scripts/run_rq4_mixed_experiment.py --out outputs/rq4_mixed_001 --seeds 0,1,2
```

These scripts write per-run rows and summary tables with mean, standard deviation, and standard error fields.

## Data

The public artifact uses synthetic key-value datasets generated from `configs/datasets.yaml`:

```bash
python scripts/gen_datasets.py --config configs/datasets.yaml --out data
```

The default public datasets are:

| Dataset | Distribution | Records |
| --- | --- | ---: |
| `Syn-U` | uniform | 1,000,000 |
| `Syn-P` | Poisson gaps | 1,000,000 |
| `Syn-G` | skewed Gaussian | 1,000,000 |
| `Syn-H` | hotspot | 1,000,000 |

Private industrial datasets are optional inputs to the same pipeline and are not required to reproduce the public synthetic results.

## Models and Metrics

Training and offline evaluation are implemented in `scripts/train_eval.py`. Online drift replay is implemented in `scripts/online_replay.py`.

The default learned model is XGBoost with:

- `n_estimators=200`
- `max_depth=6`
- `learning_rate=0.05`
- `objective=reg:squarederror`
- `random_state=0`

Metrics are implemented in `scripts/utils/metrics.py`:

- `MAE`
- `RMSE`
- `MAPE`
- `P95APE`
- `R2`

Runtime reporting includes training time, average per-row inference time, online update time, and overhead ratios where applicable.

## Reproducibility Checklist

For paper submission checklists, see:

- [`docs/reproducibility.md`](docs/reproducibility.md) for assumptions, complexity, data collection, preprocessing, dependencies, run counts, metrics, and infrastructure guidance.
- [`README_LSM_LEARN.md`](README_LSM_LEARN.md) for the expanded artifact checklist mapping.

Recommended high-level answers are:

| Item group | Recommended answer |
| --- | --- |
| Algorithm/model description, assumptions, complexity | Yes |
| Formal theoretical claims and proofs | NA, unless the paper introduces formal theorems |
| Dataset statistics, splits, preprocessing, simulation environment, data collection process | Yes |
| Dependencies, training code, evaluation code, exact commands | Yes |
| Pre-trained models | NA, models are trained from released scripts |
| Hyperparameters, run counts, metrics, variation, runtime, infrastructure | Yes when reported using the documented configs and seed-based scripts |

## Upstream LevelDB

This project is based on Google LevelDB. The original public project is available at <https://github.com/google/leveldb>. The original LevelDB license is retained in [`LICENSE`](LICENSE).
