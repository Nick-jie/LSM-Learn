# Reproducibility Notes

This document summarizes the reproducibility material for the LSM-Learn LevelDB research prototype. It is intended to complement the paper text and to serve as the code artifact entry point for reviewers.

## Experimental Setting

The system instruments LevelDB as a dynamic LSM-tree runtime. The C++ benchmark runner loads key-value data into LevelDB, executes point and range workloads, records query latency, and exports LSM-tree state snapshots. The Python pipeline converts the raw traces into features, trains latency predictors, replays drift scenarios, evaluates update policies, and plots result files.

The main artifact components are:

- `bench/lsm_bench.cc`: LevelDB-backed trace and state-snapshot runner.
- `db/lsm_export.cc` and `db/lsm_export.h`: internal LevelDB state export helpers.
- `scripts/gen_datasets.py`: synthetic dataset generator.
- `scripts/build_features.py`: raw trace to model feature conversion.
- `scripts/train_eval.py`: model training and offline evaluation.
- `scripts/online_replay.py`: online drift replay and model update policy evaluation.
- `scripts/plot_results.py`: result plotting.
- `configs/`: dataset, LevelDB, workload, drift, and experiment configurations.

## Assumptions

The experiments assume that LevelDB is a representative single-node LSM-tree implementation for studying runtime layout and workload dynamics. Synthetic workloads are used to make the public artifact self-contained and reproducible. Industrial datasets can be plugged into the same pipeline when available, but private datasets are not required to reproduce the public synthetic results.

The prediction target is query latency in microseconds. The feature space combines workload descriptors, global structural state, level-wise structural state, query-conditioned structural estimates, and runtime counters. The model-management experiments treat retraining/update cost as part of the optimization objective rather than assuming model updates are free.

## Complexity

Let `N` be the number of records loaded into LevelDB, `Q` be the number of executed queries, `F` be the number of generated features, `T` be the number of trees in the learned ensemble, and `D` be the maximum tree depth.

Dataset generation writes `N` records and uses `O(N)` time and output space. Loading the dataset into LevelDB performs `N` writes; the end-to-end cost follows LevelDB write behavior and includes memtable flush and compaction overhead. Trace collection runs `Q` operations and records one query row per operation, so the additional trace output is `O(Q)` rows.

Feature construction reads query traces and state snapshots and emits one feature vector per query. Its time complexity is `O(QF)` after the raw LevelDB state rows are available, and its output size is `O(QF)`.

For XGBoost-style tree ensembles, training cost depends on implementation details and data-dependent split search. For artifact reporting, the practical cost is measured directly as `training_time_s`. Prediction uses `T` trees of depth up to `D`, so per-query inference is approximately `O(TD)` and is reported as `avg_inference_us`.

Online replay processes windows sequentially. If there are `W` windows and `U` model updates, replay overhead is the cost of scanning the window data plus `U` training/update events. The artifact reports update count, total update time, cost-benefit ratio, and overhead ratio for the cost-aware methods.

## Datasets

The public synthetic datasets are generated from `configs/datasets.yaml`:

| Dataset | Type | Records | Key space | Main parameter |
| --- | --- | ---: | ---: | --- |
| `Syn-U` | uniform | 1,000,000 | 1,000,000,000 | uniform keys |
| `Syn-P` | Poisson gaps | 1,000,000 | 1,000,000,000 | `gap_lambda=667` |
| `Syn-G` | skewed Gaussian | 1,000,000 | 1,000,000,000 | `mean=32000000`, `std=12000000` |
| `Syn-H` | hotspot | 1,000,000 | 1,000,000,000 | `hotspot_ratio=0.1`, `hotspot_record_ratio=0.8` |

Generate the datasets with:

```bash
python scripts/gen_datasets.py --config configs/datasets.yaml --out data
```

Generated data and run outputs are intentionally excluded from Git through the normal artifact layout:

- `data/`
- `outputs/`
- `tmp/`

## Data Collection and Preprocessing

The public trace collection process is:

1. Generate synthetic key-value CSV files.
2. Build the LevelDB benchmark runner.
3. Load data into LevelDB using the configured write batch size and LevelDB options.
4. Execute configured point and range workloads across windows.
5. Export `raw/query_trace.csv` and `raw/state_snapshots.csv`.
6. Convert raw runtime rows into `features/samples.csv` and `features/feature_manifest.json`.
7. Train and evaluate the configured models.

The default workload configuration is in `configs/run_default.yaml`. The default random seed is `0`. The RQ1 offline split uses:

- train: 60%
- validation: 20%
- test: 20%

The online replay experiments use window-based splits and start evaluation after the configured initial training windows.

No public synthetic records are excluded by default. Fields that are not collected by low-intrusion LevelDB instrumentation are recorded explicitly as unavailable or neutral values rather than silently removed.

## Dependencies

Python dependencies are listed in `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

The C++ benchmark requires a C++ compiler and CMake:

```bash
cmake -S . -B build -DLEVELDB_BUILD_TESTS=OFF -DLEVELDB_BUILD_BENCHMARKS=ON
cmake --build build --target lsm_bench
```

## Exact Commands

Dry-run configuration validation:

```bash
python scripts/run_all.py --dry-run --config configs/run_default.yaml
```

Full default pipeline:

```bash
python scripts/run_all.py --config configs/run_default.yaml --out outputs/run_001
```

Run individual research questions:

```bash
python scripts/run_all.py --config configs/run_default.yaml --out outputs/rq1 --only rq1
python scripts/run_all.py --config configs/run_default.yaml --out outputs/rq2 --only rq2
python scripts/run_all.py --config configs/run_default.yaml --out outputs/rq3 --only rq3
python scripts/run_all.py --config configs/run_default.yaml --out outputs/rq4 --only rq4
```

Expected result files:

| Result | Output file |
| --- | --- |
| RQ1 model effectiveness | `outputs/rq1/results/rq1_summary.csv` |
| RQ2 feature ablation | `outputs/rq2/results/rq2_ablation.csv` |
| RQ3 drift replay | `outputs/rq3/results/rq3_window_metrics.csv` |
| RQ4 cost-aware update overhead | `outputs/rq4/results/rq4_overhead.csv` |

## Models and Hyperparameters

The default learned model is XGBoost:

- `n_estimators=200`
- `max_depth=6`
- `learning_rate=0.05`
- `objective=reg:squarederror`
- `random_state=0`

Fallback and baseline models are implemented in `scripts/utils/models.py`, including a traditional cost model, a mean regressor, a linear regressor, random forest, and MLP variants.

Drift replay and cost-aware update parameters are encoded in:

- `configs/experiments/rq3.yaml`
- `configs/experiments/rq4.yaml`

## Metrics and Runs

Regression metrics are implemented in `scripts/utils/metrics.py`:

- `MAE`: mean absolute error.
- `RMSE`: root mean squared error.
- `MAPE`: mean absolute percentage error.
- `P95APE`: 95th percentile absolute percentage error.
- `R2`: coefficient of determination.

Runtime and overhead outputs include:

- `training_time_s`
- `avg_inference_us`
- `num_updates`
- `total_update_time_s`
- `CBR`
- `overhead_ratio`

The default configuration uses one deterministic seed, `seed=0`. When seed-based RQ scripts and source-table scripts are used, report the generated central tendency and variation fields from the corresponding output tables. If only the default single-seed command is used, report the result as a single-run measurement.

## Computing Infrastructure

For artifact submission, report the machine used to generate final numbers, including:

- operating system and version
- CPU model and core count
- memory size
- storage type if relevant to LevelDB latency
- compiler and CMake versions
- Python version
- key Python package versions

The artifact records runtime measurements, but it does not estimate energy consumption.

## Checklist Mapping

| Checklist item | Artifact support |
| --- | --- |
| 1.1 Description of setting, algorithm, or model | README, this document, `configs/`, `scripts/` |
| 1.2 Assumptions | `Assumptions` section |
| 1.3 Complexity | `Complexity` section |
| 2.1 Theoretical claims | NA unless the paper adds formal theorems |
| 2.2 Proofs | NA unless the paper adds formal theorems |
| 3.1 Dataset statistics | `Datasets` section |
| 3.2 Splits | `Data Collection and Preprocessing` section and configs |
| 3.3 Preprocessing | `Data Collection and Preprocessing` section |
| 3.4 Dataset or simulation environment | Synthetic generator and LevelDB runner |
| 3.5 New data collection process | Trace collection workflow |
| 4.1 Dependencies | `requirements.txt`, CMake commands |
| 4.2 Training code | `scripts/train_eval.py`, `scripts/online_replay.py` |
| 4.3 Evaluation code | `scripts/train_eval.py`, `scripts/online_replay.py`, metrics utilities |
| 4.4 Pre-trained models | NA; models are trained from released scripts |
| 4.5 README results and exact commands | README and `Exact Commands` section |
| 5.1 Hyperparameters | `Models and Hyperparameters` section and configs |
| 5.2 Number of runs | `Metrics and Runs` section |
| 5.3 Measures/statistics | `Metrics and Runs` section |
| 5.4 Central tendency and variation | Seed-based source tables when used; otherwise single-run reporting |
| 5.5 Runtime or energy cost | Runtime fields are reported; energy is not estimated |
| 5.6 Infrastructure | `Computing Infrastructure` section |
