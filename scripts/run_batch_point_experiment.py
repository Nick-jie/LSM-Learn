#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

from utils.io import ensure_dir, write_csv, write_json
from utils.metrics import regression_metrics
from utils.models import make_regressor, timed_fit, timed_predict


FEATURE_SETTINGS = {
    "W": {"workload"},
    "W+G": {"workload", "structural_global"},
    "W+L": {"workload", "structural_levelwise"},
    "W+Q": {"workload", "query_conditioned_structural"},
    "Full": {
        "workload",
        "structural_global",
        "structural_levelwise",
        "query_conditioned_structural",
        "runtime",
    },
}


DATASETS = {
    "Syn-U": {
        "distribution": "uniform",
        "num_records": 120000,
        "key_space": 5000000,
        "value_size_bytes": 128,
    },
    "Syn-P": {
        "distribution": "poisson",
        "num_records": 120000,
        "key_space": 5000000,
        "gap_lambda": 28,
        "value_size_bytes": 128,
    },
    "Syn-G": {
        "distribution": "skewed_gaussian",
        "num_records": 120000,
        "key_space": 5000000,
        "mean": 1600000,
        "std": 650000,
        "value_size_bytes": 128,
    },
    "Syn-H": {
        "distribution": "hotspot",
        "num_records": 120000,
        "key_space": 5000000,
        "hotspot_ratio": 0.10,
        "hotspot_record_ratio": 0.80,
        "value_size_bytes": 128,
    },
}


def write_yaml(path: Path, data: Any, indent: int = 0) -> None:
    def render(value: Any, depth: int) -> list[str]:
        lines: list[str] = []
        prefix = " " * depth
        if isinstance(value, dict):
            for key, item in value.items():
                if isinstance(item, dict):
                    lines.append(f"{prefix}{key}:")
                    lines.extend(render(item, depth + 2))
                elif isinstance(item, list):
                    inner = ", ".join(str(x).lower() if isinstance(x, bool) else str(x) for x in item)
                    lines.append(f"{prefix}{key}: [{inner}]")
                elif isinstance(item, bool):
                    lines.append(f"{prefix}{key}: {str(item).lower()}")
                else:
                    lines.append(f"{prefix}{key}: {item}")
        return lines

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(render(data, indent)) + "\n", encoding="utf-8")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def as_float(value: Any) -> float:
    try:
        if value in {None, "", "NA"}:
            return 0.0
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def select_features(manifest: dict[str, str], setting: str) -> list[str]:
    groups = FEATURE_SETTINGS[setting]
    return [name for name, group in manifest.items() if group in groups]


def matrix(rows: list[dict[str, str]], features: list[str]) -> list[list[float]]:
    return [[as_float(row.get(feature, 0.0)) for feature in features] for row in rows]


def target(rows: list[dict[str, str]]) -> list[float]:
    return [as_float(row["target_latency_us"]) for row in rows]


def test_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    selected = [row for row in rows if row.get("split") == "test"]
    return selected if selected else rows


def mean_std(values: list[float]) -> tuple[float, float, float]:
    if not values:
        return 0.0, 0.0, 0.0
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    se = std / math.sqrt(len(values)) if values else 0.0
    return mean, std, se


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int((pct / 100.0) * (len(ordered) - 1)))
    return ordered[index]


def run_cmd(cmd: list[str], cwd: Path) -> None:
    print("[RUN]", " ".join(cmd))
    subprocess.check_call(cmd, cwd=cwd)


def dataset_config(dataset: str, seed: int) -> dict[str, Any]:
    spec = dict(DATASETS[dataset])
    return {"seed": seed, "datasets": {dataset: {"type": "synthetic", **spec}}}


def bench_config(dataset: str, seed: int, out_dir: Path, queries_per_window: int) -> dict[str, Any]:
    return {
        "run_id": f"batch_point_{dataset}_s{seed}",
        "seed": seed,
        "output_dir": str(out_dir),
        "dataset": {"name": dataset, "path": f"data/synthetic/{dataset}.csv"},
        "leveldb": {
            "create_if_missing": True,
            "compression": False,
            "bloom_bits_per_key": 10,
            "write_buffer_size_mb": 1,
            "max_file_size_mb": 1,
            "block_cache_mb": 64,
            "block_size_kb": 4,
            "restart_interval": 16,
        },
        "load": {"batch_size": 500, "compact_after_load": False},
        "workload": {
            "name": "batch_point_lookup",
            "num_windows": 20,
            "queries_per_window": queries_per_window,
            "read_write_ratio": 1.0,
            "point_ratio": 1.0,
            "range_ratio": 0.0,
            "point_positive_ratio": 0.5,
            "range_lengths": {
                "short": [10, 100],
                "medium": [100, 1000],
                "long": [1000, 10000],
                "very_long": [10000, 25000],
            },
            "write_burst": {
                "enabled": True,
                "pre_drift": 0,
                "drift": 1500,
                "post_drift": 300,
                "value_size_bytes": 256,
            },
        },
        "drift": {
            "enabled": True,
            "scenario": "layout",
            "drift_windows": [7, 13],
        },
        "snapshot": {"interval_queries": queries_per_window},
    }


def feature_importances(model: Any, features: list[str]) -> list[tuple[str, float]]:
    values = getattr(model, "feature_importances_", None)
    if values is None:
        return []
    return [(feature, float(value)) for feature, value in zip(features, list(values))]


def evaluate_run(
    samples_path: Path,
    dataset: str,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    rows = read_csv(samples_path)
    manifest = json.loads(samples_path.with_name("feature_manifest.json").read_text(encoding="utf-8"))
    result_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    cdf_rows: list[dict[str, Any]] = []
    importance_rows: list[dict[str, Any]] = []

    for batch_size in sorted({int(as_float(row["batch_size"])) for row in rows}):
        subset = [row for row in rows if int(as_float(row["batch_size"])) == batch_size]
        train = [row for row in subset if row.get("split") == "train"]
        test = test_rows(subset)
        if not subset or not train or not test:
            continue
        for setting in FEATURE_SETTINGS:
            features = select_features(manifest, setting)
            model = make_regressor("xgboost", features)
            train_time = timed_fit(model, matrix(train, features), target(train))
            pred, inference_us = timed_predict(model, matrix(test, features))
            y_true = target(test)
            metrics = regression_metrics(y_true, pred)
            result_rows.append(
                {
                    "dataset": dataset,
                    "seed": seed,
                    "batch_size": batch_size,
                    "feature_setting": setting,
                    "model": "xgboost",
                    "MAE": metrics["MAE"],
                    "RMSE": metrics["RMSE"],
                    "MAPE": metrics["MAPE"],
                    "P95APE": metrics["P95APE"],
                    "R2": metrics["R2"],
                    "num_samples": len(subset),
                    "num_test_samples": len(test),
                    "training_time_s": train_time,
                    "avg_inference_us": inference_us,
                }
            )

            if setting in {"W", "W+Q", "Full"}:
                apes = []
                for row, observed, predicted in zip(test, y_true, pred):
                    ape = abs(observed - predicted) / max(1.0, abs(observed)) * 100.0
                    apes.append(ape)
                    prediction_rows.append(
                        {
                            "dataset": dataset,
                            "seed": seed,
                            "batch_size": batch_size,
                            "feature_setting": setting,
                            "sample_id": row.get("sample_id", ""),
                            "observed_latency_us": observed,
                            "predicted_latency_us": predicted,
                            "absolute_percentage_error": ape,
                        }
                    )
                for pct in range(0, 101):
                    cdf_rows.append(
                        {
                            "dataset": dataset,
                            "seed": seed,
                            "batch_size": batch_size,
                            "feature_setting": setting,
                            "ape_percent": percentile(apes, pct),
                            "cdf": pct / 100.0,
                        }
                    )

            if setting == "Full":
                for feature, value in feature_importances(model, features):
                    importance_rows.append(
                        {
                            "dataset": dataset,
                            "seed": seed,
                            "batch_size": batch_size,
                            "feature": feature,
                            "importance": value,
                        }
                    )

    mixed_train = [row for row in rows if row.get("split") == "train"]
    mixed_test = test_rows(rows)
    for setting in FEATURE_SETTINGS:
        features = select_features(manifest, setting)
        model = make_regressor("xgboost", features)
        train_time = timed_fit(model, matrix(mixed_train, features), target(mixed_train))
        pred, inference_us = timed_predict(model, matrix(mixed_test, features))
        y_true = target(mixed_test)
        metrics = regression_metrics(y_true, pred)
        result_rows.append(
            {
                "dataset": dataset,
                "seed": seed,
                "batch_size": "mixed",
                "feature_setting": setting,
                "model": "xgboost",
                "MAE": metrics["MAE"],
                "RMSE": metrics["RMSE"],
                "MAPE": metrics["MAPE"],
                "P95APE": metrics["P95APE"],
                "R2": metrics["R2"],
                "num_samples": len(rows),
                "num_test_samples": len(mixed_test),
                "training_time_s": train_time,
                "avg_inference_us": inference_us,
            }
        )

    return result_rows, prediction_rows, cdf_rows, importance_rows


def aggregate_results(all_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    summary_rows: list[dict[str, Any]] = []
    dataset_rows: list[dict[str, Any]] = []
    metrics = ["MAE", "RMSE", "MAPE", "P95APE", "R2"]
    batch_sizes = sorted({str(row["batch_size"]) for row in all_rows}, key=lambda item: (item == "mixed", item))

    for batch_size in batch_sizes:
        for setting in FEATURE_SETTINGS:
            subset = [
                row
                for row in all_rows
                if str(row["batch_size"]) == batch_size and row["feature_setting"] == setting
            ]
            output: dict[str, Any] = {
                "batch_size": batch_size,
                "feature_setting": setting,
                "num_runs": len(subset),
            }
            for metric in metrics:
                mean, std, se = mean_std([float(row[metric]) for row in subset])
                output[f"{metric}_mean"] = mean
                output[f"{metric}_std"] = std
                output[f"{metric}_se"] = se
            summary_rows.append(output)

    for dataset in DATASETS:
        for batch_size in batch_sizes:
            for setting in ["W", "W+Q", "Full"]:
                subset = [
                    row
                    for row in all_rows
                    if row["dataset"] == dataset
                    and str(row["batch_size"]) == batch_size
                    and row["feature_setting"] == setting
                ]
                output = {
                    "dataset": dataset,
                    "batch_size": batch_size,
                    "feature_setting": setting,
                    "num_runs": len(subset),
                }
                for metric in metrics:
                    mean, std, se = mean_std([float(row[metric]) for row in subset])
                    output[f"{metric}_mean"] = mean
                    output[f"{metric}_std"] = std
                    output[f"{metric}_se"] = se
                dataset_rows.append(output)

    return summary_rows, dataset_rows


def aggregate_importance(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    batch_sizes = sorted({str(row["batch_size"]) for row in rows}, key=lambda item: (item == "mixed", item))
    for batch_size in batch_sizes:
        features = sorted({row["feature"] for row in rows if str(row["batch_size"]) == batch_size})
        for feature in features:
            values = [
                float(row["importance"])
                for row in rows
                if str(row["batch_size"]) == batch_size and row["feature"] == feature
            ]
            mean, std, se = mean_std(values)
            output.append(
                {
                    "batch_size": batch_size,
                    "feature": feature,
                    "importance_mean": mean,
                    "importance_std": std,
                    "importance_se": se,
                    "num_runs": len(values),
                }
            )
    return output


def write_report(
    out_dir: Path,
    summary: list[dict[str, Any]],
    dataset_summary: list[dict[str, Any]],
    batch_sizes: list[int],
    queries_per_window: int,
    seeds: list[int],
) -> None:
    def find(batch_size: str, setting: str) -> dict[str, Any]:
        for row in summary:
            if str(row["batch_size"]) == batch_size and row["feature_setting"] == setting:
                return row
        return {}

    fixed = find(str(batch_sizes[-1]), "Full")
    fixed_w = find(str(batch_sizes[-1]), "W")
    mixed = find("mixed", "Full")
    reduction = 0.0
    if fixed and fixed_w and float(fixed_w["MAPE_mean"]):
        reduction = (float(fixed_w["MAPE_mean"]) - float(fixed["MAPE_mean"])) / float(fixed_w["MAPE_mean"]) * 100.0

    lines = [
        "# Batch Point Lookup Prediction Experiment Report",
        "",
        "## 实验设置",
        "",
        "- 目标：将单次 point lookup latency 提升到 batch-level total latency，降低微秒级噪声影响。",
        "- 数据集：Syn-U, Syn-P, Syn-G, Syn-H。",
        f"- Seeds：{', '.join(str(seed) for seed in seeds)}。",
        f"- 每个 run：120,000 records, 20 windows, {queries_per_window} point queries/window。",
        f"- Batch sizes：{', '.join(str(size) for size in batch_sizes)}；另报告 mixed batch-size 训练/测试结果。",
        "- 查询类型：全部为 point lookup。",
        "- positive/negative 设置：point_positive_ratio=0.5。",
        "- Layout drift：windows [7,13] 每 window 追加 1500 writes；post-drift 每 window 追加 300 writes。",
        "- 切分方式：按 window 做时间切分，0-11 train，12-15 valid，16-19 test。",
        "- 模型：XGBoost。",
        "- 主目标：batch total latency_us。",
        "- 指标：MAE, RMSE, MAPE, P95APE, R2。",
        "",
        "## 原始数据文件",
        "",
        "- 每个 run 的完整指标：summary/batch_point_ablation_all.csv",
        "- 汇总指标：summary/batch_point_ablation_summary.csv",
        "- Dataset-wise 汇总：summary/batch_point_dataset_summary.csv",
        "- XGBoost 特征重要性：summary/batch_point_feature_importance_summary.csv",
        "- 预测明细样本：summary/batch_point_predictions.csv",
        "- Error CDF 数据：summary/batch_point_error_cdf.csv",
        "",
        "## 简要结果分析",
        "",
        f"- 固定 batch_size={batch_sizes[-1]} 时，Full 相比 W 的平均 MAPE 降幅约为 {reduction:.2f}%。",
    ]
    if fixed:
        lines.append(
            f"- 固定 batch_size={batch_sizes[-1]} 的 Full：MAPE={float(fixed['MAPE_mean']):.4f}%，R2={float(fixed['R2_mean']):.4f}。"
        )
    if mixed:
        lines.append(
            f"- Mixed batch-size 的 Full：MAPE={float(mixed['MAPE_mean']):.4f}%，R2={float(mixed['R2_mean']):.4f}。"
        )
    lines.extend(
        [
            "- 与单次 point lookup 相比，batch total latency 的信号更稳定，R2 通常更适合作为论文中的点查询类任务。",
            "- 固定 batch-size 结果更能说明结构特征是否有效；mixed 结果更能说明模型是否能处理不同批量规模。",
            "",
            "## Summary 表",
            "",
            "| Batch size | Setting | MAE mean | RMSE mean | MAPE mean | P95APE mean | R2 mean |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in summary:
        lines.append(
            f"| {row['batch_size']} | {row['feature_setting']} | "
            f"{float(row['MAE_mean']):.4f} | {float(row['RMSE_mean']):.4f} | "
            f"{float(row['MAPE_mean']):.4f} | {float(row['P95APE_mean']):.4f} | "
            f"{float(row['R2_mean']):.4f} |"
        )
    (out_dir / "Batch点查询实验设置与结果分析.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run batch point lookup prediction experiments.")
    parser.add_argument("--out", default="outputs/batch_point_lookup_001")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--batch-sizes", default="16,64,256,1024")
    parser.add_argument("--queries-per-window", type=int, default=1200)
    parser.add_argument("--skip-runs", action="store_true")
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[1]
    out_dir = ensure_dir(args.out)
    configs_dir = ensure_dir(out_dir / "configs")
    per_run_dir = ensure_dir(out_dir / "per_run")
    summary_dir = ensure_dir(out_dir / "summary")
    seeds = [int(item.strip()) for item in args.seeds.split(",") if item.strip()]
    batch_sizes = [int(item.strip()) for item in args.batch_sizes.split(",") if item.strip()]

    all_results: list[dict[str, Any]] = []
    all_predictions: list[dict[str, Any]] = []
    all_cdf: list[dict[str, Any]] = []
    all_importance: list[dict[str, Any]] = []

    if not args.skip_runs:
        run_cmd(["cmake", "--build", "build", "--target", "lsm_bench"], repo)

    for dataset in DATASETS:
        for seed in seeds:
            run_name = f"{dataset}_s{seed}"
            run_out = per_run_dir / run_name
            dataset_cfg = configs_dir / f"{run_name}_dataset.yaml"
            bench_cfg = configs_dir / f"{run_name}_bench.yaml"
            write_yaml(dataset_cfg, dataset_config(dataset, seed))
            write_yaml(bench_cfg, bench_config(dataset, seed, run_out, args.queries_per_window))
            if not args.skip_runs:
                run_cmd([sys.executable, "scripts/gen_datasets.py", "--config", str(dataset_cfg), "--out", "data"], repo)
                run_cmd(["build/lsm_bench", "--config", str(bench_cfg), "--out", str(run_out)], repo)
            if not args.skip_runs or not (run_out / "batch_features/samples.csv").exists():
                run_cmd(
                    [
                        sys.executable,
                        "scripts/build_batch_point_features.py",
                        "--trace",
                        str(run_out / "raw/query_trace.csv"),
                        "--state",
                        str(run_out / "raw/state_snapshots.csv"),
                        "--out",
                        str(run_out / "batch_features"),
                        "--batch-sizes",
                        ",".join(str(size) for size in batch_sizes),
                    ],
                    repo,
                )
            result, pred, cdf, importance = evaluate_run(
                run_out / "batch_features/samples.csv", dataset, seed
            )
            all_results.extend(result)
            all_predictions.extend(pred)
            all_cdf.extend(cdf)
            all_importance.extend(importance)

    summary, dataset_summary = aggregate_results(all_results)
    importance_summary = aggregate_importance(all_importance)

    write_csv(summary_dir / "batch_point_ablation_all.csv", all_results, list(all_results[0].keys()))
    write_csv(summary_dir / "batch_point_predictions.csv", all_predictions, list(all_predictions[0].keys()))
    write_csv(summary_dir / "batch_point_error_cdf.csv", all_cdf, list(all_cdf[0].keys()))
    write_csv(
        summary_dir / "batch_point_feature_importance_all.csv",
        all_importance,
        list(all_importance[0].keys()),
    )
    write_csv(summary_dir / "batch_point_ablation_summary.csv", summary, list(summary[0].keys()))
    write_csv(
        summary_dir / "batch_point_dataset_summary.csv",
        dataset_summary,
        list(dataset_summary[0].keys()),
    )
    write_csv(
        summary_dir / "batch_point_feature_importance_summary.csv",
        importance_summary,
        list(importance_summary[0].keys()),
    )
    write_json(
        out_dir / "metadata.json",
        {
            "datasets": list(DATASETS),
            "seeds": seeds,
            "runs": len(DATASETS) * len(seeds),
            "batch_sizes": batch_sizes,
            "queries_per_window": args.queries_per_window,
        },
    )
    write_report(out_dir, summary, dataset_summary, batch_sizes, args.queries_per_window, seeds)
    print(f"[OK] batch point data written to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
