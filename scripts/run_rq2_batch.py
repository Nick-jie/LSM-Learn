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


def bench_config(dataset: str, seed: int, out_dir: Path) -> dict[str, Any]:
    return {
        "run_id": f"rq2_{dataset}_s{seed}",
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
            "name": "rq2_point_range_complex_layout",
            "num_windows": 20,
            "queries_per_window": 300,
            "read_write_ratio": 1.0,
            "point_ratio": 0.5,
            "range_ratio": 0.5,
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
        "snapshot": {"interval_queries": 300},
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

    for query_type in ["point", "range"]:
        subset = [row for row in rows if row.get("query_type") == query_type]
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
                    "query_type": query_type,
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
                            "query_type": query_type,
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
                            "query_type": query_type,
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
                            "query_type": query_type,
                            "feature": feature,
                            "importance": value,
                        }
                    )

    return result_rows, prediction_rows, cdf_rows, importance_rows


def aggregate_results(all_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    summary_rows: list[dict[str, Any]] = []
    dataset_rows: list[dict[str, Any]] = []
    metrics = ["MAE", "RMSE", "MAPE", "P95APE", "R2"]

    for query_type in ["point", "range"]:
        for setting in FEATURE_SETTINGS:
            subset = [
                row
                for row in all_rows
                if row["query_type"] == query_type and row["feature_setting"] == setting
            ]
            output: dict[str, Any] = {
                "query_type": query_type,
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
        for query_type in ["point", "range"]:
            for setting in ["W", "W+Q", "Full"]:
                subset = [
                    row
                    for row in all_rows
                    if row["dataset"] == dataset
                    and row["query_type"] == query_type
                    and row["feature_setting"] == setting
                ]
                output = {
                    "dataset": dataset,
                    "query_type": query_type,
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
    for query_type in ["point", "range"]:
        features = sorted({row["feature"] for row in rows if row["query_type"] == query_type})
        for feature in features:
            values = [
                float(row["importance"])
                for row in rows
                if row["query_type"] == query_type and row["feature"] == feature
            ]
            mean, std, se = mean_std(values)
            output.append(
                {
                    "query_type": query_type,
                    "feature": feature,
                    "importance_mean": mean,
                    "importance_std": std,
                    "importance_se": se,
                    "num_runs": len(values),
                }
            )
    return output


def write_report(out_dir: Path, summary: list[dict[str, Any]], dataset_summary: list[dict[str, Any]]) -> None:
    def find(query_type: str, setting: str) -> dict[str, Any]:
        for row in summary:
            if row["query_type"] == query_type and row["feature_setting"] == setting:
                return row
        return {}

    range_w = find("range", "W")
    range_full = find("range", "Full")
    point_w = find("point", "W")
    point_full = find("point", "Full")
    range_reduction = 0.0
    point_reduction = 0.0
    if range_w and range_full and float(range_w["MAPE_mean"]):
        range_reduction = (float(range_w["MAPE_mean"]) - float(range_full["MAPE_mean"])) / float(range_w["MAPE_mean"]) * 100.0
    if point_w and point_full and float(point_w["MAPE_mean"]):
        point_reduction = (float(point_w["MAPE_mean"]) - float(point_full["MAPE_mean"])) / float(point_w["MAPE_mean"]) * 100.0

    lines = [
        "# RQ2 Point+Range Feature Ablation Batch Report",
        "",
        "## 实验设置",
        "",
        "- 目标：验证 structure-aware runtime representation 是否优于 workload-only / structure-agnostic 表示。",
        "- 数据集：Syn-U, Syn-P, Syn-G, Syn-H。",
        "- Seeds：0, 1, 2。",
        "- 每个 run：120,000 records, 20 windows, 300 queries/window, point_ratio=0.5。",
        "- 查询量：每 run 6,000 queries；总计 54,000 queries。",
        "- Range buckets：short [10,100], medium [100,1000], long [1000,10000], very_long [10000,25000]。",
        "- Layout drift：windows [7,13] 每 window 追加 1500 writes；post-drift 每 window 追加 300 writes。",
        "- 模型：XGBoost。",
        "- 指标：MAE, RMSE, MAPE, P95APE, R2。",
        "",
        "## 图与原始数据",
        "",
        "- Figure 1 Feature Ablation：`figures/rq2_feature_ablation_point_range.pdf`，数据 `summary/rq2_ablation_summary.csv`。",
        "- Figure 2 Dataset-wise Ablation：`figures/rq2_dataset_ablation.pdf`，数据 `summary/rq2_dataset_summary.csv`。",
        "- Figure 3 Feature Importance：`figures/rq2_feature_importance.pdf`，数据 `summary/rq2_feature_importance_summary.csv`。",
        "- Figure 4 Error CDF：`figures/rq2_error_cdf.pdf`，数据 `summary/rq2_error_cdf.csv`。",
        "- 每个 run 的完整指标：`summary/rq2_ablation_all.csv`。",
        "- 预测明细样本：`summary/rq2_predictions.csv`。",
        "",
        "## 简要结果分析",
        "",
        f"- Range query 从 W 到 Full 的平均 MAPE 降幅约为 {range_reduction:.2f}%。",
        f"- Point query 从 W 到 Full 的平均 MAPE 降幅约为 {point_reduction:.2f}%。",
        "- 预期上，range query 的改善应更明显，因为其开销直接受 SSTable overlap、iterator fan-in 和 candidate bytes 影响。",
        "- Dataset-wise 图用于检查该趋势是否跨 Syn-U/Syn-P/Syn-G/Syn-H 稳定存在。",
        "- Feature importance 图用于验证模型是否确实使用 iterator/overlap/level-wise 特征。",
        "- Error CDF 图用于说明 Full representation 不仅平均误差更低，也能改善 tail error。",
        "",
        "## Summary 表",
        "",
        "| Query | Setting | MAPE mean | MAPE std | R2 mean |",
        "|---|---|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            f"| {row['query_type']} | {row['feature_setting']} | "
            f"{float(row['MAPE_mean']):.4f} | {float(row['MAPE_std']):.4f} | "
            f"{float(row['R2_mean']):.4f} |"
        )
    (out_dir / "RQ2实验设置与结果分析.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run RQ2 batch experiments and export source data.")
    parser.add_argument("--out", default="outputs/rq2_point_range_batch_001")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--skip-runs", action="store_true")
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[1]
    out_dir = ensure_dir(args.out)
    configs_dir = ensure_dir(out_dir / "configs")
    per_run_dir = ensure_dir(out_dir / "per_run")
    summary_dir = ensure_dir(out_dir / "summary")
    seeds = [int(item.strip()) for item in args.seeds.split(",") if item.strip()]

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
            write_yaml(bench_cfg, bench_config(dataset, seed, run_out))
            if not args.skip_runs:
                run_cmd([sys.executable, "scripts/gen_datasets.py", "--config", str(dataset_cfg), "--out", "data"], repo)
                run_cmd(["build/lsm_bench", "--config", str(bench_cfg), "--out", str(run_out)], repo)
                run_cmd(
                    [
                        sys.executable,
                        "scripts/build_features.py",
                        "--trace",
                        str(run_out / "raw/query_trace.csv"),
                        "--state",
                        str(run_out / "raw/state_snapshots.csv"),
                        "--out",
                        str(run_out / "features"),
                        "--split-mode",
                        "time",
                        "--seed",
                        str(seed),
                    ],
                    repo,
                )
            result, pred, cdf, importance = evaluate_run(run_out / "features/samples.csv", dataset, seed)
            all_results.extend(result)
            all_predictions.extend(pred)
            all_cdf.extend(cdf)
            all_importance.extend(importance)

    summary, dataset_summary = aggregate_results(all_results)
    importance_summary = aggregate_importance(all_importance)

    write_csv(summary_dir / "rq2_ablation_all.csv", all_results, list(all_results[0].keys()))
    write_csv(summary_dir / "rq2_predictions.csv", all_predictions, list(all_predictions[0].keys()))
    write_csv(summary_dir / "rq2_error_cdf.csv", all_cdf, list(all_cdf[0].keys()))
    write_csv(summary_dir / "rq2_feature_importance_all.csv", all_importance, list(all_importance[0].keys()))
    write_csv(summary_dir / "rq2_ablation_summary.csv", summary, list(summary[0].keys()))
    write_csv(summary_dir / "rq2_dataset_summary.csv", dataset_summary, list(dataset_summary[0].keys()))
    write_csv(summary_dir / "rq2_feature_importance_summary.csv", importance_summary, list(importance_summary[0].keys()))
    write_json(out_dir / "metadata.json", {"datasets": list(DATASETS), "seeds": seeds, "runs": len(DATASETS) * len(seeds)})
    write_report(out_dir, summary, dataset_summary)
    print(f"[OK] RQ2 batch data written to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
