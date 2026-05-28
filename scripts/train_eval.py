#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from utils.config import load_config
from utils.io import ensure_dir, write_csv
from utils.metrics import regression_metrics
from utils.models import make_regressor, timed_fit, timed_predict


METHOD_GROUPS = {
    "WO-ML": {"workload"},
    "SA-ML": {"workload", "structural_global"},
    "LL-Static": {"workload", "structural_global", "structural_levelwise", "query_conditioned_structural", "runtime"},
    "LL-Periodic": {"workload", "structural_global", "structural_levelwise", "query_conditioned_structural", "runtime"},
    "LL-Always": {"workload", "structural_global", "structural_levelwise", "query_conditioned_structural", "runtime"},
    "LL-Full": {"workload", "structural_global", "structural_levelwise", "query_conditioned_structural", "runtime"},
}

FEATURE_SETTINGS = {
    "W": {"workload"},
    "W+G": {"workload", "structural_global"},
    "W+L": {"workload", "structural_levelwise"},
    "W+Q": {"workload", "query_conditioned_structural"},
    "W+L+Q+R": {"workload", "structural_global", "structural_levelwise", "query_conditioned_structural", "runtime"},
}


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def as_float(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def select_features(manifest: dict[str, str], groups: set[str]) -> list[str]:
    return [name for name, group in manifest.items() if group in groups]


def matrix(rows: list[dict[str, str]], features: list[str]) -> list[list[float]]:
    return [[as_float(row.get(feature, "0")) for feature in features] for row in rows]


def evaluate(rows: list[dict[str, str]], features: list[str], model_name: str) -> tuple[dict[str, float], float, float]:
    train = [row for row in rows if row.get("split") == "train"]
    test = [row for row in rows if row.get("split") == "test"]
    if not test:
        test = rows
    model = make_regressor(model_name, features)
    train_time = timed_fit(
        model,
        matrix(train, features),
        [as_float(row["target_latency_us"]) for row in train],
    )
    pred, inference_us = timed_predict(model, matrix(test, features))
    metrics = regression_metrics([as_float(row["target_latency_us"]) for row in test], pred)
    return metrics, train_time, inference_us


def run_rq1(config: dict, samples: list[dict[str, str]], manifest: dict[str, str]) -> list[dict[str, object]]:
    methods = config.get("methods", ["TCM", "WO-ML", "SA-ML", "LL-Full"])
    models = config.get("models", ["xgboost"])
    query_types = config.get("query_types", ["point", "range", "overall"])
    rows = []
    for query_type in query_types:
        subset = samples if query_type == "overall" else [r for r in samples if r.get("query_type") == query_type]
        if not subset:
            continue
        for method in methods:
            groups = METHOD_GROUPS.get(method, METHOD_GROUPS["LL-Full"])
            features = select_features(manifest, groups)
            for model_name in (["TCM"] if method == "TCM" else models):
                metrics, train_time, inference_us = evaluate(subset, features, model_name)
                rows.append(
                    {
                        "experiment": "rq1",
                        "dataset": subset[0].get("dataset", ""),
                        "workload": subset[0].get("workload", ""),
                        "query_type": query_type,
                        "method": method,
                        "model": model_name,
                        "MAE": metrics["MAE"],
                        "RMSE": metrics["RMSE"],
                        "MAPE": metrics["MAPE"],
                        "P95APE": metrics["P95APE"],
                        "R2": metrics["R2"],
                        "num_samples": len(subset),
                        "training_time_s": train_time,
                        "avg_inference_us": inference_us,
                    }
                )
    return rows


def run_rq2(config: dict, samples: list[dict[str, str]], manifest: dict[str, str]) -> list[dict[str, object]]:
    model_name = config.get("model", "xgboost")
    settings = config.get("feature_settings", list(FEATURE_SETTINGS))
    query_types = config.get("query_types", ["point", "range"])
    rows = []
    for query_type in query_types:
        subset = [r for r in samples if r.get("query_type") == query_type]
        if not subset:
            continue
        setting_metrics: dict[str, float] = {}
        for setting in settings:
            features = select_features(manifest, FEATURE_SETTINGS[setting])
            metrics, train_time, inference_us = evaluate(subset, features, model_name)
            setting_metrics[setting] = metrics["MAPE"]
            rows.append(
                {
                    "experiment": "rq2",
                    "dataset": subset[0].get("dataset", ""),
                    "workload": subset[0].get("workload", ""),
                    "query_type": query_type,
                    "feature_setting": setting,
                    "model": model_name,
                    "MAE": metrics["MAE"],
                    "RMSE": metrics["RMSE"],
                    "MAPE": metrics["MAPE"],
                    "R2": metrics["R2"],
                    "MAPE_reduction": 0.0,
                    "num_samples": len(subset),
                    "training_time_s": train_time,
                    "avg_inference_us": inference_us,
                }
            )
        full = setting_metrics.get("W+L+Q+R", 0.0)
        for row in rows:
            if row.get("query_type") == query_type:
                baseline = setting_metrics.get(str(row.get("feature_setting")), full)
                row["MAPE_reduction"] = (baseline - full) / baseline if baseline else 0.0
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Train/evaluate LSM-Learn models.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--samples", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    samples = read_csv(args.samples)
    manifest_path = Path(args.samples).with_name("feature_manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    experiment = config.get("experiment", "rq1")
    rows = run_rq2(config, samples, manifest) if experiment == "rq2" else run_rq1(config, samples, manifest)
    columns = list(rows[0].keys()) if rows else []
    write_csv(args.out, rows, columns)
    print(f"[OK] wrote {len(rows)} rows to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
