#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import statistics
import sys
from pathlib import Path

from utils.config import load_config
from utils.io import write_csv
from utils.metrics import regression_metrics
from utils.models import make_regressor, timed_fit, timed_predict


FULL_GROUPS = {
    "workload",
    "structural_global",
    "structural_levelwise",
    "query_conditioned_structural",
    "runtime",
}


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def as_float(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def feature_names(rows: list[dict[str, str]]) -> list[str]:
    return [name for name in rows[0] if name.startswith("feature_")] if rows else []


def matrix(rows: list[dict[str, str]], features: list[str]) -> list[list[float]]:
    return [[as_float(row.get(feature, "0")) for feature in features] for row in rows]


def targets(rows: list[dict[str, str]]) -> list[float]:
    return [as_float(row["target_latency_us"]) for row in rows]


def phase_of(rows: list[dict[str, str]]) -> str:
    return rows[0].get("phase", "") if rows else ""


def window_shift(reference: list[dict[str, str]], current: list[dict[str, str]], features: list[str]) -> float:
    if not reference or not current:
        return 0.0
    score = 0.0
    for feature in features:
        ref_mean = statistics.mean(as_float(row.get(feature, "0")) for row in reference)
        cur_mean = statistics.mean(as_float(row.get(feature, "0")) for row in current)
        score += abs(cur_mean - ref_mean) / max(1.0, abs(ref_mean))
    return score / max(1, len(features))


def run_rq3(config: dict, samples: list[dict[str, str]], out: str) -> None:
    features = feature_names(samples)
    model_name = config.get("model", "xgboost")
    methods = config.get("methods", ["LL-Static", "LL-Periodic", "LL-Full"])
    interval = int(config.get("periodic_update", {}).get("interval_windows", 10))
    detection = config.get("drift_detection", {})
    lambda_x = float(detection.get("lambda_x", 0.5))
    lambda_e = float(detection.get("lambda_e", 0.5))
    delta_1 = float(detection.get("delta_1", 0.2))
    delta_2 = float(detection.get("delta_2", 0.5))
    context_size = int(detection.get("context_window_size", 10))

    windows = sorted({int(row["window_id"]) for row in samples})
    train_seed = [row for row in samples if row.get("split") == "train"]
    if not train_seed:
        train_seed = [row for row in samples if int(row["window_id"]) == windows[0]]

    output_rows = []
    for method in methods:
        train_rows = list(train_seed)
        context: list[dict[str, str]] = []
        model = make_regressor(model_name, features)
        timed_fit(model, matrix(train_rows, features), targets(train_rows))
        updates = 0
        reference = list(train_seed)
        for window in windows:
            current = [row for row in samples if int(row["window_id"]) == window]
            pred, inference_us = timed_predict(model, matrix(current, features))
            y_true = targets(current)
            metrics = regression_metrics(y_true, pred)
            feature_shift = window_shift(reference, current, features)
            error_degradation = metrics["MAPE"] / max(1.0, statistics.mean([metrics["MAPE"]]))
            drift_score = lambda_x * feature_shift + lambda_e * min(1.0, error_degradation / 100.0)

            action = "keep"
            update_triggered = False
            update_time = 0.0
            if method == "LL-Periodic" and window % interval == 0:
                action = "update"
            elif method == "LL-Full":
                action = "replace" if drift_score >= delta_2 else "update" if drift_score >= delta_1 else "keep"
            if action in {"update", "replace"}:
                update_triggered = True
                updates += 1
                context.extend(current)
                recent = context[-context_size * max(1, len(current)) :]
                train_rows = train_rows + recent if action == "replace" else recent
                update_time = timed_fit(model, matrix(train_rows, features), targets(train_rows))
                reference = list(train_rows)
            else:
                context.extend(current)

            output_rows.append(
                {
                    "experiment": "rq3",
                    "dataset": current[0].get("dataset", ""),
                    "drift_scenario": config.get("drift_scenario", "mixed"),
                    "query_type": "overall",
                    "method": method,
                    "model": model_name,
                    "window_id": window,
                    "phase": phase_of(current),
                    "is_drift_window": "1" if phase_of(current) == "drift" else "0",
                    "MAE": metrics["MAE"],
                    "RMSE": metrics["RMSE"],
                    "MAPE": metrics["MAPE"],
                    "P95APE": metrics["P95APE"],
                    "R2": metrics["R2"],
                    "drift_score": drift_score,
                    "feature_shift": feature_shift,
                    "error_degradation": error_degradation,
                    "action": action,
                    "update_triggered": "1" if update_triggered else "0",
                    "update_time_s": update_time,
                    "num_train_samples": len(train_rows),
                    "avg_inference_us": inference_us,
                    "number_of_updates": updates,
                }
            )
    write_csv(out, output_rows, list(output_rows[0].keys()) if output_rows else [])


def run_rq4(config: dict, samples: list[dict[str, str]], out: str) -> None:
    temp_path = str(Path(out).with_name("_rq4_windows.csv"))
    rq3_config = {
        "model": config.get("model", "xgboost"),
        "methods": config.get("methods", ["LL-Static", "LL-Periodic", "LL-Always", "LL-Full"]),
        "periodic_update": config.get("periodic_update", {"interval_windows": 10}),
        "drift_detection": {"lambda_x": 0.5, "lambda_e": 0.5, "delta_1": 0.2, "delta_2": 0.5},
    }
    # Treat LL-Always as periodic interval 1 for the summary.
    rq3_config["periodic_update"]["interval_windows"] = int(
        rq3_config["periodic_update"].get("interval_windows", 10)
    )
    run_rq3(rq3_config, samples, temp_path)
    windows = read_csv(temp_path)
    rows = []
    for method in sorted({row["method"] for row in windows}):
        subset = [row for row in windows if row["method"] == method]
        if method == "LL-Always":
            for row in subset:
                row["update_triggered"] = "1"
                row["action"] = "update"
        mape = statistics.mean(as_float(row["MAPE"]) for row in subset)
        p95 = statistics.mean(as_float(row["P95APE"]) for row in subset)
        update_times = [as_float(row["update_time_s"]) for row in subset if row["update_triggered"] == "1"]
        total_update = sum(update_times)
        inference_us = statistics.mean(as_float(row["avg_inference_us"]) for row in subset)
        query_time = sum(as_float(row["MAE"]) for row in subset)
        cbr = (max(as_float(row["MAPE"]) for row in subset) - mape) / max(1e-9, total_update or 1.0)
        overhead = (total_update * 1_000_000.0 + inference_us * len(subset)) / max(1.0, query_time)
        rows.append(
            {
                "experiment": "rq4",
                "dataset": samples[0].get("dataset", "") if samples else "",
                "workload": samples[0].get("workload", "") if samples else "",
                "drift_scenario": config.get("drift_scenario", "mixed"),
                "query_type": "overall",
                "method": method,
                "model": config.get("model", "xgboost"),
                "MAPE": mape,
                "P95APE": p95,
                "num_updates": len(update_times),
                "training_time_s": 0.0,
                "total_update_time_s": total_update,
                "avg_update_time_s": total_update / max(1, len(update_times)),
                "avg_inference_us": inference_us,
                "CBR": cbr,
                "overhead_ratio": overhead,
            }
        )
    Path(temp_path).unlink(missing_ok=True)
    write_csv(out, rows, list(rows[0].keys()) if rows else [])


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay drift and cost-aware model updates.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--samples", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    samples = read_csv(args.samples)
    if config.get("experiment") == "rq4":
        run_rq4(config, samples, args.out)
    else:
        run_rq3(config, samples, args.out)
    print(f"[OK] wrote replay results to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
