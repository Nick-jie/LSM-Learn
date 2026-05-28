#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any

from run_batch_point_experiment import (
    FEATURE_SETTINGS,
    as_float,
    feature_importances,
    matrix,
    percentile,
    select_features,
    target,
)
from utils.io import write_csv, write_json
from utils.metrics import regression_metrics
from utils.models import make_regressor, timed_fit, timed_predict


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def load_rows(out_dir: Path) -> tuple[list[dict[str, str]], dict[str, str]]:
    rows: list[dict[str, str]] = []
    manifest: dict[str, str] | None = None
    for samples_path in sorted((out_dir / "per_run").glob("*/batch_features/samples.csv")):
        run_rows = read_csv(samples_path)
        run_name = samples_path.parents[1].name
        for row in run_rows:
            row["source_run"] = run_name
        rows.extend(run_rows)
        current_manifest = json.loads(
            samples_path.with_name("feature_manifest.json").read_text(encoding="utf-8")
        )
        manifest = current_manifest if manifest is None else manifest
    if manifest is None:
        raise FileNotFoundError(f"no batch feature samples found under {out_dir / 'per_run'}")
    return rows, manifest


def split_rows(
    rows: list[dict[str, str]], split_mode: str, random_seed: int
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    if split_mode == "window":
        return (
            [row for row in rows if row.get("split") == "train"],
            [row for row in rows if row.get("split") == "test"],
        )
    shuffled = list(rows)
    random.Random(random_seed).shuffle(shuffled)
    cut = int(0.8 * len(shuffled))
    return shuffled[:cut], shuffled[cut:]


def evaluate_subset(
    rows: list[dict[str, str]],
    manifest: dict[str, str],
    batch_size: str,
    split_mode: str,
    random_seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    train, test = split_rows(rows, split_mode, random_seed)
    result_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    cdf_rows: list[dict[str, Any]] = []
    importance_rows: list[dict[str, Any]] = []

    for setting in FEATURE_SETTINGS:
        features = select_features(manifest, setting)
        model = make_regressor("xgboost", features)
        train_time = timed_fit(model, matrix(train, features), target(train))
        pred, inference_us = timed_predict(model, matrix(test, features))
        y_true = target(test)
        metrics = regression_metrics(y_true, pred)
        result_rows.append(
            {
                "batch_size": batch_size,
                "feature_setting": setting,
                "model": "xgboost",
                "split_mode": split_mode,
                "MAE": metrics["MAE"],
                "RMSE": metrics["RMSE"],
                "MAPE": metrics["MAPE"],
                "P95APE": metrics["P95APE"],
                "R2": metrics["R2"],
                "num_samples": len(rows),
                "num_train_samples": len(train),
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
                        "batch_size": batch_size,
                        "feature_setting": setting,
                        "split_mode": split_mode,
                        "source_run": row.get("source_run", ""),
                        "sample_id": row.get("sample_id", ""),
                        "observed_latency_us": observed,
                        "predicted_latency_us": predicted,
                        "absolute_percentage_error": ape,
                    }
                )
            for pct in range(0, 101):
                cdf_rows.append(
                    {
                        "batch_size": batch_size,
                        "feature_setting": setting,
                        "split_mode": split_mode,
                        "ape_percent": percentile(apes, pct),
                        "cdf": pct / 100.0,
                    }
                )

        if setting == "Full":
            for feature, value in feature_importances(model, features):
                importance_rows.append(
                    {
                        "batch_size": batch_size,
                        "feature": feature,
                        "importance": value,
                    }
                )

    return result_rows, prediction_rows, cdf_rows, importance_rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate pooled batch point samples.")
    parser.add_argument("--out", required=True)
    parser.add_argument("--split-mode", choices=["window", "random"], default="random")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    out_dir = Path(args.out)
    summary_dir = out_dir / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    rows, manifest = load_rows(out_dir)

    all_results: list[dict[str, Any]] = []
    all_predictions: list[dict[str, Any]] = []
    all_cdf: list[dict[str, Any]] = []
    all_importance: list[dict[str, Any]] = []
    batch_sizes = sorted({str(int(as_float(row["batch_size"]))) for row in rows}, key=int)
    for batch_size in batch_sizes + ["mixed"]:
        subset = rows if batch_size == "mixed" else [row for row in rows if row["batch_size"] == batch_size]
        result, pred, cdf, importance = evaluate_subset(
            subset, manifest, batch_size, args.split_mode, args.seed
        )
        all_results.extend(result)
        all_predictions.extend(pred)
        all_cdf.extend(cdf)
        all_importance.extend(importance)

    prefix = f"batch_point_pooled_{args.split_mode}"
    write_csv(summary_dir / f"{prefix}_summary.csv", all_results, list(all_results[0].keys()))
    write_csv(
        summary_dir / f"{prefix}_predictions.csv",
        all_predictions,
        list(all_predictions[0].keys()),
    )
    write_csv(summary_dir / f"{prefix}_error_cdf.csv", all_cdf, list(all_cdf[0].keys()))
    write_csv(
        summary_dir / f"{prefix}_feature_importance.csv",
        all_importance,
        list(all_importance[0].keys()),
    )
    write_json(
        summary_dir / f"{prefix}_metadata.json",
        {
            "split_mode": args.split_mode,
            "seed": args.seed,
            "num_samples": len(rows),
            "batch_sizes": batch_sizes,
        },
    )
    print(f"[OK] pooled {args.split_mode} evaluation written to {summary_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
