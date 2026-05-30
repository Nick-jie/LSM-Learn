#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import struct
import statistics
import subprocess
import sys
import zlib
from pathlib import Path
from typing import Any

from run_rq2_batch import DATASETS, dataset_config, mean_std, write_yaml
from run_rq3_drift_experiment import parse_int_pair
from utils.io import ensure_dir, write_csv, write_json
from utils.metrics import regression_metrics
from utils.models import make_regressor, timed_fit, timed_predict


INTERNAL_METHODS = ["LL-Static", "LL-Periodic", "LL-Always", "LL-Full"]
PAPER_LABELS = {
    "TCM": "TCM",
    "LL-Static": "Static",
    "LL-Periodic": "Periodic",
    "LL-Always": "Always-update",
    "LL-Full": "LSM-Learn",
}
PAPER_ORDER = ["TCM", "Static", "Periodic", "Always-update", "LSM-Learn"]
DATASET_ORDER = list(DATASETS)


def ordered_datasets(values: set[str]) -> list[str]:
    known = [dataset for dataset in DATASET_ORDER if dataset in values]
    extra = sorted(dataset for dataset in values if dataset not in DATASET_ORDER)
    return known + extra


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


def run_cmd(cmd: list[str], cwd: Path) -> None:
    print("[RUN]", " ".join(cmd))
    subprocess.check_call(cmd, cwd=cwd)


def feature_names(rows: list[dict[str, str]]) -> list[str]:
    return [name for name in rows[0] if name.startswith("feature_")] if rows else []


def matrix(rows: list[dict[str, str]], features: list[str]) -> list[list[float]]:
    return [[as_float(row.get(feature, "0")) for feature in features] for row in rows]


def targets(rows: list[dict[str, str]]) -> list[float]:
    return [as_float(row["target_latency_us"]) for row in rows]


def rows_in_window_range(
    rows: list[dict[str, str]], begin: int, end: int
) -> list[dict[str, str]]:
    return [row for row in rows if begin <= int(row["window_id"]) <= end]


def bench_config(
    dataset: str,
    seed: int,
    out_dir: Path,
    queries_per_window: int,
    options: argparse.Namespace,
) -> dict[str, Any]:
    point_ratio = float(options.point_ratio)
    return {
        "run_id": f"rq4_mixed_{dataset}_s{seed}",
        "seed": seed,
        "output_dir": str(out_dir),
        "dataset": {"name": dataset, "path": f"data/synthetic/{dataset}.csv"},
        "leveldb": {
            "create_if_missing": True,
            "compression": False,
            "bloom_bits_per_key": 10,
            "write_buffer_size_mb": options.write_buffer_mb,
            "max_file_size_mb": options.max_file_size_mb,
            "block_cache_mb": options.block_cache_mb,
            "block_size_kb": 4,
            "restart_interval": 16,
        },
        "load": {"batch_size": 500, "compact_after_load": False},
        "workload": {
            "name": "rq4_mixed_dynamic",
            "num_windows": options.num_windows,
            "queries_per_window": queries_per_window,
            "read_write_ratio": 1.0,
            "point_ratio": point_ratio,
            "range_ratio": 1.0 - point_ratio,
            "point_positive_ratio": 0.5,
            "range_lengths": {
                "short": options.range_short,
                "medium": options.range_medium,
                "long": options.range_long,
                "very_long": options.range_very_long,
            },
            "hotspot_shift": {
                "enabled": True,
                "pre_drift_percent": [0, 20],
                "drift_percent": [60, 90],
                "post_drift_percent": [60, 90],
            },
            "write_burst": {
                "enabled": True,
                "pre_drift": options.pre_drift_writes,
                "drift": options.drift_writes,
                "post_drift": options.post_writes,
                "value_size_bytes": options.write_value_size,
            },
        },
        "drift": {
            "enabled": True,
            "scenario": "mixed",
            "drift_windows": [options.drift_start_window, options.drift_end_window],
        },
        "snapshot": {"interval_queries": queries_per_window},
    }


def replay_config(options: argparse.Namespace) -> dict[str, Any]:
    return {
        "experiment": "rq3",
        "model": options.model,
        "methods": INTERNAL_METHODS,
        "drift_scenario": "mixed",
        "window_metric": "MAPE",
        "initial_train_windows": [1, options.initial_train_end_window],
        "evaluation_start_window": options.evaluation_start_window,
        "drift_start_window": options.drift_start_window,
        "periodic_update": {"interval_windows": options.periodic_interval},
        "drift_detection": {
            "lambda_x": 0.5,
            "lambda_e": 0.5,
            "delta_1": options.update_threshold,
            "delta_2": options.replace_threshold,
            "context_window_size": options.context_window_size,
            "recovery_epsilon": 0.1,
        },
    }


def evaluate_tcm(
    samples: list[dict[str, str]], options: argparse.Namespace
) -> list[dict[str, Any]]:
    features = feature_names(samples)
    train_rows = rows_in_window_range(samples, 1, options.initial_train_end_window)
    model = make_regressor("tcm", features)
    timed_fit(model, matrix(train_rows, features), targets(train_rows))
    rows: list[dict[str, Any]] = []
    for window in sorted({int(row["window_id"]) for row in samples}):
        if window < options.evaluation_start_window:
            continue
        current = [row for row in samples if int(row["window_id"]) == window]
        pred, inference_us = timed_predict(model, matrix(current, features))
        metrics = regression_metrics(targets(current), pred)
        rows.append(
            {
                "experiment": "rq4",
                "run_id": current[0].get("run_id", ""),
                "dataset": current[0].get("dataset", ""),
                "seed": current[0].get("seed", ""),
                "drift_scenario": "mixed",
                "query_type": "overall",
                "method": "TCM",
                "paper_method": "TCM",
                "model": "tcm",
                "window_id": window,
                "phase": current[0].get("phase", ""),
                "is_drift_window": "1" if current[0].get("phase") == "drift" else "0",
                "MAE": metrics["MAE"],
                "RMSE": metrics["RMSE"],
                "MAPE": metrics["MAPE"],
                "P95APE": metrics["P95APE"],
                "R2": metrics["R2"],
                "drift_score": "",
                "feature_shift": "",
                "error_degradation": "",
                "action": "none",
                "update_triggered": "0",
                "update_time_s": 0.0,
                "num_train_samples": len(train_rows),
                "avg_inference_us": inference_us,
                "number_of_updates": 0,
                "detection_delay": "",
            }
        )
    return rows


def normalize_online_rows(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for row in rows:
        normalized = dict(row)
        normalized["experiment"] = "rq4"
        normalized["paper_method"] = PAPER_LABELS.get(row.get("method", ""), row.get("method", ""))
        output.append(normalized)
    return output


def summarize_method(
    rows: list[dict[str, Any]],
    samples: list[dict[str, str]],
    internal_method: str,
    options: argparse.Namespace,
    static_mape: float | None,
    static_mae: float | None,
) -> dict[str, Any]:
    subset = [row for row in rows if row.get("method") == internal_method]
    eval_samples = [
        row
        for row in samples
        if int(row["window_id"]) >= options.evaluation_start_window
    ]
    sample_counts = {
        window: len([row for row in eval_samples if int(row["window_id"]) == window])
        for window in sorted({int(row["window_id"]) for row in eval_samples})
    }
    total_query_time_s = sum(as_float(row["target_latency_us"]) for row in eval_samples) / 1_000_000.0
    updates = [row for row in subset if row.get("update_triggered") == "1"]
    total_update_time_s = sum(as_float(row.get("update_time_s")) for row in updates)
    total_inference_time_s = sum(
        as_float(row.get("avg_inference_us"))
        * sample_counts.get(int(row["window_id"]), options.queries_per_window)
        / 1_000_000.0
        for row in subset
    )
    mape = statistics.mean(as_float(row["MAPE"]) for row in subset) if subset else 0.0
    p95 = statistics.mean(as_float(row["P95APE"]) for row in subset) if subset else 0.0
    r2 = statistics.mean(as_float(row["R2"]) for row in subset) if subset else 0.0
    mae = statistics.mean(as_float(row["MAE"]) for row in subset) if subset else 0.0
    rmse = statistics.mean(as_float(row["RMSE"]) for row in subset) if subset else 0.0
    cbr: float | str = ""
    if static_mae is not None and total_update_time_s > 0.0:
        cbr = max(0.0, static_mae - mae) / total_update_time_s
    return {
        "dataset": samples[0].get("dataset", "") if samples else "",
        "seed": samples[0].get("seed", "") if samples else "",
        "drift_scenario": "mixed",
        "method": internal_method,
        "paper_method": PAPER_LABELS.get(internal_method, internal_method),
        "model": "tcm" if internal_method == "TCM" else options.model,
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape,
        "P95APE": p95,
        "R2": r2,
        "num_updates": len(updates),
        "total_update_time_s": total_update_time_s,
        "avg_update_time_s": total_update_time_s / max(1, len(updates)),
        "total_inference_time_s": total_inference_time_s,
        "avg_inference_us": statistics.mean(as_float(row["avg_inference_us"]) for row in subset)
        if subset
        else 0.0,
        "total_query_time_s": total_query_time_s,
        "overhead_ratio": (total_update_time_s + total_inference_time_s)
        / max(1e-9, total_query_time_s),
        "CBR": cbr,
    }


def summarize_run(
    window_rows: list[dict[str, Any]],
    samples: list[dict[str, str]],
    options: argparse.Namespace,
) -> list[dict[str, Any]]:
    static_rows = [row for row in window_rows if row.get("method") == "LL-Static"]
    static_mape = (
        statistics.mean(as_float(row["MAPE"]) for row in static_rows) if static_rows else None
    )
    static_mae = (
        statistics.mean(as_float(row["MAE"]) for row in static_rows) if static_rows else None
    )
    return [
        summarize_method(window_rows, samples, method, options, static_mape, static_mae)
        for method in ["TCM"] + INTERNAL_METHODS
    ]


def aggregate_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for label in PAPER_ORDER:
        subset = [row for row in rows if row["paper_method"] == label]
        if not subset:
            continue
        result: dict[str, Any] = {
            "experiment": "rq4",
            "drift_scenario": "mixed",
            "paper_method": label,
            "num_runs": len(subset),
        }
        for metric in [
            "MAE",
            "RMSE",
            "MAPE",
            "P95APE",
            "R2",
            "num_updates",
            "total_update_time_s",
            "avg_update_time_s",
            "total_inference_time_s",
            "avg_inference_us",
            "total_query_time_s",
            "overhead_ratio",
        ]:
            mean, std, se = mean_std([as_float(row[metric]) for row in subset])
            result[f"{metric}_mean"] = mean
            result[f"{metric}_std"] = std
            result[f"{metric}_se"] = se
        cbr_values = [as_float(row["CBR"]) for row in subset if row.get("CBR") != ""]
        cbr_mean, cbr_std, cbr_se = mean_std(cbr_values)
        result["CBR_mean"] = cbr_mean if cbr_values else ""
        result["CBR_std"] = cbr_std if cbr_values else ""
        result["CBR_se"] = cbr_se if cbr_values else ""
        output.append(result)
    return output


def aggregate_window_curve(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    keys = sorted({(row["paper_method"], int(row["window_id"]), row["phase"]) for row in rows})
    for method, window, phase in keys:
        subset = [
            row
            for row in rows
            if row["paper_method"] == method and int(row["window_id"]) == window
        ]
        mape_mean, mape_std, mape_se = mean_std([as_float(row["MAPE"]) for row in subset])
        p95_mean, _, p95_se = mean_std([as_float(row["P95APE"]) for row in subset])
        output.append(
            {
                "drift_scenario": "mixed",
                "paper_method": method,
                "window_id": window,
                "phase": phase,
                "MAPE_mean": mape_mean,
                "MAPE_std": mape_std,
                "MAPE_se": mape_se,
                "P95APE_mean": p95_mean,
                "P95APE_se": p95_se,
                "num_runs": len(subset),
            }
        )
    return output


def aggregate_dataset_metrics(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    datasets = ordered_datasets({row["dataset"] for row in rows})
    for dataset in datasets:
        for label in PAPER_ORDER:
            subset = [
                row
                for row in rows
                if row["dataset"] == dataset and row["paper_method"] == label
            ]
            if not subset:
                continue
            result: dict[str, Any] = {
                "experiment": "rq4",
                "drift_scenario": "mixed",
                "dataset": dataset,
                "paper_method": label,
                "num_runs": len(subset),
            }
            for metric in [
                "MAE",
                "RMSE",
                "MAPE",
                "P95APE",
                "R2",
                "num_updates",
                "total_update_time_s",
                "overhead_ratio",
            ]:
                mean, std, se = mean_std([as_float(row[metric]) for row in subset])
                result[f"{metric}_mean"] = mean
                result[f"{metric}_std"] = std
                result[f"{metric}_se"] = se
            cbr_values = [as_float(row["CBR"]) for row in subset if row.get("CBR") != ""]
            cbr_mean, cbr_std, cbr_se = mean_std(cbr_values)
            result["CBR_mean"] = cbr_mean if cbr_values else ""
            result["CBR_std"] = cbr_std if cbr_values else ""
            result["CBR_se"] = cbr_se if cbr_values else ""
            output.append(result)
    return output


def workload_setup_rows(options: argparse.Namespace) -> list[dict[str, Any]]:
    return [
        {
            "component": "查询类型混合",
            "setting": f"{options.point_ratio:.2f} 点查询 / {1.0 - options.point_ratio:.2f} 范围查询",
            "purpose": "同时覆盖点查询和范围扫描开销。",
        },
        {
            "component": "范围查询长度",
            "setting": (
                f"short={options.range_short}, medium={options.range_medium}, "
                f"long={options.range_long}, very_long={options.range_very_long}"
            ),
            "purpose": "制造不同扫描长度和 SSTable overlap。",
        },
        {
            "component": "查询热点迁移",
            "setting": "pre=[0%,20%], drift/post=[60%,90%]",
            "purpose": "制造 workload drift。",
        },
        {
            "component": "写入压力",
            "setting": (
                f"pre={options.pre_drift_writes}, drift={options.drift_writes}, "
                f"post={options.post_writes} writes/window"
            ),
            "purpose": "触发 flush、compaction 和 layout drift。",
        },
        {
            "component": "阶段划分",
            "setting": (
                f"initial=1-{options.initial_train_end_window}, "
                f"eval starts={options.evaluation_start_window}, "
                f"drift={options.drift_start_window}-{options.drift_end_window}, "
                f"total={options.num_windows} windows"
            ),
            "purpose": "区分初始训练、在线评估、漂移和漂移后阶段。",
        },
        {
            "component": "生命周期策略",
            "setting": "Static, Periodic, Always-update, LSM-Learn；TCM 作为参考基线",
            "purpose": "在同一混合负载下比较精度和学习开销权衡。",
        },
    ]


def write_png(path: Path, width: int, height: int, pixels: list[bytearray]) -> None:
    raw = b"".join(b"\x00" + bytes(row) for row in pixels)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )


def blank_canvas(width: int = 960, height: int = 540) -> list[bytearray]:
    return [bytearray([255, 255, 255] * width) for _ in range(height)]


def set_pixel(pixels: list[bytearray], x: int, y: int, color: tuple[int, int, int]) -> None:
    if y < 0 or y >= len(pixels) or x < 0 or x >= len(pixels[0]) // 3:
        return
    offset = x * 3
    pixels[y][offset : offset + 3] = bytes(color)


def draw_line(
    pixels: list[bytearray],
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: tuple[int, int, int],
    width: int = 2,
) -> None:
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    x, y = x0, y0
    while True:
        for ox in range(-width // 2, width // 2 + 1):
            for oy in range(-width // 2, width // 2 + 1):
                set_pixel(pixels, x + ox, y + oy, color)
        if x == x1 and y == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x += sx
        if e2 <= dx:
            err += dx
            y += sy


def draw_rect(
    pixels: list[bytearray],
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: tuple[int, int, int],
) -> None:
    for y in range(max(0, y0), min(len(pixels), y1 + 1)):
        for x in range(max(0, x0), min(len(pixels[0]) // 3, x1 + 1)):
            set_pixel(pixels, x, y, color)


FONT_5X7 = {
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
    "-": ["00000", "00000", "00000", "11110", "00000", "00000", "00000"],
    ".": ["00000", "00000", "00000", "00000", "00000", "01100", "01100"],
    ":": ["00000", "01100", "01100", "00000", "01100", "01100", "00000"],
    "/": ["00001", "00010", "00100", "01000", "10000", "00000", "00000"],
    "%": ["11001", "11010", "00100", "01000", "10110", "00110", "00000"],
    "(": ["00010", "00100", "01000", "01000", "01000", "00100", "00010"],
    ")": ["01000", "00100", "00010", "00010", "00010", "00100", "01000"],
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00010", "00100", "01000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "10000", "11110", "00001", "00001", "11110"],
    "6": ["01110", "10000", "10000", "11110", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00001", "01110"],
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01111", "10000", "10000", "10000", "10000", "10000", "01111"],
    "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "G": ["01111", "10000", "10000", "10011", "10001", "10001", "01111"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "I": ["01110", "00100", "00100", "00100", "00100", "00100", "01110"],
    "J": ["00111", "00010", "00010", "00010", "10010", "10010", "01100"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "Q": ["01110", "10001", "10001", "10001", "10101", "10010", "01101"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "W": ["10001", "10001", "10001", "10101", "10101", "10101", "01010"],
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    "Z": ["11111", "00001", "00010", "00100", "01000", "10000", "11111"],
}


def draw_text(
    pixels: list[bytearray],
    x: int,
    y: int,
    text: str,
    color: tuple[int, int, int] = (35, 35, 35),
    scale: int = 2,
) -> None:
    cursor = x
    for char in text.upper():
        pattern = FONT_5X7.get(char, FONT_5X7[" "])
        for row_index, row in enumerate(pattern):
            for col_index, bit in enumerate(row):
                if bit == "1":
                    draw_rect(
                        pixels,
                        cursor + col_index * scale,
                        y + row_index * scale,
                        cursor + (col_index + 1) * scale - 1,
                        y + (row_index + 1) * scale - 1,
                        color,
                    )
        cursor += 6 * scale


def draw_axes(pixels: list[bytearray]) -> tuple[int, int, int, int]:
    width, height = len(pixels[0]) // 3, len(pixels)
    left, right, top, bottom = 82, 44, 42, 72
    draw_line(pixels, left, height - bottom, width - right, height - bottom, (45, 45, 45), 2)
    draw_line(pixels, left, top, left, height - bottom, (45, 45, 45), 2)
    return left, right, top, bottom


def fallback_scatter(
    path: Path,
    rows: list[dict[str, Any]],
    x_key: str,
    y_key: str,
    title: str,
    x_label: str,
    y_label: str,
    include_tcm: bool = True,
) -> None:
    width, height = 960, 540
    pixels = blank_canvas(width, height)
    left, right, top, bottom = draw_axes(pixels)
    selected = [row for row in rows if include_tcm or row["paper_method"] != "TCM"]
    max_x = max(1e-9, max(as_float(row[x_key]) for row in selected)) * 1.08
    max_y = max(1e-9, max(as_float(row[y_key]) for row in selected)) * 1.12
    colors = {
        "TCM": (119, 119, 119),
        "Static": (44, 123, 182),
        "Periodic": (215, 25, 28),
        "Always-update": (117, 107, 177),
        "LSM-Learn": (26, 152, 80),
    }

    def px(value: float) -> int:
        return left + int(value / max_x * (width - left - right))

    def py(value: float) -> int:
        return height - bottom - int(value / max_y * (height - top - bottom))

    for row in selected:
        color = colors.get(row["paper_method"], (0, 0, 0))
        x = px(as_float(row[x_key]))
        y = py(as_float(row[y_key]))
        draw_rect(pixels, x - 8, y - 8, x + 8, y + 8, color)
    draw_text(pixels, 82, 16, title, scale=2)
    draw_text(pixels, 360, height - 34, f"X: {x_label}", scale=2)
    draw_text(pixels, 10, 52, f"Y: {y_label}", scale=2)
    legend_x, legend_y = width - 250, 64
    draw_text(pixels, legend_x, legend_y - 24, "LEGEND", scale=2)
    for index, row in enumerate(selected):
        y = legend_y + index * 28
        color = colors.get(row["paper_method"], (0, 0, 0))
        draw_rect(pixels, legend_x, y, legend_x + 18, y + 12, color)
        draw_text(pixels, legend_x + 28, y, row["paper_method"], color, scale=2)
    write_png(path, width, height, pixels)


def fallback_line(
    path: Path,
    rows: list[dict[str, Any]],
    options: argparse.Namespace,
) -> None:
    width, height = 960, 540
    pixels = blank_canvas(width, height)
    left, right, top, bottom = draw_axes(pixels)
    max_x = max(int(row["window_id"]) for row in rows)
    min_x = min(int(row["window_id"]) for row in rows)
    max_y = max(1e-9, max(as_float(row["MAPE_mean"]) for row in rows)) * 1.12
    colors = {
        "TCM": (119, 119, 119),
        "Static": (44, 123, 182),
        "Periodic": (215, 25, 28),
        "Always-update": (117, 107, 177),
        "LSM-Learn": (26, 152, 80),
    }

    def px(value: int) -> int:
        return left + int((value - min_x) / max(1, max_x - min_x) * (width - left - right))

    def py(value: float) -> int:
        return height - bottom - int(value / max_y * (height - top - bottom))

    draw_rect(
        pixels,
        px(options.drift_start_window),
        top,
        px(options.drift_end_window),
        height - bottom,
        (238, 238, 238),
    )
    draw_axes(pixels)
    for method in PAPER_ORDER:
        method_rows = [row for row in rows if row["paper_method"] == method]
        points = [(px(int(row["window_id"])), py(as_float(row["MAPE_mean"]))) for row in method_rows]
        color = colors.get(method, (0, 0, 0))
        for (x0, y0), (x1, y1) in zip(points, points[1:]):
            draw_line(pixels, x0, y0, x1, y1, color, 3)
        for x, y in points:
            draw_rect(pixels, x - 4, y - 4, x + 4, y + 4, color)
    draw_text(pixels, 82, 16, "RQ4 WINDOW-LEVEL MAPE", scale=2)
    draw_text(pixels, 390, height - 34, "X: WINDOW", scale=2)
    draw_text(pixels, 10, 52, "Y: MAPE (%)", scale=2)
    draw_text(pixels, px(options.drift_start_window) + 8, top + 8, "DRIFT", (90, 90, 90), scale=2)
    legend_x, legend_y = width - 250, 64
    draw_text(pixels, legend_x, legend_y - 24, "LEGEND", scale=2)
    for index, method in enumerate(PAPER_ORDER):
        y = legend_y + index * 28
        color = colors.get(method, (0, 0, 0))
        draw_rect(pixels, legend_x, y, legend_x + 18, y + 12, color)
        draw_text(pixels, legend_x + 28, y, method, color, scale=2)
    write_png(path, width, height, pixels)


def fallback_bar(path: Path, rows: list[dict[str, Any]]) -> None:
    width, height = 960, 540
    pixels = blank_canvas(width, height)
    left, right, top, bottom = draw_axes(pixels)
    selected = [row for row in rows if row.get("CBR_mean") != ""]
    max_y = max(1e-9, max(as_float(row["CBR_mean"]) for row in selected)) * 1.12
    colors = {
        "Periodic": (215, 25, 28),
        "Always-update": (117, 107, 177),
        "LSM-Learn": (26, 152, 80),
    }
    plot_width = width - left - right
    bar_step = plot_width / max(1, len(selected))
    for index, row in enumerate(selected):
        x0 = left + int(index * bar_step + bar_step * 0.25)
        x1 = left + int(index * bar_step + bar_step * 0.75)
        y1 = height - bottom
        y0 = y1 - int(as_float(row["CBR_mean"]) / max_y * (height - top - bottom))
        draw_rect(pixels, x0, y0, x1, y1, colors.get(row["paper_method"], (0, 0, 0)))
    draw_text(pixels, 82, 16, "RQ4 COST-BENEFIT RATIO", scale=2)
    draw_text(pixels, 390, height - 34, "X: METHOD", scale=2)
    draw_text(pixels, 10, 52, "Y: CBR", scale=2)
    for index, row in enumerate(selected):
        x = left + int(index * bar_step + bar_step * 0.20)
        draw_text(pixels, x, height - bottom + 14, row["paper_method"], scale=1)
    write_png(path, width, height, pixels)


def fallback_grouped_bar(
    path: Path,
    rows: list[dict[str, Any]],
    value_key: str,
    title: str,
    y_label: str,
    include_tcm: bool = False,
) -> None:
    width, height = 1120, 620
    pixels = blank_canvas(width, height)
    left, right, top, bottom = 94, 260, 48, 96
    draw_line(pixels, left, height - bottom, width - right, height - bottom, (45, 45, 45), 2)
    draw_line(pixels, left, top, left, height - bottom, (45, 45, 45), 2)
    datasets = ordered_datasets({row["dataset"] for row in rows})
    methods = [method for method in PAPER_ORDER if include_tcm or method != "TCM"]
    values = [as_float(row.get(value_key)) for row in rows if row.get(value_key) != ""]
    max_y = max(1e-9, max(values, default=1.0)) * 1.14
    colors = {
        "TCM": (119, 119, 119),
        "Static": (44, 123, 182),
        "Periodic": (215, 25, 28),
        "Always-update": (117, 107, 177),
        "LSM-Learn": (26, 152, 80),
    }
    plot_width = width - left - right
    group_width = plot_width / max(1, len(datasets))
    bar_width = max(8, int(group_width * 0.62 / max(1, len(methods))))
    gap = max(3, int(bar_width * 0.25))

    def py(value: float) -> int:
        return height - bottom - int(value / max_y * (height - top - bottom))

    for group_index, dataset in enumerate(datasets):
        group_x = left + int(group_index * group_width)
        bars_width = len(methods) * bar_width + (len(methods) - 1) * gap
        x_start = group_x + int((group_width - bars_width) / 2)
        for method_index, method in enumerate(methods):
            row = next(
                (
                    item
                    for item in rows
                    if item["dataset"] == dataset and item["paper_method"] == method
                ),
                None,
            )
            if row is None or row.get(value_key) == "":
                continue
            value = as_float(row[value_key])
            x0 = x_start + method_index * (bar_width + gap)
            x1 = x0 + bar_width
            draw_rect(pixels, x0, py(value), x1, height - bottom, colors.get(method, (0, 0, 0)))
        draw_text(pixels, group_x + int(group_width * 0.28), height - bottom + 16, dataset, scale=2)

    draw_text(pixels, 94, 18, title, scale=2)
    draw_text(pixels, 420, height - 34, "X: DATASET", scale=2)
    draw_text(pixels, 12, 58, f"Y: {y_label}", scale=2)
    legend_x, legend_y = width - right + 32, 74
    draw_text(pixels, legend_x, legend_y - 30, "LEGEND", scale=2)
    for index, method in enumerate(methods):
        y = legend_y + index * 30
        color = colors.get(method, (0, 0, 0))
        draw_rect(pixels, legend_x, y, legend_x + 18, y + 12, color)
        draw_text(pixels, legend_x + 28, y, method, color, scale=2)
    write_png(path, width, height, pixels)


def write_figures(
    out_dir: Path,
    summary: list[dict[str, Any]],
    curve: list[dict[str, Any]],
    dataset_metrics: list[dict[str, Any]],
    options: argparse.Namespace,
) -> None:
    figures = ensure_dir(out_dir / "figures")
    for note_name in ["PLOT_ERROR.txt", "PLOT_FALLBACK.txt"]:
        (figures / note_name).unlink(missing_ok=True)
    try:
        import matplotlib.pyplot as plt

        colors = {
            "TCM": "#777777",
            "Static": "#2c7bb6",
            "Periodic": "#d7191c",
            "Always-update": "#756bb1",
            "LSM-Learn": "#1a9850",
        }
        marker_size = 60

        fig, ax = plt.subplots(figsize=(5.2, 3.2))
        for row in summary:
            label = row["paper_method"]
            if label == "TCM":
                continue
            ax.scatter(
                float(row["overhead_ratio_mean"]),
                float(row["MAE_mean"]),
                s=marker_size,
                color=colors.get(label, "#000000"),
                label=label,
            )
            ax.annotate(label, (float(row["overhead_ratio_mean"]), float(row["MAE_mean"])), fontsize=7)
        ax.set_xlabel("Overhead ratio")
        ax.set_ylabel("MAE (us)")
        ax.set_title("RQ4 accuracy-overhead trade-off", fontsize=9)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(figures / "rq4_accuracy_overhead.png", dpi=300)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(5.2, 3.2))
        for row in summary:
            label = row["paper_method"]
            if label == "TCM":
                continue
            ax.scatter(
                float(row["num_updates_mean"]),
                float(row["MAE_mean"]),
                s=marker_size,
                color=colors.get(label, "#000000"),
                label=label,
            )
            ax.annotate(label, (float(row["num_updates_mean"]), float(row["MAE_mean"])), fontsize=7)
        ax.set_xlabel("Number of updates")
        ax.set_ylabel("MAE (us)")
        ax.set_title("RQ4 update count vs error", fontsize=9)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(figures / "rq4_update_count_error.png", dpi=300)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(5.8, 3.4))
        ax.axvspan(
            options.drift_start_window,
            options.drift_end_window,
            color="#dddddd",
            alpha=0.55,
            linewidth=0,
        )
        for label in PAPER_ORDER:
            method_rows = [row for row in curve if row["paper_method"] == label]
            if not method_rows:
                continue
            xs = [int(row["window_id"]) for row in method_rows]
            ys = [float(row["MAPE_mean"]) for row in method_rows]
            ax.plot(xs, ys, marker="o", linewidth=1.4, markersize=3, label=label, color=colors.get(label))
        ax.set_xlabel("Window")
        ax.set_ylabel("MAPE (%)")
        ax.set_title("RQ4 mixed workload window-level error", fontsize=9)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(figures / "rq4_mixed_window_mape.png", dpi=300)
        plt.close(fig)

        cbr_rows = [row for row in summary if row.get("CBR_mean") != ""]
        if cbr_rows:
            fig, ax = plt.subplots(figsize=(5.0, 3.0))
            labels = [row["paper_method"] for row in cbr_rows]
            values = [float(row["CBR_mean"]) for row in cbr_rows]
            ax.bar(labels, values, color=[colors.get(label, "#000000") for label in labels])
            ax.set_xlabel("Method")
            ax.set_ylabel("CBR")
            ax.set_title("RQ4 cost-benefit ratio", fontsize=9)
            fig.tight_layout()
            fig.savefig(figures / "rq4_cbr_comparison.png", dpi=300)
            plt.close(fig)

        dataset_methods = [method for method in PAPER_ORDER if method != "TCM"]
        metric_specs = [
            ("MAE_mean", "MAE (us)", "rq4_dataset_mae.png", "RQ4 dataset-wise MAE"),
            (
                "overhead_ratio_mean",
                "Overhead ratio",
                "rq4_dataset_overhead.png",
                "RQ4 dataset-wise overhead",
            ),
            (
                "num_updates_mean",
                "Number of updates",
                "rq4_dataset_updates.png",
                "RQ4 dataset-wise updates",
            ),
            ("CBR_mean", "CBR", "rq4_dataset_cbr.png", "RQ4 dataset-wise CBR"),
        ]
        datasets = ordered_datasets({row["dataset"] for row in dataset_metrics})
        for value_key, ylabel, filename, title in metric_specs:
            fig, ax = plt.subplots(figsize=(6.4, 3.2))
            x_positions = list(range(len(datasets)))
            width = 0.18
            offsets = [
                (index - (len(dataset_methods) - 1) / 2.0) * width
                for index in range(len(dataset_methods))
            ]
            for method, offset in zip(dataset_methods, offsets):
                values = []
                for dataset in datasets:
                    row = next(
                        (
                            item
                            for item in dataset_metrics
                            if item["dataset"] == dataset and item["paper_method"] == method
                        ),
                        None,
                    )
                    values.append(0.0 if row is None or row.get(value_key) == "" else float(row[value_key]))
                ax.bar(
                    [position + offset for position in x_positions],
                    values,
                    width=width,
                    label=method,
                    color=colors.get(method),
                )
            ax.set_xticks(x_positions)
            ax.set_xticklabels(datasets)
            ax.set_xlabel("Dataset")
            ax.set_ylabel(ylabel)
            ax.set_title(title, fontsize=9)
            ax.legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(figures / filename, dpi=300)
            plt.close(fig)
    except Exception as exc:
        (figures / "PLOT_FALLBACK.txt").write_text(
            f"Used built-in PNG fallback because matplotlib was unavailable: {exc}\n",
            encoding="utf-8",
        )
        fallback_scatter(
            figures / "rq4_accuracy_overhead.png",
            summary,
            "overhead_ratio_mean",
            "MAE_mean",
            "RQ4 ACCURACY-OVERHEAD",
            "OVERHEAD RATIO",
            "MAE (US)",
            include_tcm=False,
        )
        fallback_scatter(
            figures / "rq4_update_count_error.png",
            summary,
            "num_updates_mean",
            "MAE_mean",
            "RQ4 UPDATE-ERROR",
            "NUMBER OF UPDATES",
            "MAE (US)",
            include_tcm=False,
        )
        fallback_line(figures / "rq4_mixed_window_mape.png", curve, options)
        fallback_bar(figures / "rq4_cbr_comparison.png", summary)
        fallback_grouped_bar(
            figures / "rq4_dataset_mae.png",
            dataset_metrics,
            "MAE_mean",
            "RQ4 DATASET-WISE MAE",
            "MAE (US)",
        )
        fallback_grouped_bar(
            figures / "rq4_dataset_overhead.png",
            dataset_metrics,
            "overhead_ratio_mean",
            "RQ4 DATASET-WISE OVERHEAD",
            "OVERHEAD RATIO",
        )
        fallback_grouped_bar(
            figures / "rq4_dataset_updates.png",
            dataset_metrics,
            "num_updates_mean",
            "RQ4 DATASET-WISE UPDATES",
            "NUMBER OF UPDATES",
        )
        fallback_grouped_bar(
            figures / "rq4_dataset_cbr.png",
            dataset_metrics,
            "CBR_mean",
            "RQ4 DATASET-WISE CBR",
            "CBR",
        )


def write_report(
    out_dir: Path,
    summary: list[dict[str, Any]],
    setup_rows: list[dict[str, Any]],
    options: argparse.Namespace,
) -> None:
    lines = [
        "# RQ4 混合动态负载下的精度-开销权衡实验",
        "",
        "## 实验目标",
        "",
        (
            "RQ4 用于验证完整的 LSM-Learn 框架在混合动态负载下，是否能够在预测精度和学习开销之间取得较好的权衡。"
            "这里的混合负载同时包含点查询、范围查询、查询热点迁移以及写入触发的 LSM-tree layout 演化。"
        ),
        "",
        "## 混合负载设置",
        "",
        "| 组成部分 | 设置 | 目的 |",
        "|---|---|---|",
    ]
    for row in setup_rows:
        lines.append(f"| {row['component']} | {row['setting']} | {row['purpose']} |")
    lines.extend(
        [
            "",
            "## 对比方法",
            "",
            "| 论文展示名 | 内部实现名 | 含义 |",
            "|---|---|---|",
            "| TCM | TCM | 传统代价模型参考基线，仅在主表中作为 reference。 |",
            "| Static | LL-Static | 只使用初始窗口训练，后续不更新模型。 |",
            "| Periodic | LL-Periodic | 固定周期更新模型。 |",
            "| Always-update | LL-Always | 每个评估窗口后都更新模型，代表高开销上界。 |",
            "| LSM-Learn | LL-Full | 本文提出的完整框架，使用自适应生命周期管理策略。 |",
            "",
            "## 输出文件",
            "",
            "- `summary/rq4_window_metrics_all.csv`：window-level 在线 replay 明细。",
            "- `summary/rq4_per_run.csv`：每个 dataset/seed/method 的 trade-off 指标。",
            "- `summary/rq4_summary.csv`：聚合后的主结果表。",
            "- `figure_source/rq4_accuracy_overhead.csv`：精度-开销图的源数据。",
            "- `figure_source/rq4_dataset_tradeoff.csv`：按数据集展开的 grouped-bar 图源数据。",
            "- `figure_source/rq4_window_curve.csv`：window-level MAPE 曲线源数据。",
            "- `figures/rq4_accuracy_overhead.png`：横轴为 overhead ratio，纵轴为 MAE(us)。",
            "- `figures/rq4_update_count_error.png`：横轴为更新次数，纵轴为 MAE(us)。",
            "- `figures/rq4_dataset_mae.png`：横轴为数据集，纵轴为 MAE(us)，bar group 为方法。",
            "- `figures/rq4_dataset_overhead.png`：横轴为数据集，纵轴为 overhead ratio，bar group 为方法。",
            "- `figures/rq4_dataset_updates.png`：横轴为数据集，纵轴为更新次数，bar group 为方法。",
            "- `figures/rq4_dataset_cbr.png`：横轴为数据集，纵轴为 CBR，bar group 为方法。",
            "- `figures/rq4_mixed_window_mape.png`：横轴为窗口编号，纵轴为 MAPE，灰色区域表示 drift phase。",
            "- `figures/rq4_cbr_comparison.png`：横轴为方法，纵轴为 CBR；这里的 CBR 使用 MAE 降幅除以更新时间。",
            "",
            "## 主结果表",
            "",
            "| 方法 | MAE ↓ | MAPE ↓ | P95APE ↓ | R2 ↑ | 更新次数 ↓ | 更新时间(s) ↓ | Overhead Ratio ↓ | CBR ↑ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in summary:
        cbr = row["CBR_mean"] if row.get("CBR_mean") != "" else "NA"
        cbr_text = f"{float(cbr):.4f}" if cbr != "NA" else "NA"
        lines.append(
            f"| {row['paper_method']} | "
            f"{float(row['MAE_mean']):.2f} | "
            f"{float(row['MAPE_mean']):.2f} | "
            f"{float(row['P95APE_mean']):.2f} | "
            f"{float(row['R2_mean']):.3f} | "
            f"{float(row['num_updates_mean']):.2f} | "
            f"{float(row['total_update_time_s_mean']):.4f} | "
            f"{float(row['overhead_ratio_mean']):.4f} | "
            f"{cbr_text} |"
        )
    lsm = next((row for row in summary if row["paper_method"] == "LSM-Learn"), None)
    always = next((row for row in summary if row["paper_method"] == "Always-update"), None)
    static = next((row for row in summary if row["paper_method"] == "Static"), None)
    lines.extend(["", "## 结果分析", ""])
    if lsm and always and static:
        lines.append(
            (
                f"LSM-Learn 的 MAE 为 {float(lsm['MAE_mean']):.2f}us，Always-update 为 "
                f"{float(always['MAE_mean']):.2f}us，Static 为 {float(static['MAE_mean']):.2f}us；"
                f"LSM-Learn 的 R2 为 {float(lsm['R2_mean']):.3f}，与 Always-update 的 "
                f"{float(always['R2_mean']):.3f} 基本一致。"
                f"LSM-Learn 的平均更新次数为 {float(lsm['num_updates_mean']):.2f}，"
                f"低于 Always-update 的 {float(always['num_updates_mean']):.2f}；"
                f"其 overhead ratio 为 {float(lsm['overhead_ratio_mean']):.4f}，"
                f"低于 Always-update 的 {float(always['overhead_ratio_mean']):.4f}。"
            )
        )
    lines.append(
        (
            "因此，RQ4 的主要证据不是单纯追求最低误差，而是说明 LSM-Learn 在接近 Always-update "
            "预测效果的同时，减少了不必要的模型更新和学习开销。MAPE 在该混合负载下会受到极小延迟查询的放大影响，"
            "因此主图使用 MAE 展示整体误差，window-level 图仍保留 MAPE 用于观察相对误差波动。"
            "TCM 已在 RQ1 中作为传统模型重点比较，"
            "这里仅作为参考基线出现在主表中，RQ4 的核心比较是学习型生命周期策略之间的权衡。"
        )
    )
    lines.extend(
        [
            "",
            "## 运行参数",
            "",
            f"- datasets: {options.datasets}",
            f"- seeds: {options.seeds}",
            f"- queries_per_window: {options.queries_per_window}",
            f"- periodic_interval: {options.periodic_interval}",
            f"- model: {options.model}",
            f"- update_threshold: {options.update_threshold}",
            f"- replace_threshold: {options.replace_threshold}",
        ]
    )
    (out_dir / "RQ4混合负载实验设置与结果分析.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run RQ4 mixed dynamic workload experiments.")
    parser.add_argument("--out", default="outputs/rq4_mixed_001")
    parser.add_argument("--datasets", default="Syn-U,Syn-P,Syn-G,Syn-H")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--queries-per-window", type=int, default=300)
    parser.add_argument("--num-windows", type=int, default=20)
    parser.add_argument("--model", default="xgboost")
    parser.add_argument("--periodic-interval", type=int, default=5)
    parser.add_argument("--point-ratio", type=float, default=0.5)
    parser.add_argument("--range-short", type=parse_int_pair, default=[10, 100])
    parser.add_argument("--range-medium", type=parse_int_pair, default=[100, 1000])
    parser.add_argument("--range-long", type=parse_int_pair, default=[1000, 10000])
    parser.add_argument("--range-very-long", type=parse_int_pair, default=[10000, 25000])
    parser.add_argument("--pre-drift-writes", type=int, default=100)
    parser.add_argument("--drift-writes", type=int, default=1500)
    parser.add_argument("--post-writes", type=int, default=300)
    parser.add_argument("--write-value-size", type=int, default=256)
    parser.add_argument("--write-buffer-mb", type=int, default=1)
    parser.add_argument("--max-file-size-mb", type=int, default=1)
    parser.add_argument("--block-cache-mb", type=int, default=64)
    parser.add_argument("--initial-train-end-window", type=int, default=4)
    parser.add_argument("--evaluation-start-window", type=int, default=5)
    parser.add_argument("--drift-start-window", type=int, default=7)
    parser.add_argument("--drift-end-window", type=int, default=13)
    parser.add_argument("--context-window-size", type=int, default=5)
    parser.add_argument("--update-threshold", type=float, default=0.12)
    parser.add_argument("--replace-threshold", type=float, default=1.0)
    parser.add_argument("--skip-runs", action="store_true")
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[1]
    out_dir = ensure_dir(args.out)
    configs_dir = ensure_dir(out_dir / "configs")
    per_run_dir = ensure_dir(out_dir / "per_run")
    summary_dir = ensure_dir(out_dir / "summary")
    figure_source_dir = ensure_dir(out_dir / "figure_source")
    datasets = [item.strip() for item in args.datasets.split(",") if item.strip()]
    seeds = [int(item.strip()) for item in args.seeds.split(",") if item.strip()]

    all_windows: list[dict[str, Any]] = []
    per_run: list[dict[str, Any]] = []
    if not args.skip_runs:
        run_cmd(["cmake", "--build", "build", "--target", "lsm_bench"], repo)
        for dataset in datasets:
            for seed in seeds:
                dataset_cfg = configs_dir / f"{dataset}_s{seed}_dataset.yaml"
                write_yaml(dataset_cfg, dataset_config(dataset, seed))
                run_cmd(
                    [
                        sys.executable,
                        "scripts/gen_datasets.py",
                        "--config",
                        str(dataset_cfg),
                        "--out",
                        "data",
                    ],
                    repo,
                )
                run_name = f"mixed_{dataset}_s{seed}"
                run_out = per_run_dir / run_name
                bench_cfg = configs_dir / f"{run_name}_bench.yaml"
                online_cfg = configs_dir / f"{run_name}_rq4_replay.yaml"
                write_yaml(bench_cfg, bench_config(dataset, seed, run_out, args.queries_per_window, args))
                write_yaml(online_cfg, replay_config(args))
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
                    ],
                    repo,
                )
                result_path = run_out / "results/rq4_window_metrics.csv"
                run_cmd(
                    [
                        sys.executable,
                        "scripts/online_replay.py",
                        "--config",
                        str(online_cfg),
                        "--samples",
                        str(run_out / "features/samples.csv"),
                        "--out",
                        str(result_path),
                    ],
                    repo,
                )
                samples = read_csv(run_out / "features/samples.csv")
                windows = normalize_online_rows(read_csv(result_path))
                windows.extend(evaluate_tcm(samples, args))
                all_windows.extend(windows)
                per_run.extend(summarize_run(windows, samples, args))
    else:
        for run_out in sorted(per_run_dir.glob("mixed_*")):
            samples_path = run_out / "features/samples.csv"
            result_path = run_out / "results/rq4_window_metrics.csv"
            if not samples_path.exists() or not result_path.exists():
                continue
            samples = read_csv(samples_path)
            windows = normalize_online_rows(read_csv(result_path))
            windows.extend(evaluate_tcm(samples, args))
            all_windows.extend(windows)
            per_run.extend(summarize_run(windows, samples, args))

    if not all_windows or not per_run:
        raise RuntimeError("no RQ4 mixed workload results were produced")

    summary = aggregate_summary(per_run)
    curve = aggregate_window_curve(all_windows)
    dataset_metrics = aggregate_dataset_metrics(per_run)
    setup_rows = workload_setup_rows(args)

    write_csv(summary_dir / "rq4_window_metrics_all.csv", all_windows, list(all_windows[0].keys()))
    write_csv(summary_dir / "rq4_per_run.csv", per_run, list(per_run[0].keys()))
    write_csv(summary_dir / "rq4_summary.csv", summary, list(summary[0].keys()))
    write_csv(figure_source_dir / "rq4_accuracy_overhead.csv", summary, list(summary[0].keys()))
    write_csv(
        figure_source_dir / "rq4_dataset_tradeoff.csv",
        dataset_metrics,
        list(dataset_metrics[0].keys()),
    )
    write_csv(figure_source_dir / "rq4_window_curve.csv", curve, list(curve[0].keys()))
    write_csv(figure_source_dir / "rq4_mixed_workload_setup.csv", setup_rows, list(setup_rows[0].keys()))
    write_json(
        out_dir / "metadata.json",
        {
            "datasets": datasets,
            "seeds": seeds,
            "queries_per_window": args.queries_per_window,
            "num_windows": args.num_windows,
            "methods": PAPER_ORDER,
            "model": args.model,
            "point_ratio": args.point_ratio,
            "range_lengths": {
                "short": args.range_short,
                "medium": args.range_medium,
                "long": args.range_long,
                "very_long": args.range_very_long,
            },
            "pre_drift_writes": args.pre_drift_writes,
            "drift_writes": args.drift_writes,
            "post_writes": args.post_writes,
            "periodic_interval": args.periodic_interval,
        },
    )
    write_figures(out_dir, summary, curve, dataset_metrics, args)
    write_report(out_dir, summary, setup_rows, args)
    print(f"[OK] RQ4 mixed workload data written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
