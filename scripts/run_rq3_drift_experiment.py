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
from utils.io import ensure_dir, write_csv, write_json


METHODS = ["LL-Static", "LL-Periodic", "LL-Always", "LL-Full"]
SCENARIOS = ["workload", "layout", "mixed"]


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


def parse_int_pair(text: str) -> list[int]:
    parts = [int(item.strip()) for item in text.split(",") if item.strip()]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"expected two comma-separated integers, got {text!r}")
    return parts


def bench_config(
    dataset: str,
    scenario: str,
    seed: int,
    out_dir: Path,
    queries_per_window: int,
    options: argparse.Namespace,
) -> dict[str, Any]:
    layout_drift = scenario in {"layout", "mixed"}
    workload_drift = scenario in {"workload", "mixed"}
    point_ratio = float(options.point_ratio)
    return {
        "run_id": f"rq3_{scenario}_{dataset}_s{seed}",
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
            "name": f"rq3_{scenario}_drift",
            "num_windows": 20,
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
                "enabled": workload_drift,
                "pre_drift_percent": [0, 20],
                "drift_percent": [60, 90],
                "post_drift_percent": [60, 90],
            },
            "write_burst": {
                "enabled": layout_drift,
                "pre_drift": 0,
                "drift": options.drift_writes if layout_drift else 0,
                "post_drift": options.post_writes if layout_drift else 0,
                "value_size_bytes": options.write_value_size,
            },
        },
        "drift": {
            "enabled": True,
            "scenario": scenario,
            "drift_windows": [7, 13],
        },
        "snapshot": {"interval_queries": queries_per_window},
    }


def replay_config(scenario: str, periodic_interval: int) -> dict[str, Any]:
    return {
        "experiment": "rq3",
        "model": "xgboost",
        "methods": METHODS,
        "drift_scenario": scenario,
        "window_metric": "MAPE",
        "initial_train_windows": [1, 4],
        "evaluation_start_window": 5,
        "drift_start_window": 7,
        "periodic_update": {"interval_windows": periodic_interval},
        "drift_detection": {
            "lambda_x": 0.5,
            "lambda_e": 0.5,
            "delta_1": 0.2,
            "delta_2": 0.5,
            "context_window_size": 5,
            "recovery_epsilon": 0.1,
        },
    }


def summarize_run(
    rows: list[dict[str, str]],
    dataset: str,
    scenario: str,
    seed: int,
    epsilon: float,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    drift_start = 7
    for method in METHODS:
        subset = [row for row in rows if row.get("method") == method]
        if not subset:
            continue
        pre = [as_float(row["MAPE"]) for row in subset if row.get("phase") == "pre_drift"]
        drift = [as_float(row["MAPE"]) for row in subset if row.get("phase") == "drift"]
        post = [as_float(row["MAPE"]) for row in subset if row.get("phase") == "post_drift"]
        pre_mape = statistics.mean(pre) if pre else 0.0
        recovery_threshold = (1.0 + epsilon) * pre_mape
        recovery_windows = ""
        if pre_mape > 0.0:
            for row in subset:
                window = int(row["window_id"])
                if window >= drift_start and as_float(row["MAPE"]) <= recovery_threshold:
                    recovery_windows = max(0, window - drift_start)
                    break
        updates = [row for row in subset if row.get("update_triggered") == "1"]
        first_update_delay = ""
        for row in updates:
            window = int(row["window_id"])
            if window >= drift_start:
                first_update_delay = max(0, window - drift_start)
                break
        output.append(
            {
                "dataset": dataset,
                "seed": seed,
                "drift_scenario": scenario,
                "method": method,
                "pre_MAPE": pre_mape,
                "drift_MAPE": statistics.mean(drift) if drift else 0.0,
                "post_MAPE": statistics.mean(post) if post else 0.0,
                "peak_MAPE": max((as_float(row["MAPE"]) for row in subset), default=0.0),
                "recovery_windows": recovery_windows,
                "first_update_delay": first_update_delay,
                "num_updates": len(updates),
                "total_update_time_s": sum(as_float(row["update_time_s"]) for row in updates),
                "avg_train_samples": statistics.mean(
                    as_float(row["num_train_samples"]) for row in subset
                ),
            }
        )
    return output


def mean_numeric(rows: list[dict[str, Any]], key: str) -> tuple[float, float, float]:
    values = [as_float(row.get(key)) for row in rows if row.get(key) != ""]
    return mean_std(values)


def aggregate_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for scenario in SCENARIOS:
        for method in METHODS:
            subset = [
                row
                for row in rows
                if row["drift_scenario"] == scenario and row["method"] == method
            ]
            if not subset:
                continue
            row: dict[str, Any] = {
                "drift_scenario": scenario,
                "method": method,
                "num_runs": len(subset),
            }
            for metric in [
                "pre_MAPE",
                "drift_MAPE",
                "post_MAPE",
                "peak_MAPE",
                "recovery_windows",
                "first_update_delay",
                "num_updates",
                "total_update_time_s",
                "avg_train_samples",
            ]:
                mean, std, se = mean_numeric(subset, metric)
                row[f"{metric}_mean"] = mean
                row[f"{metric}_std"] = std
                row[f"{metric}_se"] = se
            output.append(row)
    return output


def latex_summary(rows: list[dict[str, Any]]) -> str:
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{RQ3 lifecycle management under drift.}",
        "\\label{tab:rq3-lifecycle}",
        "\\begin{tabular}{llrrrrr}",
        "\\toprule",
        "Scenario & Method & Pre MAPE & Drift MAPE & Post MAPE & Recovery & Updates \\\\",
        "\\midrule",
    ]
    for row in rows:
        lines.append(
            f"{row['drift_scenario']} & {row['method']} & "
            f"{float(row['pre_MAPE_mean']):.2f} & "
            f"{float(row['drift_MAPE_mean']):.2f} & "
            f"{float(row['post_MAPE_mean']):.2f} & "
            f"{float(row['recovery_windows_mean']):.2f} & "
            f"{float(row['num_updates_mean']):.2f} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    return "\n".join(lines)


def aggregate_window_curves(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    keys = sorted(
        {
            (row["drift_scenario"], row["method"], int(row["window_id"]), row["phase"])
            for row in rows
        }
    )
    for scenario, method, window, phase in keys:
        values = [
            as_float(row["MAPE"])
            for row in rows
            if row["drift_scenario"] == scenario
            and row["method"] == method
            and int(row["window_id"]) == window
        ]
        mean, std, se = mean_std(values)
        output.append(
            {
                "drift_scenario": scenario,
                "method": method,
                "window_id": window,
                "phase": phase,
                "MAPE_mean": mean,
                "MAPE_std": std,
                "MAPE_se": se,
                "num_runs": len(values),
            }
        )
    return output


def aggregate_drift_score_actions(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    keys = sorted(
        {
            (row["drift_scenario"], int(row["window_id"]), row["phase"])
            for row in rows
            if row.get("method") == "LL-Full"
        }
    )
    for scenario, window, phase in keys:
        subset = [
            row
            for row in rows
            if row.get("method") == "LL-Full"
            and row["drift_scenario"] == scenario
            and int(row["window_id"]) == window
        ]
        scores = [as_float(row["drift_score"]) for row in subset]
        shifts = [as_float(row["feature_shift"]) for row in subset]
        degradation = [as_float(row["error_degradation"]) for row in subset]
        updates = [1.0 if row.get("action") == "update" else 0.0 for row in subset]
        replaces = [1.0 if row.get("action") == "replace" else 0.0 for row in subset]
        score_mean, score_std, score_se = mean_std(scores)
        shift_mean, _, _ = mean_std(shifts)
        degradation_mean, _, _ = mean_std(degradation)
        update_rate, _, _ = mean_std(updates)
        replace_rate, _, _ = mean_std(replaces)
        output.append(
            {
                "drift_scenario": scenario,
                "window_id": window,
                "phase": phase,
                "drift_score_mean": score_mean,
                "drift_score_std": score_std,
                "drift_score_se": score_se,
                "feature_shift_mean": shift_mean,
                "error_degradation_mean": degradation_mean,
                "update_rate": update_rate,
                "replace_rate": replace_rate,
                "num_runs": len(subset),
            }
        )
    return output


def tradeoff_rows(summary: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in summary:
        rows.append(
            {
                "drift_scenario": row["drift_scenario"],
                "method": row["method"],
                "post_MAPE_mean": row["post_MAPE_mean"],
                "post_MAPE_se": row["post_MAPE_se"],
                "num_updates_mean": row["num_updates_mean"],
                "total_update_time_s_mean": row["total_update_time_s_mean"],
            }
        )
    return rows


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


def fallback_line_png(
    path: Path,
    series: dict[str, list[tuple[int, float]]],
    drift_range: tuple[int, int] = (7, 13),
    threshold_lines: list[tuple[float, tuple[int, int, int]]] | None = None,
) -> None:
    width, height = 960, 540
    left, right, top, bottom = 80, 40, 40, 70
    pixels = blank_canvas(width, height)
    all_points = [point for values in series.values() for point in values]
    if not all_points:
        write_png(path, width, height, pixels)
        return
    min_x = min(x for x, _ in all_points)
    max_x = max(x for x, _ in all_points)
    max_y = max(1.0, max(y for _, y in all_points))
    if threshold_lines:
        max_y = max(max_y, max(value for value, _ in threshold_lines) * 1.1)

    def px(x: int) -> int:
        return left + int((x - min_x) / max(1, max_x - min_x) * (width - left - right))

    def py(y: float) -> int:
        return height - bottom - int(y / max_y * (height - top - bottom))

    draw_rect(pixels, px(drift_range[0]), top, px(drift_range[1]), height - bottom, (238, 238, 238))
    draw_line(pixels, left, height - bottom, width - right, height - bottom, (40, 40, 40), 2)
    draw_line(pixels, left, top, left, height - bottom, (40, 40, 40), 2)
    colors = {
        "LL-Static": (44, 123, 182),
        "LL-Periodic": (215, 48, 39),
        "LL-Full": (26, 152, 80),
        "LL-Always": (117, 112, 179),
        "DriftScore": (26, 152, 80),
    }
    for value, color in threshold_lines or []:
        y = py(value)
        draw_line(pixels, left, y, width - right, y, color, 1)
    for name, values in series.items():
        color = colors.get(name, (0, 0, 0))
        points = [(px(x), py(y)) for x, y in values]
        for (x0, y0), (x1, y1) in zip(points, points[1:]):
            draw_line(pixels, x0, y0, x1, y1, color, 3)
        for x, y in points:
            draw_rect(pixels, x - 4, y - 4, x + 4, y + 4, color)
    write_png(path, width, height, pixels)


def fallback_scatter_png(path: Path, rows: list[dict[str, Any]]) -> None:
    width, height = 960, 540
    left, right, top, bottom = 80, 40, 40, 70
    pixels = blank_canvas(width, height)
    max_x = max(1.0, max(as_float(row["total_update_time_s_mean"]) for row in rows))
    max_y = max(1.0, max(as_float(row["post_MAPE_mean"]) for row in rows))

    def px(x: float) -> int:
        return left + int(x / max_x * (width - left - right))

    def py(y: float) -> int:
        return height - bottom - int(y / max_y * (height - top - bottom))

    draw_line(pixels, left, height - bottom, width - right, height - bottom, (40, 40, 40), 2)
    draw_line(pixels, left, top, left, height - bottom, (40, 40, 40), 2)
    colors = {
        "LL-Static": (44, 123, 182),
        "LL-Periodic": (215, 48, 39),
        "LL-Full": (26, 152, 80),
        "LL-Always": (117, 112, 179),
    }
    for row in rows:
        color = colors.get(row["method"], (0, 0, 0))
        x = px(as_float(row["total_update_time_s_mean"]))
        y = py(as_float(row["post_MAPE_mean"]))
        draw_rect(pixels, x - 7, y - 7, x + 7, y + 7, color)
    write_png(path, width, height, pixels)


def write_plot_sources(
    out_dir: Path,
    curve_rows: list[dict[str, Any]],
    drift_action_rows: list[dict[str, Any]],
    tradeoff: list[dict[str, Any]],
) -> None:
    source_dir = ensure_dir(out_dir / "figure_source")
    write_csv(source_dir / "fig1_window_mape_curve.csv", curve_rows, list(curve_rows[0].keys()))
    write_csv(
        source_dir / "fig2_drift_score_actions.csv",
        drift_action_rows,
        list(drift_action_rows[0].keys()),
    )
    write_csv(source_dir / "fig3_update_cost_tradeoff.csv", tradeoff, list(tradeoff[0].keys()))


def write_figures(
    out_dir: Path,
    curve_rows: list[dict[str, Any]],
    drift_action_rows: list[dict[str, Any]],
    tradeoff: list[dict[str, Any]],
) -> None:
    figures = ensure_dir(out_dir / "figures")
    try:
        import matplotlib.pyplot as plt

        for scenario in SCENARIOS:
            subset = [row for row in curve_rows if row["drift_scenario"] == scenario]
            if not subset:
                continue
            fig, ax = plt.subplots(figsize=(4.8, 2.8))
            ax.axvspan(7, 13, color="#dddddd", alpha=0.6, linewidth=0)
            for method in ["LL-Static", "LL-Periodic", "LL-Full"]:
                method_rows = [row for row in subset if row["method"] == method]
                xs = [int(row["window_id"]) for row in method_rows]
                ys = [float(row["MAPE_mean"]) for row in method_rows]
                ax.plot(xs, ys, marker="o", linewidth=1.4, markersize=3, label=method)
            ax.set_xlabel("Window")
            ax.set_ylabel("MAPE (%)")
            ax.set_title(f"RQ3 {scenario} drift", fontsize=9)
            ax.legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(figures / f"rq3_drift_curve_{scenario}.pdf", dpi=300)
            fig.savefig(figures / f"rq3_drift_curve_{scenario}.png", dpi=300)
            plt.close(fig)

            action_subset = [row for row in drift_action_rows if row["drift_scenario"] == scenario]
            if action_subset:
                fig, ax = plt.subplots(figsize=(4.8, 2.8))
                ax.axvspan(7, 13, color="#dddddd", alpha=0.6, linewidth=0)
                ax.plot(
                    [int(row["window_id"]) for row in action_subset],
                    [float(row["drift_score_mean"]) for row in action_subset],
                    marker="o",
                    linewidth=1.4,
                    markersize=3,
                    label="Drift score",
                )
                ax.axhline(0.2, linestyle="--", linewidth=1.0, label="update threshold")
                ax.axhline(0.5, linestyle=":", linewidth=1.0, label="replace threshold")
                ax.set_xlabel("Window")
                ax.set_ylabel("Drift score")
                ax.set_title(f"RQ3 {scenario} actions", fontsize=9)
                ax.legend(fontsize=7)
                fig.tight_layout()
                fig.savefig(figures / f"rq3_drift_score_actions_{scenario}.png", dpi=300)
                plt.close(fig)

            tradeoff_subset = [row for row in tradeoff if row["drift_scenario"] == scenario]
            if tradeoff_subset:
                fig, ax = plt.subplots(figsize=(4.2, 2.8))
                for row in tradeoff_subset:
                    ax.scatter(
                        float(row["total_update_time_s_mean"]),
                        float(row["post_MAPE_mean"]),
                        label=row["method"],
                    )
                ax.set_xlabel("Total update time (s)")
                ax.set_ylabel("Post-drift MAPE (%)")
                ax.set_title(f"RQ3 {scenario} cost/accuracy", fontsize=9)
                ax.legend(fontsize=7)
                fig.tight_layout()
                fig.savefig(figures / f"rq3_cost_accuracy_tradeoff_{scenario}.png", dpi=300)
                plt.close(fig)
    except Exception:
        for scenario in SCENARIOS:
            (figures / f"rq3_drift_curve_{scenario}.pdf").write_text(
                f"RQ3 {scenario} drift placeholder\n", encoding="utf-8"
            )
            subset = [row for row in curve_rows if row["drift_scenario"] == scenario]
            series: dict[str, list[tuple[int, float]]] = {}
            for method in ["LL-Static", "LL-Periodic", "LL-Full"]:
                values = [
                    (int(row["window_id"]), as_float(row["MAPE_mean"]))
                    for row in subset
                    if row["method"] == method
                ]
                if values:
                    series[method] = values
            fallback_line_png(figures / f"rq3_fig1_window_mape_{scenario}.png", series)

            action_subset = [row for row in drift_action_rows if row["drift_scenario"] == scenario]
            if action_subset:
                fallback_line_png(
                    figures / f"rq3_fig2_drift_score_actions_{scenario}.png",
                    {
                        "DriftScore": [
                            (int(row["window_id"]), as_float(row["drift_score_mean"]))
                            for row in action_subset
                        ]
                    },
                    threshold_lines=[(0.2, (215, 48, 39)), (0.5, (117, 112, 179))],
                )

            tradeoff_subset = [row for row in tradeoff if row["drift_scenario"] == scenario]
            if tradeoff_subset:
                fallback_scatter_png(
                    figures / f"rq3_fig3_update_cost_tradeoff_{scenario}.png",
                    tradeoff_subset,
                )


def write_report(
    out_dir: Path,
    summary: list[dict[str, Any]],
    curve_rows: list[dict[str, Any]],
    datasets: list[str],
    seeds: list[int],
    queries_per_window: int,
    point_ratio: float,
    drift_writes: int,
    post_writes: int,
) -> None:
    lines = [
        "# RQ3 Drift-Aware Lifecycle Management",
        "",
        "## 实验目标",
        "",
        "RQ3 验证 workload drift 和 LSM-tree layout drift 发生时，静态模型是否失效，以及 drift-aware lifecycle management 是否能在较少更新成本下恢复预测有效性。",
        "",
        "## 实验设置",
        "",
        f"- 数据集：{', '.join(datasets)}。",
        f"- Seeds：{', '.join(str(seed) for seed in seeds)}。",
        f"- 每个 run：20 windows，{queries_per_window} queries/window，point_ratio={point_ratio:.2f}。",
        "- 初始训练窗口：1-4；评估窗口从 5 开始；drift phase 为 windows 7-13。",
        "- Workload drift：查询热点从 key-space 低位段 [0%,20%] 移到高位段 [60%,90%]。",
        f"- Layout drift：drift phase 每 window 追加 {drift_writes} writes，post-drift 每 window 追加 {post_writes} writes。",
        "- Mixed drift：同时启用 hotspot shift 和 write burst。",
        "- 对比方法：LL-Static, LL-Periodic, LL-Always, LL-Full。",
        "",
        "## 输出文件",
        "",
        "- `summary/rq3_window_metrics_all.csv`：所有 run 的 window-level replay 明细。",
        "- `summary/rq3_window_curve.csv`：按 scenario/method/window 聚合的曲线数据。",
        "- `summary/rq3_lifecycle_per_run.csv`：每个 dataset/seed/scenario/method 的 lifecycle 指标。",
        "- `summary/rq3_lifecycle_summary.csv`：跨 dataset/seed 聚合后的主表数据。",
        "- `figure_source/fig1_window_mape_curve.csv`：Figure 1 的窗口 MAPE 曲线源数据。",
        "- `figure_source/fig2_drift_score_actions.csv`：Figure 2 的 drift score/action 源数据。",
        "- `figure_source/fig3_update_cost_tradeoff.csv`：Figure 3 的更新成本-精度权衡源数据。",
        "- `rq3_lifecycle_table.tex`：论文表格 LaTeX。",
        "",
        "## 简要结果分析",
        "",
    ]
    for scenario in SCENARIOS:
        full = next(
            (row for row in summary if row["drift_scenario"] == scenario and row["method"] == "LL-Full"),
            None,
        )
        static = next(
            (row for row in summary if row["drift_scenario"] == scenario and row["method"] == "LL-Static"),
            None,
        )
        if full and static:
            lines.append(
                f"- {scenario}: LL-Full post-drift MAPE={float(full['post_MAPE_mean']):.2f}%，"
                f"LL-Static post-drift MAPE={float(static['post_MAPE_mean']):.2f}%，"
                f"LL-Full 平均更新 {float(full['num_updates_mean']):.2f} 次。"
            )
    lines.extend(["", "## LaTeX", "", "```latex", latex_summary(summary), "```"])
    (out_dir / "RQ3实验设置与结果分析.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "rq3_lifecycle_table.tex").write_text(latex_summary(summary) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run RQ3 drift-aware lifecycle experiments.")
    parser.add_argument("--out", default="outputs/rq3_drift_lifecycle_001")
    parser.add_argument("--datasets", default="Syn-U,Syn-P,Syn-G,Syn-H")
    parser.add_argument("--scenarios", default="workload,layout,mixed")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--queries-per-window", type=int, default=300)
    parser.add_argument("--periodic-interval", type=int, default=5)
    parser.add_argument("--point-ratio", type=float, default=0.5)
    parser.add_argument("--range-short", type=parse_int_pair, default=[10, 100])
    parser.add_argument("--range-medium", type=parse_int_pair, default=[100, 1000])
    parser.add_argument("--range-long", type=parse_int_pair, default=[1000, 10000])
    parser.add_argument("--range-very-long", type=parse_int_pair, default=[10000, 25000])
    parser.add_argument("--drift-writes", type=int, default=1500)
    parser.add_argument("--post-writes", type=int, default=300)
    parser.add_argument("--write-value-size", type=int, default=256)
    parser.add_argument("--write-buffer-mb", type=int, default=1)
    parser.add_argument("--max-file-size-mb", type=int, default=1)
    parser.add_argument("--block-cache-mb", type=int, default=64)
    parser.add_argument("--skip-runs", action="store_true")
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[1]
    out_dir = ensure_dir(args.out)
    configs_dir = ensure_dir(out_dir / "configs")
    per_run_dir = ensure_dir(out_dir / "per_run")
    summary_dir = ensure_dir(out_dir / "summary")
    datasets = [item.strip() for item in args.datasets.split(",") if item.strip()]
    scenarios = [item.strip() for item in args.scenarios.split(",") if item.strip()]
    seeds = [int(item.strip()) for item in args.seeds.split(",") if item.strip()]

    all_windows: list[dict[str, str]] = []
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
                for scenario in scenarios:
                    run_name = f"{scenario}_{dataset}_s{seed}"
                    run_out = per_run_dir / run_name
                    bench_cfg = configs_dir / f"{run_name}_bench.yaml"
                    online_cfg = configs_dir / f"{run_name}_rq3.yaml"
                    write_yaml(
                        bench_cfg,
                        bench_config(
                            dataset,
                            scenario,
                            seed,
                            run_out,
                            args.queries_per_window,
                            args,
                        ),
                    )
                    write_yaml(online_cfg, replay_config(scenario, args.periodic_interval))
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
                    result_path = run_out / "results/rq3_window_metrics.csv"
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
                    all_windows.extend(read_csv(result_path))
    else:
        for path in sorted(per_run_dir.glob("*/results/rq3_window_metrics.csv")):
            all_windows.extend(read_csv(path))

    if not all_windows:
        raise RuntimeError("no RQ3 window metrics were produced")

    per_run: list[dict[str, Any]] = []
    epsilon = 0.1
    for scenario in scenarios:
        for dataset in datasets:
            for seed in seeds:
                subset = [
                    row
                    for row in all_windows
                    if row.get("drift_scenario") == scenario
                    and row.get("dataset") == dataset
                    and int(float(row.get("seed", -1) or -1)) == seed
                    and row.get("method") in METHODS
                ]
                per_run.extend(summarize_run(subset, dataset, scenario, seed, epsilon))

    lifecycle_summary = aggregate_summary(per_run)
    curve_rows = aggregate_window_curves(all_windows)
    drift_action_rows = aggregate_drift_score_actions(all_windows)
    tradeoff = tradeoff_rows(lifecycle_summary)

    write_csv(summary_dir / "rq3_window_metrics_all.csv", all_windows, list(all_windows[0].keys()))
    write_csv(summary_dir / "rq3_window_curve.csv", curve_rows, list(curve_rows[0].keys()))
    write_csv(summary_dir / "rq3_lifecycle_per_run.csv", per_run, list(per_run[0].keys()))
    write_csv(
        summary_dir / "rq3_lifecycle_summary.csv",
        lifecycle_summary,
        list(lifecycle_summary[0].keys()),
    )
    write_plot_sources(out_dir, curve_rows, drift_action_rows, tradeoff)
    write_json(
        out_dir / "metadata.json",
        {
            "datasets": datasets,
            "scenarios": scenarios,
            "seeds": seeds,
            "queries_per_window": args.queries_per_window,
            "methods": METHODS,
            "point_ratio": args.point_ratio,
            "range_lengths": {
                "short": args.range_short,
                "medium": args.range_medium,
                "long": args.range_long,
                "very_long": args.range_very_long,
            },
            "drift_writes": args.drift_writes,
            "post_writes": args.post_writes,
            "write_value_size": args.write_value_size,
            "write_buffer_mb": args.write_buffer_mb,
            "max_file_size_mb": args.max_file_size_mb,
            "block_cache_mb": args.block_cache_mb,
        },
    )
    write_figures(out_dir, curve_rows, drift_action_rows, tradeoff)
    write_report(
        out_dir,
        lifecycle_summary,
        curve_rows,
        datasets,
        seeds,
        args.queries_per_window,
        args.point_ratio,
        args.drift_writes,
        args.post_writes,
    )
    print(f"[OK] RQ3 drift lifecycle data written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
