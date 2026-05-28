#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from pathlib import Path
from typing import Any

from run_batch_point_experiment import FEATURE_SETTINGS, as_float, matrix, select_features, target
from utils.io import ensure_dir, write_csv
from utils.metrics import regression_metrics
from utils.models import make_regressor, timed_fit, timed_predict


DATASETS = ["Syn-U", "Syn-P", "Syn-G", "Syn-H"]
FEATURE_ORDER = ["W", "W+G", "W+L", "W+Q", "Full"]
MODELS = ["tcm", "random_forest", "mlp", "xgboost"]
MODEL_LABELS = {
    "tcm": "TCM",
    "random_forest": "RandomForest",
    "mlp": "MLP",
    "xgboost": "XGBoost",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def write_wide(path: Path, key_name: str, keys: list[str], columns: list[str], values: dict[tuple[str, str], float]) -> None:
    rows = []
    for key in keys:
        row: dict[str, Any] = {key_name: key}
        for column in columns:
            row[column] = values.get((key, column), "")
        rows.append(row)
    write_csv(path, rows, [key_name] + columns)


def mean(values: list[float]) -> float:
    return statistics.mean(values) if values else 0.0


def union_columns(rows: list[dict[str, Any]]) -> list[str]:
    preferred = [
        "figure",
        "task",
        "dataset",
        "model",
        "feature_setting",
        "MAPE",
        "R2",
        "MAE",
        "RMSE",
        "P95APE",
        "num_runs",
        "num_samples",
        "num_test_samples",
    ]
    seen = {key for row in rows for key in row}
    return [key for key in preferred if key in seen] + sorted(seen.difference(preferred))


def split_random(rows: list[dict[str, str]], seed: int, train_ratio: float = 0.8) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    cut = int(train_ratio * len(shuffled))
    return shuffled[:cut], shuffled[cut:]


def evaluate_rows(
    rows: list[dict[str, str]],
    manifest: dict[str, str],
    setting: str,
    model_name: str,
    split_seed: int,
) -> dict[str, float]:
    train, test = split_random(rows, split_seed)
    features = select_features(manifest, setting)
    model = make_regressor(model_name, features)
    timed_fit(model, matrix(train, features), target(train))
    predictions, _ = timed_predict(model, matrix(test, features))
    return regression_metrics(target(test), predictions)


def load_manifest(samples_path: Path) -> dict[str, str]:
    return json.loads(samples_path.with_name("feature_manifest.json").read_text(encoding="utf-8"))


def range_dataset_metrics(range_out: Path) -> list[dict[str, Any]]:
    rows = read_csv(range_out / "summary/rq2_ablation_all.csv")
    output = []
    for dataset in DATASETS:
        for setting in FEATURE_ORDER:
            subset = [
                row
                for row in rows
                if row["dataset"] == dataset
                and row["query_type"] == "range"
                and row["feature_setting"] == setting
            ]
            output.append(
                {
                    "figure": "Fig1",
                    "task": "Range",
                    "dataset": dataset,
                    "feature_setting": setting,
                    "MAPE": mean([as_float(row["MAPE"]) for row in subset]),
                    "R2": mean([as_float(row["R2"]) for row in subset]),
                    "MAE": mean([as_float(row["MAE"]) for row in subset]),
                    "RMSE": mean([as_float(row["RMSE"]) for row in subset]),
                    "P95APE": mean([as_float(row["P95APE"]) for row in subset]),
                    "num_runs": len(subset),
                }
            )
    return output


def batch_point_dataset_metrics(batch_out: Path, split_seed: int) -> list[dict[str, Any]]:
    output = []
    for dataset in DATASETS:
        dataset_rows: list[dict[str, str]] = []
        manifest: dict[str, str] | None = None
        for samples_path in sorted((batch_out / "per_run").glob(f"{dataset}_s*/batch_features/samples.csv")):
            run_rows = [
                row
                for row in read_csv(samples_path)
                if row.get("batch_size") == "256"
            ]
            dataset_rows.extend(run_rows)
            manifest = load_manifest(samples_path)
        if manifest is None or not dataset_rows:
            raise FileNotFoundError(f"missing batch point samples for {dataset}")
        for setting in FEATURE_ORDER:
            metrics = evaluate_rows(dataset_rows, manifest, setting, "xgboost", split_seed)
            output.append(
                {
                    "figure": "Fig2",
                    "task": "BatchPoint-256",
                    "dataset": dataset,
                    "feature_setting": setting,
                    "MAPE": metrics["MAPE"],
                    "R2": metrics["R2"],
                    "MAE": metrics["MAE"],
                    "RMSE": metrics["RMSE"],
                    "P95APE": metrics["P95APE"],
                    "num_samples": len(dataset_rows),
                    "num_test_samples": max(1, len(dataset_rows) - int(0.8 * len(dataset_rows))),
                }
            )
    return output


def load_range_samples(range_out: Path) -> tuple[list[dict[str, str]], dict[str, str]]:
    rows: list[dict[str, str]] = []
    manifest: dict[str, str] | None = None
    for samples_path in sorted((range_out / "per_run").glob("*/features/samples.csv")):
        run_rows = [row for row in read_csv(samples_path) if row.get("query_type") == "range"]
        rows.extend(run_rows)
        manifest = load_manifest(samples_path)
    if manifest is None or not rows:
        raise FileNotFoundError(f"missing range samples under {range_out}")
    return rows, manifest


def load_batch_point_samples(batch_out: Path) -> tuple[list[dict[str, str]], dict[str, str]]:
    rows: list[dict[str, str]] = []
    manifest: dict[str, str] | None = None
    for samples_path in sorted((batch_out / "per_run").glob("*/batch_features/samples.csv")):
        run_rows = [row for row in read_csv(samples_path) if row.get("batch_size") == "256"]
        rows.extend(run_rows)
        manifest = load_manifest(samples_path)
    if manifest is None or not rows:
        raise FileNotFoundError(f"missing batch point samples under {batch_out}")
    return rows, manifest


def model_comparison(range_out: Path, batch_out: Path, split_seed: int) -> list[dict[str, Any]]:
    tasks = {
        "Range": load_range_samples(range_out),
        "BatchPoint-256": load_batch_point_samples(batch_out),
    }
    output = []
    for model_name in MODELS:
        for task_name, (rows, manifest) in tasks.items():
            metrics = evaluate_rows(rows, manifest, "Full", model_name, split_seed)
            output.append(
                {
                    "figure": "Fig3",
                    "model": MODEL_LABELS[model_name],
                    "task": task_name,
                    "feature_setting": "Full",
                    "MAPE": metrics["MAPE"],
                    "R2": metrics["R2"],
                    "MAE": metrics["MAE"],
                    "RMSE": metrics["RMSE"],
                    "P95APE": metrics["P95APE"],
                    "num_samples": len(rows),
                    "num_test_samples": max(1, len(rows) - int(0.8 * len(rows))),
                }
            )
    return output


def render_grouped_bar(path: Path, title: str, y_label: str, keys: list[str], columns: list[str], values: dict[tuple[str, str], float]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#4C78A8", "#F58518", "#54A24B", "#B279A2", "#E45756"]
    width = min(0.16, 0.72 / max(1, len(columns)))
    x = list(range(len(keys)))
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for idx, column in enumerate(columns):
        offsets = [item + (idx - (len(columns) - 1) / 2) * width for item in x]
        heights = [values.get((key, column), 0.0) for key in keys]
        ax.bar(offsets, heights, width=width, label=column, color=colors[idx % len(colors)], edgecolor="black", linewidth=0.45)
    ax.set_title(title)
    ax.set_ylabel(y_label)
    ax.set_xticks(x)
    ax.set_xticklabels(keys)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.legend(frameon=False, ncols=min(len(columns), 5), fontsize=8)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=220)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def metric_map(rows: list[dict[str, Any]], row_key: str, col_key: str, metric: str) -> dict[tuple[str, str], float]:
    return {
        (str(row[row_key]), str(row[col_key])): float(row[metric])
        for row in rows
    }


def write_report(
    out_dir: Path,
    fig1: list[dict[str, Any]],
    fig2: list[dict[str, Any]],
    fig3: list[dict[str, Any]],
    range_out: Path,
    batch_out: Path,
) -> None:
    def best(rows: list[dict[str, Any]], metric: str, group_key: str, group_value: str) -> dict[str, Any]:
        subset = [row for row in rows if row.get(group_key) == group_value]
        if metric == "MAPE":
            return min(subset, key=lambda row: float(row[metric]))
        return max(subset, key=lambda row: float(row[metric]))

    range_full_mape = mean([float(row["MAPE"]) for row in fig1 if row["feature_setting"] == "Full"])
    range_w_mape = mean([float(row["MAPE"]) for row in fig1 if row["feature_setting"] == "W"])
    point_full_mape = mean([float(row["MAPE"]) for row in fig2 if row["feature_setting"] == "Full"])
    point_w_mape = mean([float(row["MAPE"]) for row in fig2 if row["feature_setting"] == "W"])

    lines = [
        "# RQ2 Plot Source Tables and Illustration Report",
        "",
        "## 实验目标",
        "",
        "RQ2 关注 LSM-aware runtime representation 是否能够提升查询开销预测。本目录输出 3 组图、6 个 panel 所需的源数据，并给出对应示意图。后续可基于这些 CSV 在 Origin、Excel、Prism 或其他专业绘图软件中重绘。",
        "",
        "## 实验设置",
        "",
        "- 数据集：Syn-U Uniform, Syn-P Poisson-gap, Syn-G Skewed Gaussian, Syn-H Hotspot。",
        "- Seeds：0, 1, 2。",
        "- LevelDB 配置：write_buffer_size=1MB, max_file_size=1MB, Bloom filter 10 bits/key, block_cache=64MB, compression=false。",
        "- Layout drift：windows [7,13] 期间每 window 追加 1500 writes；post-drift 每 window 追加 300 writes。",
        "- Range 实验：每 run 120,000 records, 20 windows, 300 queries/window, point_ratio=0.5, range buckets 为 [10,100], [100,1000], [1000,10000], [10000,25000]。",
        "- Batch point 实验：每 run 120,000 records, 20 windows, 1200 point queries/window, positive:negative 约为 1:1。",
        "- Fig. 1 使用 range query，按 run 内时间切分训练/测试，并在 dataset × seed 上求平均。",
        "- Fig. 2 使用 batch point lookup，固定 batch_size=256，在每个 dataset 内合并 3 个 seed 后做 80/20 random holdout。",
        "- Fig. 3 使用 Full feature setting，对 Range 与 BatchPoint-256 分别做 pooled 80/20 random holdout。",
        "- 主指标：MAPE 与 R2。MAE、RMSE、P95APE 保留在 long-format 补充表中。",
        "",
        "## 文件说明",
        "",
        "- `fig1_range_ablation_mape.csv` / `fig1_range_ablation_r2.csv`：Fig. 1 两个 panel 的 wide-format 数据。",
        "- `fig2_batch_point_ablation_mape.csv` / `fig2_batch_point_ablation_r2.csv`：Fig. 2 两个 panel 的 wide-format 数据。",
        "- `fig3_model_comparison_mape.csv` / `fig3_model_comparison_r2.csv`：Fig. 3 两个 panel 的 wide-format 数据。",
        "- `rq2_figures_long_metrics.csv`：所有图的 long-format 指标，包含 MAE/RMSE/P95APE。",
        "- `figures/*.png` 和 `figures/*.pdf`：示意图，仅用于确认数据形态和绘图布局。",
        "",
        "## 简要结果分析",
        "",
        f"- Fig. 1 Range：Full 的平均 MAPE 为 {range_full_mape:.4f}%，W 的平均 MAPE 为 {range_w_mape:.4f}%。",
        f"- Fig. 2 BatchPoint-256：Full 的平均 MAPE 为 {point_full_mape:.4f}%，W 的平均 MAPE 为 {point_w_mape:.4f}%。",
    ]
    if range_w_mape:
        lines.append(f"- Range 中 Full 相对 W 的 MAPE 降幅约为 {(range_w_mape - range_full_mape) / range_w_mape * 100.0:.2f}%。")
    if point_w_mape:
        lines.append(f"- BatchPoint-256 中 Full 相对 W 的 MAPE 降幅约为 {(point_w_mape - point_full_mape) / point_w_mape * 100.0:.2f}%。")
    for task in ["Range", "BatchPoint-256"]:
        row = best(fig3, "MAPE", "task", task)
        lines.append(f"- Fig. 3 {task}：MAPE 最低模型为 {row['model']}，MAPE={float(row['MAPE']):.4f}%，R2={float(row['R2']):.4f}。")
    lines.extend(
        [
            "",
            "## 数据来源",
            "",
            f"- Range 输出目录：`{range_out}`。",
            f"- Batch point 输出目录：`{batch_out}`。",
            "",
            "## 绘图建议",
            "",
            "- 正式论文图建议使用 grouped bar chart，误差线可后续基于 long-format 表按 seed 或 dataset 计算。",
            "- MAPE panel 的 Y 轴越低越好；R2 panel 的 Y 轴越高越好。",
            "- Fig. 1 和 Fig. 2 的 X 轴固定为四个数据集，柱为 W/W+G/W+L/W+Q/Full。",
            "- Fig. 3 的 X 轴固定为模型，柱为 Range 和 BatchPoint-256。",
        ]
    )
    (out_dir / "RQ2图表数据与示意图说明.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare RQ2 source tables and illustrative figures.")
    parser.add_argument("--range-out", default="outputs/rq2_point_range_batch_002")
    parser.add_argument("--batch-out", default="outputs/batch_point_lookup_002")
    parser.add_argument("--out", default="outputs/rq2_plot_source_tables")
    parser.add_argument("--split-seed", type=int, default=0)
    args = parser.parse_args()

    out_dir = ensure_dir(args.out)
    figures_dir = ensure_dir(out_dir / "figures")
    range_out = Path(args.range_out)
    batch_out = Path(args.batch_out)

    fig1 = range_dataset_metrics(range_out)
    fig2 = batch_point_dataset_metrics(batch_out, args.split_seed)
    fig3 = model_comparison(range_out, batch_out, args.split_seed)
    long_rows = fig1 + fig2 + fig3
    write_csv(out_dir / "rq2_figures_long_metrics.csv", long_rows, union_columns(long_rows))

    fig1_mape = metric_map(fig1, "dataset", "feature_setting", "MAPE")
    fig1_r2 = metric_map(fig1, "dataset", "feature_setting", "R2")
    fig2_mape = metric_map(fig2, "dataset", "feature_setting", "MAPE")
    fig2_r2 = metric_map(fig2, "dataset", "feature_setting", "R2")
    fig3_mape = metric_map(fig3, "model", "task", "MAPE")
    fig3_r2 = metric_map(fig3, "model", "task", "R2")

    write_wide(out_dir / "fig1_range_ablation_mape.csv", "dataset", DATASETS, FEATURE_ORDER, fig1_mape)
    write_wide(out_dir / "fig1_range_ablation_r2.csv", "dataset", DATASETS, FEATURE_ORDER, fig1_r2)
    write_wide(out_dir / "fig2_batch_point_ablation_mape.csv", "dataset", DATASETS, FEATURE_ORDER, fig2_mape)
    write_wide(out_dir / "fig2_batch_point_ablation_r2.csv", "dataset", DATASETS, FEATURE_ORDER, fig2_r2)
    write_wide(out_dir / "fig3_model_comparison_mape.csv", "model", [MODEL_LABELS[name] for name in MODELS], ["Range", "BatchPoint-256"], fig3_mape)
    write_wide(out_dir / "fig3_model_comparison_r2.csv", "model", [MODEL_LABELS[name] for name in MODELS], ["Range", "BatchPoint-256"], fig3_r2)

    render_grouped_bar(figures_dir / "fig1a_range_ablation_mape", "Fig. 1a Range Query Feature Ablation", "MAPE (%)", DATASETS, FEATURE_ORDER, fig1_mape)
    render_grouped_bar(figures_dir / "fig1b_range_ablation_r2", "Fig. 1b Range Query Feature Ablation", "R2", DATASETS, FEATURE_ORDER, fig1_r2)
    render_grouped_bar(figures_dir / "fig2a_batch_point_ablation_mape", "Fig. 2a Batch Point Feature Ablation", "MAPE (%)", DATASETS, FEATURE_ORDER, fig2_mape)
    render_grouped_bar(figures_dir / "fig2b_batch_point_ablation_r2", "Fig. 2b Batch Point Feature Ablation", "R2", DATASETS, FEATURE_ORDER, fig2_r2)
    render_grouped_bar(figures_dir / "fig3a_model_comparison_mape", "Fig. 3a Model Comparison", "MAPE (%)", [MODEL_LABELS[name] for name in MODELS], ["Range", "BatchPoint-256"], fig3_mape)
    render_grouped_bar(figures_dir / "fig3b_model_comparison_r2", "Fig. 3b Model Comparison", "R2", [MODEL_LABELS[name] for name in MODELS], ["Range", "BatchPoint-256"], fig3_r2)
    write_report(out_dir, fig1, fig2, fig3, range_out, batch_out)
    print(f"[OK] RQ2 plot source tables written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
