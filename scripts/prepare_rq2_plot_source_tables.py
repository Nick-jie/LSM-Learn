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


def std(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def se(values: list[float]) -> float:
    return std(values) / (len(values) ** 0.5) if values else 0.0


def summarize_metric(values: list[float]) -> dict[str, float]:
    return {
        "mean": mean(values),
        "std": std(values),
        "se": se(values),
    }


def write_errorbar_wide(
    path: Path,
    key_name: str,
    keys: list[str],
    columns: list[str],
    stats: dict[tuple[str, str], dict[str, float]],
) -> None:
    rows = []
    output_columns = [key_name]
    for column in columns:
        output_columns.extend([f"{column}_mean", f"{column}_std", f"{column}_se"])
    for key in keys:
        row: dict[str, Any] = {key_name: key}
        for column in columns:
            item = stats.get((key, column), {})
            row[f"{column}_mean"] = item.get("mean", "")
            row[f"{column}_std"] = item.get("std", "")
            row[f"{column}_se"] = item.get("se", "")
        rows.append(row)
    write_csv(path, rows, output_columns)


def union_columns(rows: list[dict[str, Any]]) -> list[str]:
    preferred = [
        "figure",
        "task",
        "dataset",
        "model",
        "feature_setting",
        "MAPE",
        "MAPE_std",
        "MAPE_se",
        "R2",
        "R2_std",
        "R2_se",
        "MAE",
        "MAE_std",
        "MAE_se",
        "RMSE",
        "RMSE_std",
        "RMSE_se",
        "P95APE",
        "P95APE_std",
        "P95APE_se",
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
                    "num_runs": len(subset),
                }
            )
            for metric in ["MAPE", "R2", "MAE", "RMSE", "P95APE"]:
                stats = summarize_metric([as_float(row[metric]) for row in subset])
                output[-1][metric] = stats["mean"]
                output[-1][f"{metric}_std"] = stats["std"]
                output[-1][f"{metric}_se"] = stats["se"]
    return output


def batch_point_dataset_metrics(batch_out: Path, split_seeds: list[int]) -> list[dict[str, Any]]:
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
            repeats = [
                evaluate_rows(dataset_rows, manifest, setting, "xgboost", split_seed)
                for split_seed in split_seeds
            ]
            row: dict[str, Any] = {
                "figure": "Fig2",
                "task": "BatchPoint-256",
                "dataset": dataset,
                "feature_setting": setting,
                "num_repeats": len(repeats),
                "num_samples": len(dataset_rows),
                "num_test_samples": max(1, len(dataset_rows) - int(0.8 * len(dataset_rows))),
            }
            for metric in ["MAPE", "R2", "MAE", "RMSE", "P95APE"]:
                stats = summarize_metric([float(item[metric]) for item in repeats])
                row[metric] = stats["mean"]
                row[f"{metric}_std"] = stats["std"]
                row[f"{metric}_se"] = stats["se"]
            output.append(row)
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


def model_comparison(range_out: Path, batch_out: Path, split_seeds: list[int]) -> list[dict[str, Any]]:
    tasks = {
        "Range": load_range_samples(range_out),
        "BatchPoint-256": load_batch_point_samples(batch_out),
    }
    output = []
    for model_name in MODELS:
        for task_name, (rows, manifest) in tasks.items():
            repeats = [
                evaluate_rows(rows, manifest, "Full", model_name, split_seed)
                for split_seed in split_seeds
            ]
            row: dict[str, Any] = {
                "figure": "Fig3",
                "model": MODEL_LABELS[model_name],
                "task": task_name,
                "feature_setting": "Full",
                "num_repeats": len(repeats),
                "num_samples": len(rows),
                "num_test_samples": max(1, len(rows) - int(0.8 * len(rows))),
            }
            for metric in ["MAPE", "R2", "MAE", "RMSE", "P95APE"]:
                stats = summarize_metric([float(item[metric]) for item in repeats])
                row[metric] = stats["mean"]
                row[f"{metric}_std"] = stats["std"]
                row[f"{metric}_se"] = stats["se"]
            output.append(row)
    return output


def render_grouped_bar(
    path: Path,
    title: str,
    y_label: str,
    keys: list[str],
    columns: list[str],
    values: dict[tuple[str, str], float],
    errors: dict[tuple[str, str], float] | None = None,
) -> None:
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
        yerr = [errors.get((key, column), 0.0) for key in keys] if errors else None
        ax.bar(
            offsets,
            heights,
            yerr=yerr,
            capsize=2.5 if errors else 0.0,
            error_kw={"elinewidth": 0.8, "capthick": 0.8},
            width=width,
            label=column,
            color=colors[idx % len(colors)],
            edgecolor="black",
            linewidth=0.45,
        )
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


def metric_stats_map(rows: list[dict[str, Any]], row_key: str, col_key: str, metric: str) -> dict[tuple[str, str], dict[str, float]]:
    return {
        (str(row[row_key]), str(row[col_key])): {
            "mean": float(row[metric]),
            "std": float(row.get(f"{metric}_std", 0.0)),
            "se": float(row.get(f"{metric}_se", 0.0)),
        }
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
        "- `*_errorbar.csv`：每个 panel 的 mean/std/se 宽表，可直接用于绘制误差棒。",
        "- `*_std.csv` / `*_se.csv`：每个 panel 的独立 STD/SE 宽表。",
        "- `rq2_figures_long_metrics.csv`：所有图的 long-format 指标，包含 MAE/RMSE/P95APE 及其 std/se。",
        "- `figures/*.png` 和 `figures/*.pdf`：带 SE 误差棒的示意图，仅用于确认数据形态和绘图布局。",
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
            "- 正式论文图建议使用 grouped bar chart，误差线推荐使用 mean ± SE；如希望展示跨 seed/split 波动，可使用 mean ± STD。",
            "- Fig. 1 的误差来自 3 个 dataset-specific seeds；Fig. 2 和 Fig. 3 的误差来自多个 pooled random holdout split。",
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
    parser.add_argument("--split-seeds", default="0,1,2,3,4")
    args = parser.parse_args()

    out_dir = ensure_dir(args.out)
    figures_dir = ensure_dir(out_dir / "figures")
    range_out = Path(args.range_out)
    batch_out = Path(args.batch_out)
    split_seeds = [int(item.strip()) for item in args.split_seeds.split(",") if item.strip()]

    fig1 = range_dataset_metrics(range_out)
    fig2 = batch_point_dataset_metrics(batch_out, split_seeds)
    fig3 = model_comparison(range_out, batch_out, split_seeds)
    long_rows = fig1 + fig2 + fig3
    write_csv(out_dir / "rq2_figures_long_metrics.csv", long_rows, union_columns(long_rows))

    fig1_mape = metric_map(fig1, "dataset", "feature_setting", "MAPE")
    fig1_r2 = metric_map(fig1, "dataset", "feature_setting", "R2")
    fig2_mape = metric_map(fig2, "dataset", "feature_setting", "MAPE")
    fig2_r2 = metric_map(fig2, "dataset", "feature_setting", "R2")
    fig3_mape = metric_map(fig3, "model", "task", "MAPE")
    fig3_r2 = metric_map(fig3, "model", "task", "R2")
    fig1_mape_stats = metric_stats_map(fig1, "dataset", "feature_setting", "MAPE")
    fig1_r2_stats = metric_stats_map(fig1, "dataset", "feature_setting", "R2")
    fig2_mape_stats = metric_stats_map(fig2, "dataset", "feature_setting", "MAPE")
    fig2_r2_stats = metric_stats_map(fig2, "dataset", "feature_setting", "R2")
    fig3_mape_stats = metric_stats_map(fig3, "model", "task", "MAPE")
    fig3_r2_stats = metric_stats_map(fig3, "model", "task", "R2")

    write_wide(out_dir / "fig1_range_ablation_mape.csv", "dataset", DATASETS, FEATURE_ORDER, fig1_mape)
    write_wide(out_dir / "fig1_range_ablation_r2.csv", "dataset", DATASETS, FEATURE_ORDER, fig1_r2)
    write_wide(out_dir / "fig2_batch_point_ablation_mape.csv", "dataset", DATASETS, FEATURE_ORDER, fig2_mape)
    write_wide(out_dir / "fig2_batch_point_ablation_r2.csv", "dataset", DATASETS, FEATURE_ORDER, fig2_r2)
    write_wide(out_dir / "fig3_model_comparison_mape.csv", "model", [MODEL_LABELS[name] for name in MODELS], ["Range", "BatchPoint-256"], fig3_mape)
    write_wide(out_dir / "fig3_model_comparison_r2.csv", "model", [MODEL_LABELS[name] for name in MODELS], ["Range", "BatchPoint-256"], fig3_r2)
    write_errorbar_wide(out_dir / "fig1_range_ablation_mape_errorbar.csv", "dataset", DATASETS, FEATURE_ORDER, fig1_mape_stats)
    write_errorbar_wide(out_dir / "fig1_range_ablation_r2_errorbar.csv", "dataset", DATASETS, FEATURE_ORDER, fig1_r2_stats)
    write_errorbar_wide(out_dir / "fig2_batch_point_ablation_mape_errorbar.csv", "dataset", DATASETS, FEATURE_ORDER, fig2_mape_stats)
    write_errorbar_wide(out_dir / "fig2_batch_point_ablation_r2_errorbar.csv", "dataset", DATASETS, FEATURE_ORDER, fig2_r2_stats)
    write_errorbar_wide(out_dir / "fig3_model_comparison_mape_errorbar.csv", "model", [MODEL_LABELS[name] for name in MODELS], ["Range", "BatchPoint-256"], fig3_mape_stats)
    write_errorbar_wide(out_dir / "fig3_model_comparison_r2_errorbar.csv", "model", [MODEL_LABELS[name] for name in MODELS], ["Range", "BatchPoint-256"], fig3_r2_stats)
    for filename, key_name, keys, columns, stats in [
        ("fig1_range_ablation_mape", "dataset", DATASETS, FEATURE_ORDER, fig1_mape_stats),
        ("fig1_range_ablation_r2", "dataset", DATASETS, FEATURE_ORDER, fig1_r2_stats),
        ("fig2_batch_point_ablation_mape", "dataset", DATASETS, FEATURE_ORDER, fig2_mape_stats),
        ("fig2_batch_point_ablation_r2", "dataset", DATASETS, FEATURE_ORDER, fig2_r2_stats),
        ("fig3_model_comparison_mape", "model", [MODEL_LABELS[name] for name in MODELS], ["Range", "BatchPoint-256"], fig3_mape_stats),
        ("fig3_model_comparison_r2", "model", [MODEL_LABELS[name] for name in MODELS], ["Range", "BatchPoint-256"], fig3_r2_stats),
    ]:
        write_wide(
            out_dir / f"{filename}_std.csv",
            key_name,
            keys,
            columns,
            {(row, column): item["std"] for (row, column), item in stats.items()},
        )
        write_wide(
            out_dir / f"{filename}_se.csv",
            key_name,
            keys,
            columns,
            {(row, column): item["se"] for (row, column), item in stats.items()},
        )

    render_grouped_bar(figures_dir / "fig1a_range_ablation_mape", "Fig. 1a Range Query Feature Ablation", "MAPE (%)", DATASETS, FEATURE_ORDER, fig1_mape, {(key, col): item["se"] for (key, col), item in fig1_mape_stats.items()})
    render_grouped_bar(figures_dir / "fig1b_range_ablation_r2", "Fig. 1b Range Query Feature Ablation", "R2", DATASETS, FEATURE_ORDER, fig1_r2, {(key, col): item["se"] for (key, col), item in fig1_r2_stats.items()})
    render_grouped_bar(figures_dir / "fig2a_batch_point_ablation_mape", "Fig. 2a Batch Point Feature Ablation", "MAPE (%)", DATASETS, FEATURE_ORDER, fig2_mape, {(key, col): item["se"] for (key, col), item in fig2_mape_stats.items()})
    render_grouped_bar(figures_dir / "fig2b_batch_point_ablation_r2", "Fig. 2b Batch Point Feature Ablation", "R2", DATASETS, FEATURE_ORDER, fig2_r2, {(key, col): item["se"] for (key, col), item in fig2_r2_stats.items()})
    render_grouped_bar(figures_dir / "fig3a_model_comparison_mape", "Fig. 3a Model Comparison", "MAPE (%)", [MODEL_LABELS[name] for name in MODELS], ["Range", "BatchPoint-256"], fig3_mape, {(key, col): item["se"] for (key, col), item in fig3_mape_stats.items()})
    render_grouped_bar(figures_dir / "fig3b_model_comparison_r2", "Fig. 3b Model Comparison", "R2", [MODEL_LABELS[name] for name in MODELS], ["Range", "BatchPoint-256"], fig3_r2, {(key, col): item["se"] for (key, col), item in fig3_r2_stats.items()})
    write_report(out_dir, fig1, fig2, fig3, range_out, batch_out)
    print(f"[OK] RQ2 plot source tables written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
