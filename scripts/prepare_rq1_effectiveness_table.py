#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from pathlib import Path
from typing import Any

from run_batch_point_experiment import as_float, matrix, target
from utils.io import ensure_dir, write_csv
from utils.metrics import regression_metrics
from utils.models import make_regressor, timed_fit, timed_predict


METHODS = ["Mean", "TCM", "WO-ML", "SA-ML", "LL-Static"]
TASKS = ["Range", "BatchPoint-256"]
FEATURE_GROUPS = {
    "Mean": {"workload"},
    "TCM": {"workload", "structural_global", "structural_levelwise", "runtime"},
    "WO-ML": {"workload"},
    "SA-ML": {"workload", "structural_global", "structural_levelwise", "runtime"},
    "LL-Static": {
        "workload",
        "structural_global",
        "structural_levelwise",
        "query_conditioned_structural",
        "runtime",
    },
}
MODEL_BY_METHOD = {
    "Mean": "mean",
    "TCM": "tcm",
    "WO-ML": "xgboost",
    "SA-ML": "xgboost",
    "LL-Static": "xgboost",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def load_manifest(samples_path: Path) -> dict[str, str]:
    return json.loads(samples_path.with_name("feature_manifest.json").read_text(encoding="utf-8"))


def select_features(manifest: dict[str, str], method: str) -> list[str]:
    groups = FEATURE_GROUPS[method]
    return [name for name, group in manifest.items() if group in groups]


def split_random(rows: list[dict[str, str]], seed: int, train_ratio: float = 0.8) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    cut = int(train_ratio * len(shuffled))
    return shuffled[:cut], shuffled[cut:]


def mean(values: list[float]) -> float:
    return statistics.mean(values) if values else 0.0


def std(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def load_range_samples(range_out: Path) -> tuple[list[dict[str, str]], dict[str, str]]:
    rows: list[dict[str, str]] = []
    manifest: dict[str, str] | None = None
    for samples_path in sorted((range_out / "per_run").glob("*/features/samples.csv")):
        rows.extend(row for row in read_csv(samples_path) if row.get("query_type") == "range")
        manifest = load_manifest(samples_path)
    if manifest is None or not rows:
        raise FileNotFoundError(f"missing range samples under {range_out}")
    return rows, manifest


def load_batch_point_samples(batch_out: Path) -> tuple[list[dict[str, str]], dict[str, str]]:
    rows: list[dict[str, str]] = []
    manifest: dict[str, str] | None = None
    for samples_path in sorted((batch_out / "per_run").glob("*/batch_features/samples.csv")):
        rows.extend(row for row in read_csv(samples_path) if row.get("batch_size") == "256")
        manifest = load_manifest(samples_path)
    if manifest is None or not rows:
        raise FileNotFoundError(f"missing batch point samples under {batch_out}")
    return rows, manifest


def evaluate_task(
    task: str,
    rows: list[dict[str, str]],
    manifest: dict[str, str],
    split_seeds: list[int],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for split_seed in split_seeds:
        train, test = split_random(rows, split_seed)
        for method in METHODS:
            features = select_features(manifest, method)
            model = make_regressor(MODEL_BY_METHOD[method], features)
            train_time = timed_fit(model, matrix(train, features), target(train))
            predictions, inference_us = timed_predict(model, matrix(test, features))
            metrics = regression_metrics(target(test), predictions)
            output.append(
                {
                    "task": task,
                    "method": method,
                    "model": MODEL_BY_METHOD[method],
                    "split_seed": split_seed,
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
    return output


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    metrics = ["MAE", "RMSE", "MAPE", "P95APE", "R2"]
    output: list[dict[str, Any]] = []
    for task in TASKS:
        for method in METHODS:
            subset = [row for row in rows if row["task"] == task and row["method"] == method]
            item: dict[str, Any] = {
                "task": task,
                "method": method,
                "model": MODEL_BY_METHOD[method],
                "num_repeats": len(subset),
                "num_samples": subset[0]["num_samples"] if subset else 0,
                "num_test_samples": subset[0]["num_test_samples"] if subset else 0,
            }
            for metric in metrics:
                values = [float(row[metric]) for row in subset]
                item[f"{metric}_mean"] = mean(values)
                item[f"{metric}_std"] = std(values)
            item["training_time_s_mean"] = mean([float(row["training_time_s"]) for row in subset])
            item["avg_inference_us_mean"] = mean([float(row["avg_inference_us"]) for row in subset])
            output.append(item)
    return output


def improvement_rows(summary: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for task in TASKS:
        by_method = {row["method"]: row for row in summary if row["task"] == task}
        ll = by_method["LL-Static"]
        item: dict[str, Any] = {"task": task, "method": "LL-Static"}
        for baseline in ["Mean", "TCM", "WO-ML", "SA-ML"]:
            baseline_mape = float(by_method[baseline]["MAPE_mean"])
            ll_mape = float(ll["MAPE_mean"])
            item[f"mape_reduction_vs_{baseline}"] = (
                (baseline_mape - ll_mape) / baseline_mape * 100.0 if baseline_mape else 0.0
            )
            item[f"r2_gain_vs_{baseline}"] = float(ll["R2_mean"]) - float(by_method[baseline]["R2_mean"])
        output.append(item)
    return output


def latex_effectiveness(summary: list[dict[str, Any]]) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Overall query-cost prediction effectiveness of LSM-Learn. Lower MAE/RMSE/MAPE/P95APE and higher $R^2$ are better.}",
        r"\label{tab:rq1_effectiveness}",
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Task & Method & MAE & RMSE & MAPE(\%) & P95APE(\%) & $R^2$ \\",
        r"\midrule",
    ]
    for task in TASKS:
        rows = [row for row in summary if row["task"] == task]
        for index, row in enumerate(rows):
            task_label = task if index == 0 else ""
            lines.append(
                f"{task_label} & {row['method']} & "
                f"{float(row['MAE_mean']):.2f} & {float(row['RMSE_mean']):.2f} & "
                f"{float(row['MAPE_mean']):.2f} & {float(row['P95APE_mean']):.2f} & "
                f"{float(row['R2_mean']):.3f} \\\\"
            )
        if task != TASKS[-1]:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


def latex_improvement(improvements: list[dict[str, Any]]) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{MAPE reduction of LL-Static over baseline methods.}",
        r"\label{tab:rq1_improvement}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Task & vs. Mean & vs. TCM & vs. WO-ML & vs. SA-ML \\",
        r"\midrule",
    ]
    for row in improvements:
        lines.append(
            f"{row['task']} & "
            f"{float(row['mape_reduction_vs_Mean']):.2f}\\% & "
            f"{float(row['mape_reduction_vs_TCM']):.2f}\\% & "
            f"{float(row['mape_reduction_vs_WO-ML']):.2f}\\% & "
            f"{float(row['mape_reduction_vs_SA-ML']):.2f}\\% \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


def write_report(
    out_dir: Path,
    summary: list[dict[str, Any]],
    improvements: list[dict[str, Any]],
    range_out: Path,
    batch_out: Path,
    split_seeds: list[int],
) -> None:
    by_task_method = {(row["task"], row["method"]): row for row in summary}
    lines = [
        "# RQ1 Overall Query-Cost Prediction Effectiveness",
        "",
        "## 实验目标",
        "",
        "RQ1 回答 LSM-Learn 是否能够作为整体框架支持 LSM-tree 查询开销预测。为了避免和 RQ2 的 representation ablation 重复，本实验只做方法级 baseline comparison，并以大表呈现。",
        "",
        "## 实验设置",
        "",
        "- 数据集：Syn-U, Syn-P, Syn-G, Syn-H。",
        "- Seeds：0, 1, 2。",
        "- 评估任务：Range 与 BatchPoint-256。",
        "- 数据来源：复用四分布 LevelDB 实验 trace，但重新训练和评估 RQ1 方法级 baselines。",
        f"- Split seeds：{', '.join(str(seed) for seed in split_seeds)}，每次做 pooled 80/20 random holdout。",
        "- Range：来自 point/range mixed workload 中的 range query samples。",
        "- BatchPoint-256：将 point lookup 聚合为 batch_size=256 后预测 batch total latency。",
        "- 指标：MAE, RMSE, MAPE, P95APE, R2。",
        "",
        "## Compared Methods",
        "",
        "- Mean：训练集平均 latency 常数预测。",
        "- TCM：coarse traditional analytical cost model，只使用粗粒度 workload/layout 信息。",
        "- WO-ML：XGBoost + workload-only features。",
        "- SA-ML：XGBoost + workload/global/level-wise/runtime generic concatenation，不使用 query-conditioned structural representation。",
        "- LL-Static：XGBoost + Full LSM-Learn representation，不进行 drift-aware update。",
        "",
        "## 输出文件",
        "",
        "- `rq1_effectiveness_summary.csv`：大表主数据，按 task/method 聚合。",
        "- `rq1_effectiveness_all_runs.csv`：每个 split seed 的完整指标。",
        "- `rq1_effectiveness_improvement.csv`：LL-Static 相对 baselines 的 MAPE reduction 和 R2 gain。",
        "- `rq1_effectiveness_table.tex`：主表 LaTeX。",
        "- `rq1_improvement_table.tex`：提升比例表 LaTeX。",
        "",
        "## 简要结果分析",
        "",
    ]
    for task in TASKS:
        ll = by_task_method[(task, "LL-Static")]
        tcm = by_task_method[(task, "TCM")]
        wo = by_task_method[(task, "WO-ML")]
        lines.append(
            f"- {task}: LL-Static 的 MAPE={float(ll['MAPE_mean']):.2f}%, R2={float(ll['R2_mean']):.3f}; "
            f"TCM 的 MAPE={float(tcm['MAPE_mean']):.2f}%, WO-ML 的 MAPE={float(wo['MAPE_mean']):.2f}%."
        )
    for row in improvements:
        lines.append(
            f"- {row['task']}: LL-Static 相对 TCM 的 MAPE 降幅为 {float(row['mape_reduction_vs_TCM']):.2f}%，"
            f"相对 WO-ML 的 MAPE 降幅为 {float(row['mape_reduction_vs_WO-ML']):.2f}%。"
        )
    lines.extend(
        [
            "",
            "## LaTeX: Main Table",
            "",
            "```latex",
            latex_effectiveness(summary),
            "```",
            "",
            "## LaTeX: Improvement Table",
            "",
            "```latex",
            latex_improvement(improvements),
            "```",
            "",
            "## 数据来源",
            "",
            f"- Range 输出目录：`{range_out}`。",
            f"- Batch point 输出目录：`{batch_out}`。",
        ]
    )
    (out_dir / "RQ1整体预测效果表.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "rq1_effectiveness_table.tex").write_text(latex_effectiveness(summary) + "\n", encoding="utf-8")
    (out_dir / "rq1_improvement_table.tex").write_text(latex_improvement(improvements) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare RQ1 effectiveness tables.")
    parser.add_argument("--range-out", default="outputs/rq2_point_range_batch_002")
    parser.add_argument("--batch-out", default="outputs/batch_point_lookup_002")
    parser.add_argument("--out", default="outputs/rq1_effectiveness_table_001")
    parser.add_argument("--split-seeds", default="0,1,2,3,4")
    args = parser.parse_args()

    range_out = Path(args.range_out)
    batch_out = Path(args.batch_out)
    out_dir = ensure_dir(args.out)
    split_seeds = [int(item.strip()) for item in args.split_seeds.split(",") if item.strip()]

    range_rows, range_manifest = load_range_samples(range_out)
    batch_rows, batch_manifest = load_batch_point_samples(batch_out)
    all_runs = []
    all_runs.extend(evaluate_task("Range", range_rows, range_manifest, split_seeds))
    all_runs.extend(evaluate_task("BatchPoint-256", batch_rows, batch_manifest, split_seeds))
    summary = summarize(all_runs)
    improvements = improvement_rows(summary)

    write_csv(out_dir / "rq1_effectiveness_all_runs.csv", all_runs, list(all_runs[0].keys()))
    write_csv(out_dir / "rq1_effectiveness_summary.csv", summary, list(summary[0].keys()))
    write_csv(out_dir / "rq1_effectiveness_improvement.csv", improvements, list(improvements[0].keys()))
    write_report(out_dir, summary, improvements, range_out, batch_out, split_seeds)
    print(f"[OK] RQ1 effectiveness tables written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
