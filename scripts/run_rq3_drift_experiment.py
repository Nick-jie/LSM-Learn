#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import statistics
import subprocess
import sys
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


def bench_config(
    dataset: str,
    scenario: str,
    seed: int,
    out_dir: Path,
    queries_per_window: int,
) -> dict[str, Any]:
    layout_drift = scenario in {"layout", "mixed"}
    workload_drift = scenario in {"workload", "mixed"}
    return {
        "run_id": f"rq3_{scenario}_{dataset}_s{seed}",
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
            "name": f"rq3_{scenario}_drift",
            "num_windows": 20,
            "queries_per_window": queries_per_window,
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
            "hotspot_shift": {
                "enabled": workload_drift,
                "pre_drift_percent": [0, 20],
                "drift_percent": [60, 90],
                "post_drift_percent": [60, 90],
            },
            "write_burst": {
                "enabled": layout_drift,
                "pre_drift": 0,
                "drift": 1500 if layout_drift else 0,
                "post_drift": 300 if layout_drift else 0,
                "value_size_bytes": 256,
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


def write_figures(out_dir: Path, curve_rows: list[dict[str, Any]]) -> None:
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
    except Exception:
        for scenario in SCENARIOS:
            (figures / f"rq3_drift_curve_{scenario}.pdf").write_text(
                f"RQ3 {scenario} drift placeholder\n", encoding="utf-8"
            )


def write_report(
    out_dir: Path,
    summary: list[dict[str, Any]],
    curve_rows: list[dict[str, Any]],
    datasets: list[str],
    seeds: list[int],
    queries_per_window: int,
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
        f"- 每个 run：20 windows，{queries_per_window} queries/window，point:range=1:1。",
        "- 初始训练窗口：1-4；评估窗口从 5 开始；drift phase 为 windows 7-13。",
        "- Workload drift：查询热点从 key-space 低位段 [0%,20%] 移到高位段 [60%,90%]。",
        "- Layout drift：drift phase 每 window 追加 1500 writes，post-drift 每 window 追加 300 writes。",
        "- Mixed drift：同时启用 hotspot shift 和 write burst。",
        "- 对比方法：LL-Static, LL-Periodic, LL-Always, LL-Full。",
        "",
        "## 输出文件",
        "",
        "- `summary/rq3_window_metrics_all.csv`：所有 run 的 window-level replay 明细。",
        "- `summary/rq3_window_curve.csv`：按 scenario/method/window 聚合的曲线数据。",
        "- `summary/rq3_lifecycle_per_run.csv`：每个 dataset/seed/scenario/method 的 lifecycle 指标。",
        "- `summary/rq3_lifecycle_summary.csv`：跨 dataset/seed 聚合后的主表数据。",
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
                        bench_config(dataset, scenario, seed, run_out, args.queries_per_window),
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

    write_csv(summary_dir / "rq3_window_metrics_all.csv", all_windows, list(all_windows[0].keys()))
    write_csv(summary_dir / "rq3_window_curve.csv", curve_rows, list(curve_rows[0].keys()))
    write_csv(summary_dir / "rq3_lifecycle_per_run.csv", per_run, list(per_run[0].keys()))
    write_csv(
        summary_dir / "rq3_lifecycle_summary.csv",
        lifecycle_summary,
        list(lifecycle_summary[0].keys()),
    )
    write_json(
        out_dir / "metadata.json",
        {
            "datasets": datasets,
            "scenarios": scenarios,
            "seeds": seeds,
            "queries_per_window": args.queries_per_window,
            "methods": METHODS,
        },
    )
    write_figures(out_dir, curve_rows)
    write_report(out_dir, lifecycle_summary, curve_rows, datasets, seeds, args.queries_per_window)
    print(f"[OK] RQ3 drift lifecycle data written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
