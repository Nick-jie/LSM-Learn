#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path


COLORS = {
    "point": "#4C78A8",
    "range": "#F58518",
    "W": "#9CA3AF",
    "W+Q": "#54A24B",
    "Full": "#E45756",
}

SETTINGS = ["W", "W+G", "W+L", "W+Q", "Full"]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def f(row: dict[str, str], key: str) -> float:
    return float(row.get(key, 0.0) or 0.0)


def setup_matplotlib():
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "legend.fontsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.8,
            "figure.dpi": 300,
        }
    )
    return plt


def save(fig, out_base: Path) -> None:
    fig.tight_layout()
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight")


def plot_feature_ablation(summary: list[dict[str, str]], out_dir: Path) -> None:
    plt = setup_matplotlib()
    fig, ax = plt.subplots(figsize=(3.35, 2.25))
    x = list(range(len(SETTINGS)))
    width = 0.34
    for offset, query_type in [(-width / 2, "point"), (width / 2, "range")]:
        rows = {
            row["feature_setting"]: row
            for row in summary
            if row["query_type"] == query_type
        }
        means = [f(rows[setting], "MAPE_mean") for setting in SETTINGS]
        errs = [f(rows[setting], "MAPE_se") for setting in SETTINGS]
        ax.bar(
            [i + offset for i in x],
            means,
            width,
            yerr=errs,
            label=query_type.capitalize(),
            color=COLORS[query_type],
            edgecolor="black",
            linewidth=0.5,
            capsize=2,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(["W", "W+G", "W+L", "W+Q", "Full"])
    ax.set_ylabel("MAPE (%)")
    ax.set_xlabel("Feature setting")
    ax.legend(frameon=False, ncols=2)
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.6)
    ax.set_axisbelow(True)
    save(fig, out_dir / "rq2_feature_ablation_point_range")
    plt.close(fig)


def plot_dataset_ablation(rows: list[dict[str, str]], out_dir: Path) -> None:
    plt = setup_matplotlib()
    datasets = ["Syn-U", "Syn-P", "Syn-G", "Syn-H"]
    settings = ["W", "W+Q", "Full"]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.35), sharey=True)
    width = 0.24
    for ax, query_type in zip(axes, ["point", "range"]):
        for j, setting in enumerate(settings):
            lookup = {
                row["dataset"]: row
                for row in rows
                if row["query_type"] == query_type and row["feature_setting"] == setting
            }
            xs = [i + (j - 1) * width for i in range(len(datasets))]
            means = [f(lookup[dataset], "MAPE_mean") for dataset in datasets]
            errs = [f(lookup[dataset], "MAPE_se") for dataset in datasets]
            ax.bar(
                xs,
                means,
                width,
                yerr=errs,
                label=setting,
                color=COLORS[setting],
                edgecolor="black",
                linewidth=0.5,
                capsize=2,
            )
        ax.set_title(query_type.capitalize())
        ax.set_xticks(range(len(datasets)))
        ax.set_xticklabels(datasets)
        ax.set_xlabel("Dataset")
        ax.grid(axis="y", color="#E5E7EB", linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("MAPE (%)")
    axes[1].legend(frameon=False, ncols=3, loc="upper right")
    save(fig, out_dir / "rq2_dataset_ablation")
    plt.close(fig)


def pretty_feature(name: str) -> str:
    return (
        name.replace("feature_", "")
        .replace("candidate_sstables", "cand_sst")
        .replace("estimated_iterator", "est_iter")
        .replace("range_overlap_sstables", "range_overlap")
        .replace("merge_fan_in", "fan_in")
    )


def plot_feature_importance(rows: list[dict[str, str]], out_dir: Path) -> None:
    plt = setup_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8))
    for ax, query_type in zip(axes, ["point", "range"]):
        subset = [row for row in rows if row["query_type"] == query_type]
        top = sorted(subset, key=lambda row: f(row, "importance_mean"), reverse=True)[:10]
        top = list(reversed(top))
        labels = [pretty_feature(row["feature"]) for row in top]
        values = [f(row, "importance_mean") for row in top]
        ax.barh(labels, values, color=COLORS[query_type], edgecolor="black", linewidth=0.5)
        ax.set_title(query_type.capitalize())
        ax.set_xlabel("XGBoost importance")
        ax.grid(axis="x", color="#E5E7EB", linewidth=0.6)
        ax.set_axisbelow(True)
    save(fig, out_dir / "rq2_feature_importance")
    plt.close(fig)


def plot_error_cdf(rows: list[dict[str, str]], out_dir: Path) -> None:
    plt = setup_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.35), sharey=True)
    for ax, query_type in zip(axes, ["point", "range"]):
        for setting in ["W", "W+Q", "Full"]:
            subset = [
                row
                for row in rows
                if row["query_type"] == query_type and row["feature_setting"] == setting
            ]
            # Average CDF curves across datasets/seeds by percentile index.
            by_cdf: dict[float, list[float]] = {}
            for row in subset:
                by_cdf.setdefault(f(row, "cdf"), []).append(f(row, "ape_percent"))
            xs = [sum(values) / len(values) for _, values in sorted(by_cdf.items())]
            ys = [cdf for cdf, _ in sorted(by_cdf.items())]
            ax.plot(xs, ys, label=setting, linewidth=1.4, color=COLORS[setting])
        ax.set_title(query_type.capitalize())
        ax.set_xlabel("Absolute percentage error (%)")
        ax.grid(color="#E5E7EB", linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("CDF")
    axes[1].legend(frameon=False, loc="lower right")
    save(fig, out_dir / "rq2_error_cdf")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot RQ2 batch figures.")
    parser.add_argument("--summary", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    summary_dir = Path(args.summary)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_feature_ablation(read_csv(summary_dir / "rq2_ablation_summary.csv"), out_dir)
    plot_dataset_ablation(read_csv(summary_dir / "rq2_dataset_summary.csv"), out_dir)
    plot_feature_importance(read_csv(summary_dir / "rq2_feature_importance_summary.csv"), out_dir)
    plot_error_cdf(read_csv(summary_dir / "rq2_error_cdf.csv"), out_dir)
    print(f"[OK] RQ2 figures written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
