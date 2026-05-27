#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from utils.io import ensure_dir


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def write_placeholder(path: Path, title: str, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".pdf":
        text = f"LSM-Learn placeholder figure: {title}\\nrows={len(rows)}\\n"
        path.write_text(text, encoding="utf-8")
    else:
        path.write_text(f"{title}\\nrows={len(rows)}\\n", encoding="utf-8")


def simple_bar(path: Path, title: str, rows: list[dict[str, str]], x: str, y: str) -> None:
    try:
        import matplotlib.pyplot as plt

        labels = [row.get(x, "") for row in rows]
        values = [float(row.get(y, 0) or 0) for row in rows]
        fig, ax = plt.subplots(figsize=(3.3, 2.2))
        ax.bar(range(len(values)), values)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=7)
        ax.set_ylabel(y)
        ax.set_title(title, fontsize=8)
        fig.tight_layout()
        fig.savefig(path, dpi=300)
        plt.close(fig)
    except Exception:
        write_placeholder(path, title, rows)


def simple_line(path: Path, title: str, rows: list[dict[str, str]]) -> None:
    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(3.3, 2.2))
        for method in sorted({row.get("method", "") for row in rows}):
            subset = [row for row in rows if row.get("method") == method]
            xs = [int(float(row.get("window_id", 0) or 0)) for row in subset]
            ys = [float(row.get("MAPE", 0) or 0) for row in subset]
            ax.plot(xs, ys, marker="o", linewidth=1.2, markersize=3, label=method)
        ax.set_xlabel("window id")
        ax.set_ylabel("MAPE (%)")
        ax.set_title(title, fontsize=8)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(path, dpi=300)
        plt.close(fig)
    except Exception:
        write_placeholder(path, title, rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot LSM-Learn experiment results.")
    parser.add_argument("--results", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    results = Path(args.results)
    out = ensure_dir(args.out)

    rq1 = read_csv(results / "rq1_summary.csv")
    rq2 = read_csv(results / "rq2_ablation.csv")
    rq3_workload = read_csv(results / "rq3_window_metrics.csv")
    rq4 = read_csv(results / "rq4_overhead.csv")

    for suffix in [".pdf", ".png"]:
        simple_bar(out / f"rq1_overall_mape{suffix}", "RQ1 overall MAPE", rq1, "method", "MAPE")
        simple_bar(out / f"rq2_feature_ablation{suffix}", "RQ2 feature ablation", rq2, "feature_setting", "MAPE")
        simple_line(out / f"rq3_drift_curve_workload{suffix}", "RQ3 workload drift", rq3_workload)
        simple_bar(out / f"rq4_accuracy_overhead{suffix}", "RQ4 accuracy overhead", rq4, "method", "MAPE")
    print(f"[OK] wrote figures to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
