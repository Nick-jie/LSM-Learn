#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from utils.config import dump_config, load_config
from utils.io import ensure_dir, write_json
from utils.logging import RunLogger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the LSM-Learn experiment pipeline.")
    parser.add_argument("--config", default="configs/run_default.yaml")
    parser.add_argument("--out", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-dataset", action="store_true")
    parser.add_argument("--skip-bench", action="store_true")
    parser.add_argument("--skip-features", action="store_true")
    parser.add_argument("--only", choices=["rq1", "rq2", "rq3", "rq4"], default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    print("[OK] config loaded")

    out_dir = ensure_dir(args.out or config.get("output_dir", "outputs/run_001"))
    logger = RunLogger(out_dir / "run.log")
    logger.info("[OK] output directory created")

    dump_config(config, out_dir / "config.yaml")
    metadata = {
        "run_id": config.get("run_id", out_dir.name),
        "seed": config.get("seed", 0),
        "config_path": str(Path(args.config)),
        "dry_run": bool(args.dry_run),
        "pipeline": {
            "skip_dataset": args.skip_dataset,
            "skip_bench": args.skip_bench,
            "skip_features": args.skip_features,
            "only": args.only,
        },
    }
    write_json(out_dir / "metadata.json", metadata)

    if args.dry_run:
        logger.info("[OK] dry run finished")
        return 0

    dataset_cfg = Path("configs/datasets.yaml")
    if not args.skip_dataset:
        subprocess.check_call([sys.executable, "scripts/gen_datasets.py", "--config", str(dataset_cfg), "--out", "data"])
    subprocess.check_call(["cmake", "-S", ".", "-B", "build", "-DLEVELDB_BUILD_TESTS=OFF", "-DLEVELDB_BUILD_BENCHMARKS=ON"])
    subprocess.check_call(["cmake", "--build", "build", "--target", "lsm_bench"])
    if not args.skip_bench:
        subprocess.check_call(["build/lsm_bench", "--config", args.config, "--out", str(out_dir)])
    if not args.skip_features:
        subprocess.check_call(
            [
                sys.executable,
                "scripts/build_features.py",
                "--trace",
                str(out_dir / "raw/query_trace.csv"),
                "--state",
                str(out_dir / "raw/state_snapshots.csv"),
                "--out",
                str(out_dir / "features"),
            ]
        )
    results = ensure_dir(out_dir / "results")
    samples = out_dir / "features/samples.csv"
    if args.only in {None, "rq1"}:
        subprocess.check_call([sys.executable, "scripts/train_eval.py", "--config", "configs/experiments/rq1.yaml", "--samples", str(samples), "--out", str(results / "rq1_summary.csv")])
    if args.only in {None, "rq2"}:
        subprocess.check_call([sys.executable, "scripts/train_eval.py", "--config", "configs/experiments/rq2.yaml", "--samples", str(samples), "--out", str(results / "rq2_ablation.csv")])
    if args.only in {None, "rq3"}:
        subprocess.check_call([sys.executable, "scripts/online_replay.py", "--config", "configs/experiments/rq3.yaml", "--samples", str(samples), "--out", str(results / "rq3_window_metrics.csv")])
    if args.only in {None, "rq4"}:
        subprocess.check_call([sys.executable, "scripts/online_replay.py", "--config", "configs/experiments/rq4.yaml", "--samples", str(samples), "--out", str(results / "rq4_overhead.csv")])
    subprocess.check_call([sys.executable, "scripts/plot_results.py", "--results", str(results), "--out", str(out_dir / "figures")])
    logger.info("[OK] pipeline finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
