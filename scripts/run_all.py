#!/usr/bin/env python3
from __future__ import annotations

import argparse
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

    logger.info("Full pipeline execution will be implemented by later milestones.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
