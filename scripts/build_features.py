#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

from utils.io import ensure_dir, write_csv, write_json


DIAGNOSTIC_COLUMNS = {
    "latency_us",
    "logical_cost",
    "actual_iterator_count",
    "iterator_next_count",
    "scanned_entries",
    "bytes_read",
}


FEATURE_GROUPS = {
    "feature_query_type": "workload",
    "feature_point_lookup_positive": "workload",
    "feature_point_lookup_negative": "workload",
    "feature_range_len": "workload",
    "feature_normalized_key_start": "workload",
    "feature_recent_query_frequency": "workload",
    "feature_read_write_ratio": "workload",
    "feature_num_levels": "structural_global",
    "feature_num_files_total": "structural_global",
    "feature_bytes_total": "structural_global",
    "feature_num_files_L0": "structural_levelwise",
    "feature_num_files_L1": "structural_levelwise",
    "feature_num_files_L2": "structural_levelwise",
    "feature_num_files_L3": "structural_levelwise",
    "feature_num_files_L4": "structural_levelwise",
    "feature_num_files_L5": "structural_levelwise",
    "feature_num_files_L6": "structural_levelwise",
    "feature_bytes_L0": "structural_levelwise",
    "feature_bytes_L1": "structural_levelwise",
    "feature_bytes_L2": "structural_levelwise",
    "feature_bytes_L3": "structural_levelwise",
    "feature_bytes_L4": "structural_levelwise",
    "feature_bytes_L5": "structural_levelwise",
    "feature_bytes_L6": "structural_levelwise",
    "feature_candidate_sstables_total": "query_conditioned_structural",
    "feature_candidate_sstables_L0": "query_conditioned_structural",
    "feature_candidate_sstables_L1": "query_conditioned_structural",
    "feature_candidate_sstables_L2": "query_conditioned_structural",
    "feature_candidate_sstables_L3": "query_conditioned_structural",
    "feature_candidate_sstables_L4": "query_conditioned_structural",
    "feature_candidate_sstables_L5": "query_conditioned_structural",
    "feature_candidate_sstables_L6": "query_conditioned_structural",
    "feature_candidate_bytes": "query_conditioned_structural",
    "feature_range_overlap_sstables": "query_conditioned_structural",
    "feature_estimated_iterator_count": "query_conditioned_structural",
    "feature_estimated_iterator_merge_fan_in": "query_conditioned_structural",
    "feature_l0_overlap_degree": "query_conditioned_structural",
    "feature_compaction_backlog": "runtime",
    "feature_pending_compaction_bytes": "runtime",
    "feature_recent_write_rate": "runtime",
    "feature_recent_read_rate": "runtime",
    "feature_compaction_activity": "runtime",
}


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def number(value: Any, default: float = 0.0) -> float:
    try:
        if value in {None, "", "NA"}:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def split_labels(rows: list[dict[str, Any]], mode: str, seed: int) -> list[str]:
    n = len(rows)
    labels = ["test"] * n
    order = list(range(n))
    if mode == "random":
        random.Random(seed).shuffle(order)
    train_end = int(0.6 * n)
    valid_end = int(0.8 * n)
    for rank, index in enumerate(order):
        labels[index] = "train" if rank < train_end else "valid" if rank < valid_end else "test"
    return labels


def main() -> int:
    parser = argparse.ArgumentParser(description="Build ML samples from raw LSM traces.")
    parser.add_argument("--trace", required=True)
    parser.add_argument("--state", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--split-mode", choices=["time", "random"], default="time")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    traces = read_csv(args.trace)
    states = {row["window_id"]: row for row in read_csv(args.state)}
    out_dir = ensure_dir(args.out)
    labels = split_labels(traces, args.split_mode, args.seed)

    max_key = max((number(row.get("key_start")) for row in traces), default=1.0) or 1.0
    rows: list[dict[str, Any]] = []
    for idx, trace in enumerate(traces):
        state = states.get(trace.get("window_id"), {})
        bytes_total = sum(number(state.get(f"bytes_L{i}")) for i in range(7))
        reads = number(state.get("recent_read_rate"))
        writes = number(state.get("recent_write_rate"))
        features = {
            "feature_query_type": 1.0 if trace.get("query_type") == "range" else 0.0,
            "feature_point_lookup_positive": 1.0
            if trace.get("point_lookup_kind") == "positive"
            else 0.0,
            "feature_point_lookup_negative": 1.0
            if trace.get("point_lookup_kind") == "negative"
            else 0.0,
            "feature_range_len": number(trace.get("range_len")),
            "feature_normalized_key_start": number(trace.get("key_start")) / max_key,
            "feature_recent_query_frequency": reads,
            "feature_read_write_ratio": reads / max(1.0, reads + writes),
            "feature_num_levels": number(state.get("num_levels")),
            "feature_num_files_total": number(state.get("num_files_total")),
            "feature_bytes_total": bytes_total,
            "feature_candidate_sstables_total": number(trace.get("candidate_sstables")),
            "feature_candidate_bytes": number(trace.get("candidate_bytes")),
            "feature_range_overlap_sstables": number(trace.get("range_overlap_sstables")),
            "feature_estimated_iterator_count": number(trace.get("estimated_iterator_count")),
            "feature_estimated_iterator_merge_fan_in": number(trace.get("iterator_merge_fan_in")),
            "feature_l0_overlap_degree": number(state.get("l0_overlap_degree")),
            "feature_compaction_backlog": number(state.get("compaction_backlog")),
            "feature_pending_compaction_bytes": number(state.get("pending_compaction_bytes")),
            "feature_recent_write_rate": writes,
            "feature_recent_read_rate": reads,
            "feature_compaction_activity": number(state.get("compaction_activity")),
        }
        for level in range(7):
            features[f"feature_num_files_L{level}"] = number(state.get(f"num_files_L{level}"))
            features[f"feature_bytes_L{level}"] = number(state.get(f"bytes_L{level}"))
            features[f"feature_candidate_sstables_L{level}"] = number(
                trace.get(f"candidate_sstables_L{level}")
            )

        latency = number(trace.get("latency_us"))
        row = {
            "sample_id": idx + 1,
            "run_id": trace.get("run_id", ""),
            "dataset": trace.get("dataset", ""),
            "workload": trace.get("workload", ""),
            "seed": trace.get("seed", ""),
            "split": labels[idx],
            "query_id": trace.get("query_id", ""),
            "window_id": trace.get("window_id", ""),
            "phase": trace.get("phase", ""),
            "query_type": trace.get("query_type", ""),
            "target_latency_us": latency,
            "target_log_latency": math.log1p(latency),
            "target_normalized_cost": latency,
        }
        row.update(features)
        rows.append(row)

    feature_names = list(FEATURE_GROUPS)
    columns = [
        "sample_id",
        "run_id",
        "dataset",
        "workload",
        "seed",
        "split",
        "query_id",
        "window_id",
        "phase",
        "query_type",
        "target_latency_us",
        "target_log_latency",
        "target_normalized_cost",
    ] + feature_names
    write_csv(out_dir / "samples.csv", rows, columns)
    write_json(out_dir / "feature_manifest.json", FEATURE_GROUPS)

    leaked = sorted(DIAGNOSTIC_COLUMNS.intersection(feature_names))
    if leaked:
        raise RuntimeError(f"diagnostic columns leaked into features: {leaked}")
    print(f"[OK] wrote {len(rows)} samples to {out_dir / 'samples.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
