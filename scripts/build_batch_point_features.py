#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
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
    "feature_batch_size": "workload",
    "feature_point_positive_count": "workload",
    "feature_point_negative_count": "workload",
    "feature_point_positive_ratio": "workload",
    "feature_point_negative_ratio": "workload",
    "feature_key_span": "workload",
    "feature_unique_key_ratio": "workload",
    "feature_normalized_key_mean": "workload",
    "feature_normalized_key_std": "workload",
    "feature_normalized_key_min": "workload",
    "feature_normalized_key_max": "workload",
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
    "feature_candidate_sstables_sum": "query_conditioned_structural",
    "feature_candidate_sstables_mean": "query_conditioned_structural",
    "feature_candidate_sstables_max": "query_conditioned_structural",
    "feature_candidate_bytes_sum": "query_conditioned_structural",
    "feature_candidate_bytes_mean": "query_conditioned_structural",
    "feature_candidate_bytes_max": "query_conditioned_structural",
    "feature_estimated_iterator_count_sum": "query_conditioned_structural",
    "feature_estimated_iterator_count_mean": "query_conditioned_structural",
    "feature_estimated_iterator_count_max": "query_conditioned_structural",
    "feature_candidate_sstables_L0_sum": "query_conditioned_structural",
    "feature_candidate_sstables_L1_sum": "query_conditioned_structural",
    "feature_candidate_sstables_L2_sum": "query_conditioned_structural",
    "feature_candidate_sstables_L3_sum": "query_conditioned_structural",
    "feature_candidate_sstables_L4_sum": "query_conditioned_structural",
    "feature_candidate_sstables_L5_sum": "query_conditioned_structural",
    "feature_candidate_sstables_L6_sum": "query_conditioned_structural",
    "feature_candidate_sstables_L0_mean": "query_conditioned_structural",
    "feature_candidate_sstables_L1_mean": "query_conditioned_structural",
    "feature_candidate_sstables_L2_mean": "query_conditioned_structural",
    "feature_candidate_sstables_L3_mean": "query_conditioned_structural",
    "feature_candidate_sstables_L4_mean": "query_conditioned_structural",
    "feature_candidate_sstables_L5_mean": "query_conditioned_structural",
    "feature_candidate_sstables_L6_mean": "query_conditioned_structural",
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


def split_for_window(window_id: int, num_windows: int) -> str:
    train_end = int(0.6 * num_windows)
    valid_end = int(0.8 * num_windows)
    if window_id < train_end:
        return "train"
    if window_id < valid_end:
        return "valid"
    return "test"


def mean(values: list[float]) -> float:
    return statistics.mean(values) if values else 0.0


def pstdev(values: list[float]) -> float:
    return statistics.pstdev(values) if len(values) > 1 else 0.0


def make_batch(
    batch_rows: list[dict[str, str]],
    state: dict[str, str],
    sample_id: int,
    batch_size: int,
    batch_index: int,
    max_key: float,
    num_windows: int,
) -> dict[str, Any]:
    first = batch_rows[0]
    window_id = int(number(first.get("window_id")))
    keys = [number(row.get("key_start")) for row in batch_rows]
    latencies = [number(row.get("latency_us")) for row in batch_rows]
    candidates = [number(row.get("candidate_sstables")) for row in batch_rows]
    candidate_bytes = [number(row.get("candidate_bytes")) for row in batch_rows]
    iterator_counts = [number(row.get("estimated_iterator_count")) for row in batch_rows]
    positive = sum(1 for row in batch_rows if row.get("point_lookup_kind") == "positive")
    negative = sum(1 for row in batch_rows if row.get("point_lookup_kind") == "negative")
    reads = number(state.get("recent_read_rate"))
    writes = number(state.get("recent_write_rate"))
    bytes_total = sum(number(state.get(f"bytes_L{i}")) for i in range(7))
    normalized_keys = [key / max_key for key in keys]

    features: dict[str, Any] = {
        "feature_batch_size": batch_size,
        "feature_point_positive_count": positive,
        "feature_point_negative_count": negative,
        "feature_point_positive_ratio": positive / max(1, batch_size),
        "feature_point_negative_ratio": negative / max(1, batch_size),
        "feature_key_span": max(keys) - min(keys) if keys else 0.0,
        "feature_unique_key_ratio": len(set(keys)) / max(1, batch_size),
        "feature_normalized_key_mean": mean(normalized_keys),
        "feature_normalized_key_std": pstdev(normalized_keys),
        "feature_normalized_key_min": min(normalized_keys) if normalized_keys else 0.0,
        "feature_normalized_key_max": max(normalized_keys) if normalized_keys else 0.0,
        "feature_recent_query_frequency": reads,
        "feature_read_write_ratio": reads / max(1.0, reads + writes),
        "feature_num_levels": number(state.get("num_levels")),
        "feature_num_files_total": number(state.get("num_files_total")),
        "feature_bytes_total": bytes_total,
        "feature_candidate_sstables_sum": sum(candidates),
        "feature_candidate_sstables_mean": mean(candidates),
        "feature_candidate_sstables_max": max(candidates) if candidates else 0.0,
        "feature_candidate_bytes_sum": sum(candidate_bytes),
        "feature_candidate_bytes_mean": mean(candidate_bytes),
        "feature_candidate_bytes_max": max(candidate_bytes) if candidate_bytes else 0.0,
        "feature_estimated_iterator_count_sum": sum(iterator_counts),
        "feature_estimated_iterator_count_mean": mean(iterator_counts),
        "feature_estimated_iterator_count_max": max(iterator_counts) if iterator_counts else 0.0,
        "feature_l0_overlap_degree": number(state.get("l0_overlap_degree")),
        "feature_compaction_backlog": number(state.get("compaction_backlog")),
        "feature_pending_compaction_bytes": number(state.get("pending_compaction_bytes")),
        "feature_recent_write_rate": writes,
        "feature_recent_read_rate": reads,
        "feature_compaction_activity": number(state.get("compaction_activity")),
    }
    for level in range(7):
        per_level = [number(row.get(f"candidate_sstables_L{level}")) for row in batch_rows]
        features[f"feature_num_files_L{level}"] = number(state.get(f"num_files_L{level}"))
        features[f"feature_bytes_L{level}"] = number(state.get(f"bytes_L{level}"))
        features[f"feature_candidate_sstables_L{level}_sum"] = sum(per_level)
        features[f"feature_candidate_sstables_L{level}_mean"] = mean(per_level)

    target_total = sum(latencies)
    row: dict[str, Any] = {
        "sample_id": sample_id,
        "batch_id": f"w{window_id}_bs{batch_size}_{batch_index}",
        "run_id": first.get("run_id", ""),
        "dataset": first.get("dataset", ""),
        "workload": first.get("workload", ""),
        "seed": first.get("seed", ""),
        "split": split_for_window(window_id, num_windows),
        "window_id": window_id,
        "phase": first.get("phase", ""),
        "query_type": "batch_point",
        "batch_size": batch_size,
        "batch_index": batch_index,
        "target_latency_us": target_total,
        "target_avg_latency_us": target_total / max(1, batch_size),
        "target_log_latency": math.log1p(target_total),
        "target_p95_latency_us": sorted(latencies)[int(0.95 * (len(latencies) - 1))] if latencies else 0.0,
        "positive_count": positive,
        "negative_count": negative,
    }
    row.update(features)
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description="Build batch-level point lookup samples.")
    parser.add_argument("--trace", required=True)
    parser.add_argument("--state", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch-sizes", default="16,64,256")
    args = parser.parse_args()

    traces = [row for row in read_csv(args.trace) if row.get("query_type") == "point"]
    states = {row["window_id"]: row for row in read_csv(args.state)}
    out_dir = ensure_dir(args.out)
    batch_sizes = [int(item.strip()) for item in args.batch_sizes.split(",") if item.strip()]
    if not batch_sizes:
        raise ValueError("at least one batch size is required")

    by_window: dict[int, list[dict[str, str]]] = defaultdict(list)
    for row in traces:
        by_window[int(number(row.get("window_id")))].append(row)
    num_windows = max(by_window) + 1 if by_window else 0
    max_key = max((number(row.get("key_start")) for row in traces), default=1.0) or 1.0

    rows: list[dict[str, Any]] = []
    sample_id = 1
    for window_id in sorted(by_window):
        window_rows = by_window[window_id]
        state = states.get(str(window_id), {})
        for batch_size in batch_sizes:
            usable = len(window_rows) // batch_size * batch_size
            for start in range(0, usable, batch_size):
                batch_rows = window_rows[start : start + batch_size]
                rows.append(
                    make_batch(
                        batch_rows,
                        state,
                        sample_id,
                        batch_size,
                        start // batch_size,
                        max_key,
                        num_windows,
                    )
                )
                sample_id += 1

    feature_names = list(FEATURE_GROUPS)
    columns = [
        "sample_id",
        "batch_id",
        "run_id",
        "dataset",
        "workload",
        "seed",
        "split",
        "window_id",
        "phase",
        "query_type",
        "batch_size",
        "batch_index",
        "target_latency_us",
        "target_avg_latency_us",
        "target_log_latency",
        "target_p95_latency_us",
        "positive_count",
        "negative_count",
    ] + feature_names
    write_csv(out_dir / "samples.csv", rows, columns)
    write_json(out_dir / "feature_manifest.json", FEATURE_GROUPS)

    leaked = sorted(DIAGNOSTIC_COLUMNS.intersection(feature_names))
    if leaked:
        raise RuntimeError(f"diagnostic columns leaked into features: {leaked}")
    print(f"[OK] wrote {len(rows)} batch point samples to {out_dir / 'samples.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
