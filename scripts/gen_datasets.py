#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

from utils.config import load_config
from utils.io import ensure_dir, write_json


def fixed_key(value: int) -> str:
    return f"{max(0, value):018d}"


def payload(size: int, rng: random.Random) -> str:
    alphabet = "abcdefghijklmnopqrstuvwxyz0123456789"
    return "".join(rng.choice(alphabet) for _ in range(size))


def sample_poisson(lam: float, rng: random.Random) -> int:
    if lam <= 0:
        return 0
    if lam > 40.0:
        return max(0, int(rng.gauss(lam, lam**0.5)))
    threshold = 2.718281828459045 ** (-lam)
    count = 0
    product = 1.0
    while product > threshold:
        count += 1
        product *= rng.random()
    return count - 1


def poisson_gap_keys(spec: dict, rng: random.Random, num_records: int, key_space: int) -> list[int]:
    gap_lambda = float(spec.get("gap_lambda", key_space / max(1, num_records * 1.5)))
    keys: list[int] = []
    current = int(spec.get("start_key", 0))
    seen: set[int] = set()
    while len(keys) < num_records and current < key_space:
        current += max(1, sample_poisson(gap_lambda, rng))
        if current >= key_space:
            break
        if current in seen:
            continue
        seen.add(current)
        keys.append(current)
    while len(keys) < num_records:
        key = rng.randrange(key_space)
        if key in seen:
            continue
        seen.add(key)
        keys.append(key)
    rng.shuffle(keys)
    return keys


def sample_key(spec: dict, rng: random.Random) -> int:
    key_space = int(spec.get("key_space", 1_000_000_000))
    distribution = spec.get("distribution", "uniform")
    if distribution == "uniform":
        return rng.randrange(key_space)
    if distribution == "poisson":
        # Knuth sampling is too slow for large lambdas; use a Gaussian
        # approximation, which is adequate for generating layout variety.
        lam = float(spec.get("lambda", key_space / 100))
        return int(max(0, min(key_space - 1, rng.gauss(lam, lam**0.5))))
    if distribution == "skewed_gaussian":
        mean = float(spec.get("mean", key_space / 2))
        std = float(spec.get("std", key_space / 10))
        return int(max(0, min(key_space - 1, rng.gauss(mean, std))))
    if distribution == "hotspot":
        hotspot_ratio = float(spec.get("hotspot_ratio", 0.1))
        record_ratio = float(spec.get("hotspot_record_ratio", 0.8))
        hotspot_size = max(1, int(key_space * hotspot_ratio))
        if rng.random() < record_ratio:
            return rng.randrange(hotspot_size)
        return rng.randrange(hotspot_size, key_space)
    return rng.randrange(key_space)


def generate_synthetic(name: str, spec: dict, out_dir: Path, seed: int) -> None:
    rng = random.Random(seed)
    num_records = int(spec.get("num_records", 1000))
    key_space = int(spec.get("key_space", 1_000_000_000))
    value_size = int(spec.get("value_size_bytes", 128))
    output = out_dir / "synthetic" / f"{name}.csv"
    ensure_dir(output.parent)

    seen: set[str] = set()
    min_key: int | None = None
    max_key: int | None = None
    poisson_keys = (
        poisson_gap_keys(spec, rng, num_records, key_space)
        if spec.get("distribution") == "poisson"
        else []
    )
    with output.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["key", "value"])
        while len(seen) < num_records:
            key_int = poisson_keys[len(seen)] if poisson_keys else sample_key(spec, rng)
            key = fixed_key(key_int)
            if key in seen:
                continue
            seen.add(key)
            min_key = key_int if min_key is None else min(min_key, key_int)
            max_key = key_int if max_key is None else max(max_key, key_int)
            writer.writerow([key, payload(value_size, rng)])

    write_json(
        output.with_suffix(".metadata.json"),
        {
            "dataset": name,
            "num_records": num_records,
            "key_space": key_space,
            "distribution": spec.get("distribution", "uniform"),
            "gap_lambda": spec.get("gap_lambda", ""),
            "seed": seed,
            "min_key": min_key,
            "max_key": max_key,
        },
    )
    print(f"[OK] generated {output}")


def import_industrial(name: str, spec: dict, out_dir: Path, seed: int) -> None:
    source = spec.get("path") or ""
    output = out_dir / "industrial" / f"{name}.csv"
    ensure_dir(output.parent)
    if not source:
        write_json(
            output.with_suffix(".metadata.json"),
            {
                "dataset": name,
                "type": "industrial",
                "seed": seed,
                "status": "missing_source_path",
            },
        )
        print(f"[SKIP] {name}: no industrial source path configured")
        return

    key_column = spec.get("key_column", "key")
    value_column = spec.get("value_column", "value")
    count = 0
    min_key: str | None = None
    max_key: str | None = None
    with Path(source).open("r", encoding="utf-8", newline="") as src, output.open(
        "w", encoding="utf-8", newline=""
    ) as dst:
        reader = csv.DictReader(src)
        writer = csv.writer(dst)
        writer.writerow(["key", "value"])
        for row in reader:
            raw_key = str(row[key_column])
            key = fixed_key(int(float(raw_key))) if raw_key.replace(".", "", 1).isdigit() else raw_key
            value = str(row.get(value_column, ""))
            writer.writerow([key, value])
            count += 1
            min_key = key if min_key is None else min(min_key, key)
            max_key = key if max_key is None else max(max_key, key)

    write_json(
        output.with_suffix(".metadata.json"),
        {
            "dataset": name,
            "type": "industrial",
            "num_records": count,
            "seed": seed,
            "min_key": min_key,
            "max_key": max_key,
        },
    )
    print(f"[OK] imported {output}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate/import LSM-Learn datasets.")
    parser.add_argument("--config", default="configs/datasets.yaml")
    parser.add_argument("--out", default="data")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    seed = int(args.seed if args.seed is not None else config.get("seed", 0))
    out_dir = Path(args.out)
    for name, spec in config.get("datasets", {}).items():
        if spec.get("type") == "industrial":
            import_industrial(name, spec, out_dir, seed)
        else:
            generate_synthetic(name, spec, out_dir, seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
