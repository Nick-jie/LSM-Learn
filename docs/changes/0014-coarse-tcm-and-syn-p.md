# Change 0014: Coarse TCM Baseline and Syn-P Dataset

## Summary

Refines the model-comparison baseline and completes the four synthetic dataset distributions planned for RQ2.

## Changes

- Changes `TraditionalCostModel` to a coarse analytical LSM cost baseline.
  - Uses only workload and coarse layout information such as range length, batch size, hit/miss ratios, number of L0 files, and active disk levels.
  - Ignores query-conditioned runtime representation features such as candidate SSTables, candidate bytes, range overlaps, estimated iterator counts, and iterator merge fan-in.
  - Fits only a one-dimensional linear calibration from analytical score to latency.
- Adds `Syn-P` to the RQ2 range and batch-point experiment dataset lists.
- Changes `Syn-P` generation to use Poisson-distributed key gaps rather than direct Poisson-distributed key values.
  - This avoids pathological duplicate-key rejection when generating large unique-key synthetic datasets.
  - Generated keys are shuffled before writing so load order remains randomized.
- Updates RQ2 plotting dataset order to `Syn-U`, `Syn-P`, `Syn-G`, `Syn-H`.
- Adds an explicit `mlp` / `neural_network` model option backed by a standardized scikit-learn MLP pipeline for later model-comparison experiments.

## Rationale

The previous TCM baseline could use the same query-conditioned features that are meant to represent the proposed LSM-aware runtime representation. That makes the baseline unrealistically strong and weakens the interpretation of RQ2. The revised TCM is closer to traditional LSM read-amplification cost models: it estimates cost from coarse run/level counts and scan size, then performs a simple hardware calibration.

`Syn-P` was already described in the experiment plan and dataset config, but it was missing from the automated RQ2 experiment runners. Including it aligns the implementation with the paper's four synthetic distributions. The generator uses Poisson gaps because direct Poisson key values are too concentrated for million-record unique-key datasets.
