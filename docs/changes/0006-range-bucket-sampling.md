# 0006 - Range Bucket Sampling

## Summary

Extends `lsm_bench` range workload generation to sample from configured short, medium, and long range-length buckets.

## Changes

- Adds YAML-list integer parsing to the lightweight benchmark config reader.
- Samples range length from `workload.range_lengths.short`, `medium`, and `long`.
- Keeps malformed one-value buckets usable by treating them as fixed-length ranges.

## Motivation

The range-query cost prediction experiments need broader interval sizes so iterator fan-in and SSTable overlap can vary more visibly.
