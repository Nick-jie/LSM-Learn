# Change 0018: RQ2 Error-Bar Source Tables

## Summary

Adds explicit error-bar source tables for the RQ2 figure data package.

## Changes

- Extends `scripts/prepare_rq2_plot_source_tables.py` to export, for each RQ2 panel:
  - mean-only wide CSVs,
  - standalone standard-deviation CSVs,
  - standalone standard-error CSVs,
  - combined `*_errorbar.csv` files with `{series}_mean`, `{series}_std`, and `{series}_se` columns.
- Adds standard deviation and standard error fields to `rq2_figures_long_metrics.csv`.
- Renders illustrative plots with SE error bars.

## Rationale

The publication figures are redrawn in external software. Separate error-bar tables make it straightforward to draw `mean ± SE` or `mean ± STD` bars in Origin, Excel, Prism, or similar tools.
