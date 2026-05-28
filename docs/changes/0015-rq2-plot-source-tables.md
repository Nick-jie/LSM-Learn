# Change 0015: RQ2 Plot Source Tables

## Summary

Adds a script that prepares the final RQ2 source tables, illustrative plots, and Markdown report for the planned three-figure, six-panel presentation.

## Changes

- Adds `scripts/prepare_rq2_plot_source_tables.py`.
  - Consumes the four-distribution RQ2 range output and batch point output.
  - Exports six wide-format CSV files for Fig. 1, Fig. 2, and Fig. 3 MAPE/R2 panels.
  - Exports one long-format CSV with MAE, RMSE, MAPE, P95APE, and R2 for all figure data.
  - Generates PNG/PDF illustrative grouped-bar charts.
  - Writes a Markdown report with experiment settings and short analysis.

## Rationale

The publication-quality figures will be redrawn in external plotting software, but the project needs reproducible, fixed-schema source tables and reference plots. This script separates data preparation from final visual styling.
