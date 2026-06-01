# 0025 - Reproducibility README

## Summary

Expands the artifact documentation so the repository can serve as a reproducibility supplement for the paper submission.

## Changes

- Adds a reproducibility entry point to `README_LSM_LEARN.md`.
- Documents exact commands for the default run and individual research questions.
- Records dataset generation, outputs, model hyperparameters, metrics, and recommended checklist answers.
- Adds `docs/reproducibility.md` with detailed assumptions, complexity notes, data collection, preprocessing, dependencies, run counts, runtime reporting, and infrastructure reporting guidance.

## Validation

Documentation-only change. The listed dry-run command remains:

```bash
python scripts/run_all.py --dry-run --config configs/run_default.yaml
```
