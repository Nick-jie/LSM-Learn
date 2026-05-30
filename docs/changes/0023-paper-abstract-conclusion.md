# 0023 Paper Abstract and Conclusion

## Summary

Updated the paper draft in `conference_101719.tex` by replacing the placeholder abstract with a conference-style abstract and adding a conclusion section before the bibliography.

## Motivation

The paper needed a concise abstract and conclusion that match the current LSM-Learn framing and remain consistent with the reported experimental results.

## Data Consistency

The added text uses values already reported in the evaluation section:

- Overall prediction: range-query MAPE `11.91%`, point-query MAPE `4.72%`, range-query `R^2 = 0.990`, and point-query `R^2 = 0.810`.
- Feature ablation: full range-query representation MAPE `10.24%--15.83%` and `R^2 = 0.969--0.984`.
- Runtime drift: workload-drift post-drift MAPE `5226` to `145`, update time `1.1 s` versus `32.7 s`; mixed-drift post-drift MAPE `125` to `63`, compared with `60` for always retraining, with update time `13.9 s` versus `34.9 s`.
- Mixed dynamic workloads: LL-Full MAE `213.84 us`, `R^2 = 0.895`, update count `12.75` versus `16.00`, and update time `8.4215 s` versus `10.5864 s`.

## Files Changed

- `conference_101719.tex`
- `leveldb/docs/changes/0023-paper-abstract-conclusion.md`

## Build Notes

This is a manuscript text change only. No LevelDB source code or runtime behavior was modified.

## Repository Boundary Note

The manuscript file `conference_101719.tex` is located in the parent workspace directory, while the active Git repository root is `leveldb/`. Git therefore cannot add the manuscript file to the `leveldb` commit directly; this change note records the manuscript edit within the repository.
