# Evaluation

- [labeling_guidelines.md](labeling_guidelines.md): how to hand-label changed paragraphs (taxonomy v1).
- `gold/` (created by `redline gold export`): `to_label.csv`, `labeled.csv`, and the frozen `gold.parquet` the pipeline reads. Commit `gold.parquet` once it is frozen, so every result can be traced to the exact evaluation set.

On the synthetic run the gold set is drawn from the generator's ground truth (500 paragraphs, with a simulated second labeler for kappa), so no files appear here. On real data the pipeline looks for `eval/gold/gold.parquet` and skips classifier evaluation with a warning if it is missing.

Rules the pipeline enforces:
- The gold set is drawn before any training and excluded from it by paragraph hash; `assert_no_leakage` fails the run otherwise.
- The ladder (keyword rules → embeddings + logistic regression → distilled student → teacher → routed) is always evaluated on the same gold rows.
- A new student is promoted to production only if its gold macro-F1 is at least the current production model's.
