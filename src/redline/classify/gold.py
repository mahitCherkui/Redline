"""Gold set: ~500 hand-labeled changed paragraphs, held out from every training step.

Real data workflow:
  1. `redline gold export --n 500` writes eval/gold/to_label.csv (stratified by teacher label so
     rare classes are represented) with empty `label`, `severity` columns.
  2. Label it by hand following eval/labeling_guidelines.md.
  3. A second person labels a 100-row subset into eval/gold/second_pass.csv (kappa).
  4. `redline gold import` validates and freezes eval/gold/gold.parquet.

Synthetic workflow: the planted labels act as annotator A and a noisy copy as annotator B, so
the code paths (including the leakage guard) run in CI.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from redline.taxonomy import CHANGE_CLASSES


def stratified_sample(changes: pd.DataFrame, strat_col: str, n: int, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    groups = list(changes.groupby(strat_col))
    per = max(n // max(len(groups), 1), 1)
    parts = []
    for _, g in groups:
        take = min(len(g), per, max(1, int(0.3 * len(g))))  # leave most of a rare class for training
        parts.append(g.iloc[rng.choice(len(g), take, replace=False)])
    out = pd.concat(parts)
    if len(out) < n:
        rest = changes.drop(out.index)
        extra = min(n - len(out), len(rest))
        out = pd.concat([out, rest.iloc[rng.choice(len(rest), extra, replace=False)]])
    return out.reset_index(drop=True)


def synthetic_gold(changes: pd.DataFrame, truth: pd.DataFrame, n: int = 500,
                   second_pass: int = 150, disagreement: float = 0.10,
                   seed: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    t = truth.dropna(subset=["label"]).drop_duplicates("text_hash")[["text_hash", "label", "severity"]]
    labeled = changes.drop_duplicates("text_hash").merge(t, on="text_hash", how="inner")
    gold = stratified_sample(labeled, "label", n, seed)
    rng = np.random.default_rng(seed + 1)
    b = gold.sample(min(second_pass, len(gold)), random_state=seed)[["text_hash", "label"]].copy()
    flip = rng.random(len(b)) < disagreement
    b.loc[flip, "label"] = rng.choice(CHANGE_CLASSES, flip.sum())
    return gold, b.rename(columns={"label": "label_b"})


def assert_no_leakage(train_hashes, gold_hashes) -> None:
    overlap = set(train_hashes) & set(gold_hashes)
    if overlap:
        raise AssertionError(f"{len(overlap)} gold paragraphs found in student training data")


def validate_gold(df: pd.DataFrame) -> pd.DataFrame:
    bad = ~df["label"].isin(CHANGE_CLASSES)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} rows with labels outside the taxonomy")
    if not df["severity"].between(1, 5).all():
        raise ValueError("severity must be 1..5")
    return df
