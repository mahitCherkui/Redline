"""Purged, embargoed walk-forward training of a gradient-boosted ranker.

Each test year is predicted by a model trained only on months whose *label window* ended
before the test year began (purge) plus a gap (embargo), so overlapping returns cannot leak.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


def _lightgbm():
    try:
        import lightgbm  # noqa: F401  (needs libomp on macOS: brew install libomp)

        return lightgbm
    except (ImportError, OSError):
        return None


@dataclass
class WalkForwardConfig:
    first_test_year: int = 2016
    label_horizon_months: int = 1
    embargo_months: int = 1
    min_train_months: int = 24
    seed: int = 0


def purged_splits(months: pd.PeriodIndex, cfg: WalkForwardConfig):
    """Yield (train_mask, test_mask, test_year) over the sorted unique months."""
    years = sorted({m.year for m in months if m.year >= cfg.first_test_year})
    for y in years:
        test_start = pd.Period(f"{y}-01", "M")
        test = np.array([m.year == y for m in months])
        # purge: label of month m covers m+1..m+h; must end before test_start, then embargo
        cutoff = test_start - cfg.label_horizon_months - cfg.embargo_months
        train = np.array([m <= cutoff for m in months])
        if train.sum() >= cfg.min_train_months:
            yield train, test, y


RIDGE_ALPHAS = (10.0, 100.0, 1_000.0, 10_000.0)


def select_ridge_alpha(train: pd.DataFrame, y_rank: pd.Series, feats: list[str],
                       val_months: int = 24, gap: int = 2) -> float:
    """Nested, time-ordered selection: fit on the early part of the training window, score
    mean monthly IC on its last `val_months`, pick the best alpha. Never looks at the test fold."""
    from sklearn.linear_model import Ridge

    months = pd.PeriodIndex(train["month"])
    last = months.max()
    val = months > last - val_months
    fit = months <= last - val_months - gap
    if fit.sum() < 500 or val.sum() < 100:
        return 1_000.0
    best, best_ic = 1_000.0, -np.inf
    v = train[val]
    for a in RIDGE_ALPHAS:
        pred = Ridge(alpha=a).fit(train.loc[fit, feats], y_rank[fit]).predict(v[feats])
        ic = (pd.DataFrame({"m": v["month"].to_numpy(), "p": pred, "r": v["ret_fwd1"].to_numpy()})
              .groupby("m").apply(lambda g: g["p"].rank().corr(g["r"].rank()), include_groups=False).mean())
        if ic > best_ic:
            best, best_ic = a, ic
    return best


def _fit_predict(train: pd.DataFrame, test: pd.DataFrame, feats: list[str], seed: int,
                 model: str = "ridge"):
    """Fit on cross-sectional ranks of next-month return; score the test rows.

    model="ridge": regularized linear ranker (the headline; stable on noisy monthly returns).
    model="gbm":   LightGBM LambdaRank when lightgbm loads, else sklearn HistGradientBoosting.
    """
    y_rank = train.groupby("month")["ret_fwd1"].rank(pct=True) - 0.5
    if model == "ridge":
        from sklearn.linear_model import Ridge

        alpha = select_ridge_alpha(train, y_rank, feats)
        m = Ridge(alpha=alpha).fit(train[feats], y_rank)
        return m, m.predict(test[feats])
    lgb = _lightgbm()
    if lgb is not None:
        tr = train.assign(_q=((y_rank + 0.5) * 5).clip(upper=4.999).astype(int)).sort_values("month")
        groups = tr.groupby("month").size().to_numpy()
        m = lgb.LGBMRanker(n_estimators=150, learning_rate=0.03, num_leaves=7, min_child_samples=200,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
                           random_state=seed, verbose=-1)
        m.fit(tr[feats], tr["_q"], group=groups)
        return m, m.predict(test[feats])
    from sklearn.ensemble import HistGradientBoostingRegressor

    m = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.03, max_depth=2,
                                      min_samples_leaf=300, l2_regularization=5.0, random_state=seed)
    m.fit(train[feats], y_rank)
    return m, m.predict(test[feats])


def walk_forward(panel: pd.DataFrame, feats: list[str], cfg: WalkForwardConfig | None = None,
                 model: str = "ridge"):
    """Returns (oos predictions: month, permno, score) and the last fold's model."""
    cfg = cfg or WalkForwardConfig()
    data = panel.dropna(subset=["ret_fwd1"]).sort_values("month").reset_index(drop=True)
    months = pd.PeriodIndex(data["month"])
    preds, fitted = [], None
    for train_m, test_m, year in purged_splits(months, cfg):
        tr, te = data[train_m], data[test_m]
        fitted, p = _fit_predict(tr, te, feats, cfg.seed, model)
        preds.append(pd.DataFrame({"month": te["month"].to_numpy(), "permno": te["permno"].to_numpy(),
                                   "score": p, "test_year": year}))
        log.debug("fold %d: train=%d test=%d", year, len(tr), len(te))
    if not preds:
        return pd.DataFrame(columns=["month", "permno", "score", "test_year"]), fitted
    return pd.concat(preds, ignore_index=True), fitted


def feature_importance(model, panel: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    """Mean |SHAP| when shap is installed; otherwise the model's own split-gain importance
    (LightGBM) or a cheap permutation-IC importance (sklearn fallback)."""
    sample = panel.dropna(subset=["ret_fwd1"]).tail(3000)
    if hasattr(model, "coef_"):  # linear ranker: coefficients on rank-normalized features
        coef = np.asarray(model.coef_, dtype=float)
        return (pd.DataFrame({"feature": feats, "importance": np.abs(coef), "coef": coef,
                              "method": "ridge_coef"})
                .sort_values("importance", ascending=False).reset_index(drop=True))
    method = "mean_abs_shap"
    try:
        import shap

        imp = np.abs(shap.TreeExplainer(model).shap_values(sample[feats])).mean(axis=0)
    except Exception:  # shap missing or model unsupported
        if hasattr(model, "feature_importances_"):
            imp, method = np.asarray(model.feature_importances_, dtype=float), "split_gain"
        else:
            base = pd.Series(model.predict(sample[feats])).corr(sample["ret_fwd1"].reset_index(drop=True), method="spearman")
            rng = np.random.default_rng(0)
            imp = []
            for f in feats:
                X = sample[feats].copy()
                X[f] = rng.permutation(X[f].to_numpy())
                ic = pd.Series(model.predict(X)).corr(sample["ret_fwd1"].reset_index(drop=True), method="spearman")
                imp.append(base - ic)
            imp, method = np.asarray(imp), "permutation_ic_drop"
    return (pd.DataFrame({"feature": feats, "importance": imp, "method": method})
            .sort_values("importance", ascending=False).reset_index(drop=True))
