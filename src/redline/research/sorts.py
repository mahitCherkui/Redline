"""Monthly quintile portfolio sorts (equal- and value-weighted) and turnover."""

from __future__ import annotations

import numpy as np
import pandas as pd


def quintile_returns(panel: pd.DataFrame, signal: str, ret: str = "ret_fwd1",
                     n: int = 5, weight: str = "equal", min_names: int = 10) -> pd.DataFrame:
    """Rows: month. Columns: Q1..Qn returns and LS = Qn - Q1 (high signal long)."""
    rows = []
    for month, g in panel.dropna(subset=[signal, ret]).groupby("month"):
        if len(g) < max(min_names, n * 2):
            continue
        q = pd.qcut(g[signal].rank(method="first"), n, labels=False) + 1
        w = np.ones(len(g)) if weight == "equal" else g["mcap"].to_numpy()
        rec = {"month": month}
        for k in range(1, n + 1):
            m = (q == k).to_numpy()
            rec[f"Q{k}"] = float(np.average(g[ret].to_numpy()[m], weights=w[m]))
        rec["LS"] = rec[f"Q{n}"] - rec["Q1"]
        rows.append(rec)
    return pd.DataFrame(rows).set_index("month") if rows else pd.DataFrame()


def long_short_weights(panel: pd.DataFrame, signal: str, n: int = 5) -> pd.DataFrame:
    """Equal-weight +1/-1 gross-normalized weights per month for turnover/cost accounting."""
    out = []
    for month, g in panel.dropna(subset=[signal]).groupby("month"):
        if len(g) < n * 2:
            continue
        q = pd.qcut(g[signal].rank(method="first"), n, labels=False) + 1
        w = np.where(q == n, 1.0, np.where(q == 1, -1.0, 0.0))
        w[w > 0] /= max((w > 0).sum(), 1)
        w[w < 0] /= max((w < 0).sum(), 1)
        out.append(pd.DataFrame({"month": month, "permno": g["permno"].to_numpy(), "w": w}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["month", "permno", "w"])


def turnover(weights: pd.DataFrame) -> pd.Series:
    """One-way turnover per month: 0.5 * sum |w_t - w_{t-1}|."""
    wide = weights.pivot_table(index="month", columns="permno", values="w", fill_value=0.0)
    return 0.5 * wide.diff().abs().sum(axis=1).iloc[1:]
