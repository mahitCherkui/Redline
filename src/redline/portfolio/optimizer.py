"""Factor- and sector-neutral long-short weights as a constrained optimization (cvxpy).

maximize   alpha' w - risk_aversion * ||w||^2
subject to sum(w) = 0                 (dollar neutral)
           B' w = 0                   (sector dummies + size exposure neutral)
           ||w||_1 <= gross           (leverage)
           |w_i| <= max_weight        (concentration)
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _exposures(cross: pd.DataFrame) -> np.ndarray:
    sectors = pd.get_dummies(cross["sector"], dtype=float).to_numpy()
    size = cross["size"].to_numpy(dtype=float)
    size = (size - size.mean()) / (size.std() or 1.0)
    return np.column_stack([sectors, size])


def neutral_weights(cross: pd.DataFrame, score_col: str = "score", gross: float = 2.0,
                    max_weight: float = 0.05, risk_aversion: float = 1.0) -> pd.Series:
    """cross: one month's cross-section with permno, sector, size and the score."""
    alpha = cross[score_col].to_numpy(dtype=float)
    alpha = (alpha - alpha.mean()) / (alpha.std() or 1.0)
    B = _exposures(cross)
    n = len(alpha)
    max_weight = max(max_weight, 1.5 * gross / n)  # keep the problem feasible for small n
    try:
        import cvxpy as cp

        w = cp.Variable(n)
        prob = cp.Problem(
            cp.Maximize(alpha @ w - risk_aversion * cp.sum_squares(w)),
            [cp.sum(w) == 0, B.T @ w == 0, cp.norm1(w) <= gross, cp.abs(w) <= max_weight],
        )
        prob.solve()
        if w.value is not None and prob.status in ("optimal", "optimal_inaccurate"):
            return pd.Series(np.asarray(w.value).ravel(), index=cross["permno"].to_numpy())
    except ImportError:
        pass
    return pd.Series(_closed_form(alpha, B, gross, max_weight), index=cross["permno"].to_numpy())


def _closed_form(alpha: np.ndarray, B: np.ndarray, gross: float, max_weight: float) -> np.ndarray:
    """Fallback: project alpha off the exposures (incl. a constant), clip, rescale."""
    X = np.column_stack([np.ones(len(alpha)), B])
    resid = alpha - X @ np.linalg.lstsq(X, alpha, rcond=None)[0]
    w = resid / (np.abs(resid).sum() or 1.0) * gross
    return np.clip(w, -max_weight, max_weight)


def optimized_backtest(panel: pd.DataFrame, scores: pd.DataFrame, ret: str = "ret_fwd1",
                       min_names: int = 20) -> tuple[pd.Series, pd.DataFrame]:
    data = panel.merge(scores[["month", "permno", "score"]], on=["month", "permno"])
    rets, weights = {}, []
    for month, g in data.dropna(subset=[ret, "score", "size"]).groupby("month"):
        if len(g) < min_names:
            continue
        w = neutral_weights(g)
        r = g.set_index("permno")[ret]
        rets[month] = float((w * r.reindex(w.index)).sum() / 2.0)  # per unit of one side
        weights.append(pd.DataFrame({"month": month, "permno": w.index, "w": w.to_numpy() / 2.0}))
    return pd.Series(rets, name="optimized_ls"), (pd.concat(weights) if weights else pd.DataFrame())
