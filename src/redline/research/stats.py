"""Performance statistics, including the Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

EULER_GAMMA = 0.5772156649


def sharpe(r: pd.Series, periods: int = 12) -> float:
    r = r.dropna()
    sd = r.std(ddof=1)
    return float(r.mean() / sd * np.sqrt(periods)) if sd > 0 else float("nan")


def max_drawdown(r: pd.Series) -> float:
    wealth = (1 + r.fillna(0)).cumprod()
    return float((wealth / wealth.cummax() - 1).min())


def expected_max_sharpe(sr_variance: float, n_trials: int) -> float:
    """Expected maximum per-period Sharpe among n_trials unskilled strategies."""
    if n_trials <= 1:
        return 0.0
    z1 = stats.norm.ppf(1 - 1 / n_trials)
    z2 = stats.norm.ppf(1 - 1 / (n_trials * np.e))
    return float(np.sqrt(sr_variance) * ((1 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))


def deflated_sharpe(r: pd.Series, trial_sharpes: list[float]) -> float:
    """Probability the per-period Sharpe of `r` beats the best of len(trial_sharpes) lucky
    trials, adjusting for skew and kurtosis. trial_sharpes: per-period SRs of all variants run."""
    r = r.dropna()
    t = len(r)
    sr = r.mean() / r.std(ddof=1)
    sr0 = expected_max_sharpe(float(np.var(trial_sharpes, ddof=1)) if len(trial_sharpes) > 1 else 0.0,
                              len(trial_sharpes))
    g3 = stats.skew(r)
    g4 = stats.kurtosis(r, fisher=False)
    denom = np.sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr**2, 1e-12))
    return float(stats.norm.cdf((sr - sr0) * np.sqrt(t - 1) / denom))


def summarize(r: pd.Series, name: str = "") -> dict:
    r = r.dropna()
    return {"name": name, "months": len(r), "mean_monthly": float(r.mean()),
            "ann_return": float((1 + r).prod() ** (12 / max(len(r), 1)) - 1),
            "ann_vol": float(r.std(ddof=1) * np.sqrt(12)), "sharpe": sharpe(r),
            "max_drawdown": max_drawdown(r)}
