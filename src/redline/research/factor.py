"""Factor attribution (FF5 + momentum, Newey-West) and Fama-MacBeth regressions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

FF6 = ["mkt_rf", "smb", "hml", "rmw", "cma", "umd"]


def factor_alpha(ls: pd.Series, factors_m: pd.DataFrame, lags: int = 6) -> dict:
    """Time-series regression of a zero-cost long-short return on FF5 + momentum."""
    df = pd.DataFrame({"ls": ls}).join(factors_m.set_index("month")[FF6], how="inner").dropna()
    if len(df) < 24:
        return {"alpha_monthly": float("nan"), "alpha_t": float("nan"), "n_months": len(df)}
    X = sm.add_constant(df[FF6])
    res = sm.OLS(df["ls"], X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {"alpha_monthly": float(res.params["const"]), "alpha_bps": float(res.params["const"] * 1e4),
            "alpha_t": float(res.tvalues["const"]), "r2": float(res.rsquared), "n_months": len(df),
            **{f"beta_{k}": float(res.params[k]) for k in FF6}}


def newey_west_t(x: pd.Series, lags: int = 6) -> float:
    x = x.dropna()
    if len(x) < 3:
        return float("nan")
    res = sm.OLS(x.to_numpy(), np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(res.tvalues[0])


def fama_macbeth(panel: pd.DataFrame, regressors: list[str], ret: str = "ret_fwd1",
                 min_obs: int = 20) -> pd.DataFrame:
    """Monthly cross-sectional OLS; report time-series mean coefficient and NW t-stat."""
    coefs = []
    for month, g in panel.dropna(subset=regressors + [ret]).groupby("month"):
        if len(g) < max(min_obs, len(regressors) + 5):
            continue
        X = np.column_stack([np.ones(len(g)), g[regressors].to_numpy(dtype=float)])
        beta, *_ = np.linalg.lstsq(X, g[ret].to_numpy(dtype=float), rcond=None)
        coefs.append(pd.Series(beta, index=["const", *regressors], name=month))
    if not coefs:
        return pd.DataFrame()
    c = pd.DataFrame(coefs)
    return pd.DataFrame({"coef": c.mean(), "t_nw": [newey_west_t(c[k]) for k in c.columns],
                         "months": len(c)})
