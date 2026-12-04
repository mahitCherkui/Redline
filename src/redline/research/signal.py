"""Signal quality: information coefficient (IC), IC decay, IC information ratio."""

from __future__ import annotations

import numpy as np
import pandas as pd

from redline.research.factor import newey_west_t


def ic_series(panel: pd.DataFrame, signal: str, ret: str = "ret_fwd1", min_names: int = 10) -> pd.Series:
    out = {}
    for month, g in panel.dropna(subset=[signal, ret]).groupby("month"):
        if len(g) >= min_names:
            out[month] = g[signal].rank().corr(g[ret].rank())
    return pd.Series(out, name=f"ic_{signal}")


def ic_summary(panel: pd.DataFrame, signal: str) -> dict:
    ic = ic_series(panel, signal)
    return {"signal": signal, "mean_ic": float(ic.mean()), "ic_ir": float(ic.mean() / ic.std() * np.sqrt(12)),
            "ic_t_nw": newey_west_t(ic), "months": len(ic), "hit_rate": float((ic > 0).mean())}


def ic_decay(panel: pd.DataFrame, signal: str, horizons=(1, 2, 3, 6, 12)) -> pd.DataFrame:
    rows = []
    for h in horizons:
        col = f"ret_fwd{h}"
        if col in panel:
            ic = ic_series(panel, signal, col)
            rows.append({"horizon_months": h, "mean_ic": float(ic.mean()), "t_nw": newey_west_t(ic, lags=max(h, 3))})
    return pd.DataFrame(rows)
