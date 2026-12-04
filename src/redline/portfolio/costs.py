"""Transaction cost model: per-trade cost in bps, larger for small caps."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CostModel:
    large_cap_bps: float = 10.0
    small_cap_bps: float = 30.0

    def per_name_bps(self, size: pd.Series) -> pd.Series:
        """Linear in the cross-sectional size percentile."""
        pct = size.rank(pct=True)
        return self.small_cap_bps + (self.large_cap_bps - self.small_cap_bps) * pct

    def monthly_costs(self, weights: pd.DataFrame, size: pd.DataFrame) -> pd.Series:
        """weights: month, permno, w. size: month, permno, size. Cost = sum |dw| * bps."""
        w = weights.pivot_table(index="month", columns="permno", values="w", fill_value=0.0)
        dw = w.diff().abs()
        dw.iloc[0] = w.iloc[0].abs()
        s = size.copy()
        s["bps"] = s.groupby("month")["size"].transform(lambda x: self.per_name_bps(x))
        bps = s.pivot_table(index="month", columns="permno", values="bps").reindex_like(dw)
        bps = bps.fillna(self.small_cap_bps)
        return (dw * bps / 1e4).sum(axis=1)


def net_returns(gross: pd.Series, costs: pd.Series) -> pd.Series:
    return gross - costs.reindex(gross.index).fillna(0.0)


def turnover_from_weights(weights: pd.DataFrame) -> float:
    w = weights.pivot_table(index="month", columns="permno", values="w", fill_value=0.0)
    return float(0.5 * np.nanmean(w.diff().abs().sum(axis=1).iloc[1:]))
