"""Event study: cumulative abnormal returns after each filing, market-model adjusted."""

from __future__ import annotations

import numpy as np
import pandas as pd

WINDOWS = ((0, 5), (0, 20), (0, 60))


def cars(events: pd.DataFrame, daily: pd.DataFrame, factors: pd.DataFrame,
         est_window: tuple[int, int] = (-250, -30), windows=WINDOWS) -> pd.DataFrame:
    """events: accession, permno, effective_date (+ grouping columns, passed through)."""
    dates = pd.DatetimeIndex(np.sort(factors["date"].unique()))
    wide = daily.pivot_table(index="date", columns="permno", values="ret").reindex(dates)
    f = factors.set_index("date").reindex(dates)
    excess = wide.sub(f["rf"], axis=0)
    mkt = f["mkt_rf"].to_numpy()
    cols = {p: i for i, p in enumerate(wide.columns)}
    X = excess.to_numpy()
    rows = []
    for ev in events.dropna(subset=["permno"]).itertuples(index=False):
        j = cols.get(int(ev.permno))
        t0 = dates.searchsorted(ev.effective_date)
        lo, hi = t0 + est_window[0], t0 + est_window[1]
        if j is None or lo < 0 or t0 + max(w[1] for w in windows) >= len(dates):
            continue
        y, x = X[lo:hi, j], mkt[lo:hi]
        ok = ~np.isnan(y)
        if ok.sum() < 100:
            continue
        b, a = np.polyfit(x[ok], y[ok], 1)
        rec = ev._asdict()
        for w0, w1 in windows:
            ar = X[t0 + w0:t0 + w1 + 1, j] - (a + b * mkt[t0 + w0:t0 + w1 + 1])
            rec[f"car_{w0}_{w1}"] = float(np.nansum(ar))
        rows.append(rec)
    return pd.DataFrame(rows)


def summarize_cars(car: pd.DataFrame, by: str) -> pd.DataFrame:
    cols = [c for c in car.columns if c.startswith("car_")]
    g = car.groupby(by)[cols]
    mean, sd, n = g.mean(), g.std(), g.count()
    t = mean / (sd / np.sqrt(n))
    out = pd.concat({"mean": mean, "t": t}, axis=1)
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    out["n"] = n[cols[0]]
    return out.reset_index()
