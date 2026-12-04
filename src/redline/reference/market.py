"""Market data loaders: CRSP daily (via a WRDS export) and Ken French factor files.

The synthetic universe already produces these tables in the same shapes, so every
downstream stage is identical for synthetic and real data.
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd

FACTOR_COLS = ["mkt_rf", "smb", "hml", "rmw", "cma", "umd"]


def load_crsp_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize a CRSP DSF export (PERMNO, date, RET, DLRET, PRC, SHROUT).

    Survivorship: delisted firms are kept and DLRET is compounded into the final return.
    """
    out = pd.DataFrame({
        "permno": df["PERMNO"].astype(int),
        "date": pd.to_datetime(df["date"]),
        "ret": pd.to_numeric(df["RET"], errors="coerce"),
        "dlret": pd.to_numeric(df.get("DLRET"), errors="coerce") if "DLRET" in df else np.nan,
        "mcap": (df["PRC"].abs() * df["SHROUT"] / 1000.0).astype(float),
    })
    return out


def total_return(daily: pd.DataFrame) -> pd.Series:
    """Daily return including the delisting return when present."""
    r = daily["ret"].fillna(0.0)
    dl = daily["dlret"]
    return np.where(dl.notna(), (1 + r) * (1 + dl) - 1, r)


def parse_french_csv(text: str, scale: float = 100.0) -> pd.DataFrame:
    """Parse a Ken French daily CSV (YYYYMMDD,Mkt-RF,SMB,...) into decimal returns."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    header_i = next(i for i, ln in enumerate(lines) if ln.lstrip().startswith(",") or "Mkt-RF" in ln)
    rows = []
    for ln in lines[header_i + 1:]:
        first = ln.split(",")[0].strip()
        if not (first.isdigit() and len(first) == 8):
            break
        rows.append(ln)
    df = pd.read_csv(io.StringIO("\n".join([lines[header_i]] + rows)))
    df = df.rename(columns={df.columns[0]: "date"})
    df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d")
    rename = {"Mkt-RF": "mkt_rf", "SMB": "smb", "HML": "hml", "RMW": "rmw", "CMA": "cma",
              "RF": "rf", "Mom": "umd", "MOM": "umd", "UMD": "umd"}
    df = df.rename(columns={c: rename.get(c.strip(), c.strip()) for c in df.columns})
    for c in df.columns:
        if c != "date":
            df[c] = df[c].astype(float) / scale
    return df


def monthly_returns(daily: pd.DataFrame) -> pd.DataFrame:
    """Compound daily total returns to calendar months; month-end market cap for weights."""
    d = daily.copy()
    d["tr"] = total_return(d)
    d["lr"] = np.log1p(d["tr"])
    d["month"] = d["date"].dt.to_period("M")
    g = d.groupby(["permno", "month"])
    out = g.agg(lr=("lr", "sum"), mcap=("mcap", "last"), last_date=("date", "max")).reset_index()
    out["ret"] = np.expm1(out.pop("lr"))
    return out


def monthly_factors(factors_daily: pd.DataFrame) -> pd.DataFrame:
    f = factors_daily.copy()
    f["month"] = f["date"].dt.to_period("M")
    cols = [c for c in FACTOR_COLS + ["rf"] if c in f.columns]
    logs = np.log1p(f[cols]).assign(month=f["month"])
    out = logs.groupby("month")[cols].sum()
    return np.expm1(out).reset_index()
