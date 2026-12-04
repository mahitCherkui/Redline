"""CIK -> PERMNO / ticker mapping with validity ranges (renames, mergers, delistings)."""

from __future__ import annotations

import pandas as pd


def resolve_point_in_time(filings: pd.DataFrame, entity_map: pd.DataFrame) -> pd.DataFrame:
    """Attach permno/ticker valid *at acceptance time*. Filings with no valid mapping are kept
    with NaN permno and reported, never silently mapped to a later identity."""
    merged = filings.merge(entity_map, on="cik", how="left")
    valid = (merged["accepted_at"] >= merged["valid_from"]) & (merged["accepted_at"] <= merged["valid_to"])
    hit = merged[valid].drop(columns=["valid_from", "valid_to"])
    missing = filings[~filings["accession"].isin(hit["accession"])].copy()
    out = pd.concat([hit, missing], ignore_index=True)
    dupes = out["accession"].duplicated().sum()
    if dupes:
        raise ValueError(f"entity map has {dupes} overlapping validity ranges")
    return out


def effective_trading_date(accepted_at: pd.Series, trading_days: pd.DatetimeIndex) -> pd.Series:
    """First trading day the market could act on the filing: same day if accepted before
    16:00 ET on a trading day, otherwise the next trading day."""
    day = accepted_at.dt.normalize()
    after_close = accepted_at.dt.hour >= 16
    candidate = day + pd.to_timedelta(after_close.astype(int), unit="D")
    idx = trading_days.searchsorted(candidate)
    idx = idx.clip(max=len(trading_days) - 1)
    return pd.Series(trading_days[idx], index=accepted_at.index)
