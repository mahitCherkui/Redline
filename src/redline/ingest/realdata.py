"""Turn real downloads into the lake tables the pipeline reads.

Three inputs, each with a loader:

1. EDGAR .txt submissions (from `redline ingest-edgar`) -> `filings_index`, firm descriptors
2. Returns and identity:
   - CRSP via WRDS (daily stock file, delistings, CIK-PERMNO link)  -> `daily_returns`, `entity_map`
   - or free prices (any CSV of daily adjusted closes by ticker) + SEC's company_tickers.json
3. Ken French daily FF5 and momentum files -> `factors_daily`

`firms` joins the filer descriptors (name, SIC sector, fiscal-year-end month) to the identity map.

Free-price mode is a documented proxy: no delisting returns, today's tickers only (so firms that
were delisted or renamed drop out), and size measured from market cap only if you supply shares or
market cap (otherwise average dollar volume). Every result built on it is labeled as such.
"""

from __future__ import annotations

import io
import json
import logging
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from redline.ingest.edgar import extract_primary_document, fiscal_year_of, parse_submission_header
from redline.reference.market import load_crsp_daily, parse_french_csv

log = logging.getLogger(__name__)

FAR_PAST = pd.Timestamp("1900-01-01")
FAR_FUTURE = pd.Timestamp("2262-01-01")

# Broad sectors from SIC codes (divisions, with the large manufacturing division split).
_SIC_SECTORS: list[tuple[int, int, str]] = [
    (100, 999, "Agriculture"), (1000, 1299, "Mining"), (1300, 1399, "Energy"), (1400, 1499, "Mining"),
    (1500, 1799, "Construction"), (2000, 2799, "Consumer goods"), (2800, 2829, "Chemicals"),
    (2830, 2836, "Healthcare"), (2837, 2899, "Chemicals"), (2900, 2999, "Energy"),
    (3000, 3569, "Industrials"), (3570, 3579, "Technology"), (3580, 3669, "Industrials"),
    (3670, 3679, "Technology"), (3680, 3799, "Industrials"), (3800, 3849, "Healthcare"),
    (3850, 3999, "Industrials"), (4000, 4799, "Transportation"), (4800, 4899, "Telecom"),
    (4900, 4999, "Utilities"), (5000, 5199, "Wholesale"), (5200, 5999, "Retail"),
    (6000, 6799, "Financials"), (7000, 7369, "Services"), (7370, 7379, "Technology"),
    (7380, 7999, "Services"), (8000, 8099, "Healthcare"), (8100, 8999, "Services"),
    (9000, 9999, "Other"),
]


def sic_sector(sic: float | int | None) -> str:
    if sic is None or (isinstance(sic, float) and np.isnan(sic)):
        return "Unknown"
    s = int(sic)
    for lo, hi, name in _SIC_SECTORS:
        if lo <= s <= hi:
            return name
    return "Other"


# ---------------------------------------------------------------- 1. filings


def build_filings_index(downloads: pd.DataFrame, raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """From downloaded .txt submissions to (`filings_index`, filer descriptors).

    `downloads` needs `accession` and `path` (as written by `redline ingest-edgar`). The primary
    document of each submission is saved as HTML under raw_dir/docs/<cik>/<accession>.html, and
    `filings_index.path` points there (relative to raw_dir), which is what the parse step reads.
    Amendments (10-K/A) and submissions without an acceptance time are dropped and counted.
    """
    rows, filers, dropped = [], [], {"no_header": 0, "amendment": 0, "no_document": 0}
    for rec in downloads.itertuples(index=False):
        text = Path(rec.path).read_text(encoding="latin-1", errors="ignore")
        h = parse_submission_header(text)
        if not (h["accession"] and h["cik"] and h["form"] and h["accepted_at"] is not None
                and h["period_end"] is not None):
            dropped["no_header"] += 1
            continue
        if h["form"].endswith("/A"):
            dropped["amendment"] += 1
            continue
        doc = extract_primary_document(text, h["form"])
        if not doc:
            dropped["no_document"] += 1
            continue
        rel = Path("docs") / str(h["cik"]) / f"{h['accession']}.html"
        (raw_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        (raw_dir / rel).write_text(doc, encoding="utf-8")
        rows.append({"cik": h["cik"], "accession": h["accession"], "form": h["form"],
                     "fiscal_year": fiscal_year_of(h["period_end"]), "period_end": h["period_end"],
                     "accepted_at": h["accepted_at"], "path": str(rel)})
        filers.append({"cik": h["cik"], "name": h["company"], "sic": h["sic"],
                       "fye_month": h["fye_month"], "accepted_at": h["accepted_at"]})
    if any(dropped.values()):
        log.warning("build_filings_index dropped %s", dropped)
    idx = pd.DataFrame(rows, columns=["cik", "accession", "form", "fiscal_year", "period_end", "accepted_at", "path"])
    # One filing per (firm, form, fiscal year): keep the first accepted (later ones are re-filings).
    idx = (idx.sort_values("accepted_at").drop_duplicates(["cik", "form", "fiscal_year"], keep="first")
              .drop_duplicates("accession").reset_index(drop=True))
    idx["cik"] = idx["cik"].astype("int64")
    idx["fiscal_year"] = idx["fiscal_year"].astype("int64")
    filer = (pd.DataFrame(filers).sort_values("accepted_at").groupby("cik").last()
             .drop(columns="accepted_at").reset_index()) if filers else pd.DataFrame(
                 columns=["cik", "name", "sic", "fye_month"])
    filer["sector"] = filer["sic"].map(sic_sector)
    return idx, filer


# ---------------------------------------------------------------- 2a. CRSP


def _read_table(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False) if path.suffix.lower() != ".parquet" else pd.read_parquet(path)
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def _dates(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.replace(r"\.0$", "", regex=True)
    fmt = "%Y%m%d" if s.str.fullmatch(r"\d{8}").all() else None
    return pd.to_datetime(s, format=fmt, errors="coerce")


def load_crsp(dsf: Path, delist: Path | None, link: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """CRSP exports -> (`daily_returns`, `entity_map`).

    - dsf: PERMNO, date, RET, PRC, SHROUT (crsp.dsf). Letter codes in RET become NaN.
    - delist: PERMNO, DLSTDT, DLRET (crsp.dsedelist). Each DLRET is placed on the firm's last
      trading day on or before DLSTDT, so the delisting loss is never dropped (survivorship).
    - link: cik, permno, a start and end date (linkdt/linkenddt or namedt/nameenddt), optional
      ticker and name. An open end date ("E" or blank) means still valid.
    """
    d = _read_table(dsf)
    daily = load_crsp_daily(pd.DataFrame({"PERMNO": d["permno"], "date": _dates(d["date"]), "RET": d["ret"],
                                          "PRC": pd.to_numeric(d["prc"], errors="coerce"),
                                          "SHROUT": pd.to_numeric(d["shrout"], errors="coerce")}))
    daily["dlret"] = np.nan
    if delist is not None:
        dl = _read_table(delist)
        dl = pd.DataFrame({"permno": dl["permno"].astype(int), "dlstdt": _dates(dl["dlstdt"]),
                           "dlret": pd.to_numeric(dl["dlret"], errors="coerce")}).dropna()
        daily = daily.sort_values(["date", "permno"])
        last = pd.merge_asof(dl.sort_values("dlstdt"), daily[["permno", "date"]], left_on="dlstdt",
                             right_on="date", by="permno", direction="backward").dropna(subset=["date"])
        key = daily.set_index(["permno", "date"]).index
        pos = key.get_indexer(pd.MultiIndex.from_frame(last[["permno", "date"]]))
        daily.iloc[pos[pos >= 0], daily.columns.get_loc("dlret")] = last.loc[pos >= 0, "dlret"].to_numpy()
    daily = daily.dropna(subset=["date"]).sort_values(["permno", "date"]).reset_index(drop=True)

    lk = _read_table(link)
    start = next(c for c in ("linkdt", "namedt", "valid_from", "start") if c in lk.columns)
    end = next(c for c in ("linkenddt", "nameenddt", "valid_to", "end") if c in lk.columns)
    em = pd.DataFrame({
        "cik": pd.to_numeric(lk["cik"], errors="coerce"),
        "permno": pd.to_numeric(lk["permno"], errors="coerce"),
        "ticker": lk["ticker"].astype(str) if "ticker" in lk else "",
        "name": lk["name"].astype(str) if "name" in lk else (lk["comnam"].astype(str) if "comnam" in lk else ""),
        "valid_from": _dates(lk[start]).fillna(FAR_PAST),
        "valid_to": _dates(lk[end].replace({"E": None})).fillna(FAR_FUTURE),
    }).dropna(subset=["cik", "permno"])
    em[["cik", "permno"]] = em[["cik", "permno"]].astype("int64")
    return daily, _non_overlapping(em)


def _non_overlapping(em: pd.DataFrame) -> pd.DataFrame:
    """Trim overlapping validity ranges per CIK (keep the later-starting link), so each filing
    resolves to exactly one PERMNO."""
    em = em.sort_values(["cik", "valid_from"]).drop_duplicates(["cik", "valid_from"], keep="last").copy()
    nxt = em.groupby("cik")["valid_from"].shift(-1)
    overlap = nxt.notna() & (em["valid_to"] >= nxt)
    em.loc[overlap, "valid_to"] = nxt[overlap] - pd.Timedelta(days=1)
    return em[em["valid_to"] >= em["valid_from"]].reset_index(drop=True)


# ---------------------------------------------------------------- 2b. free prices


def load_company_tickers(path: Path) -> pd.DataFrame:
    """SEC's https://www.sec.gov/files/company_tickers.json -> cik, ticker, name (current only)."""
    raw = json.loads(Path(path).read_text())
    rows = raw.values() if isinstance(raw, dict) else raw
    df = pd.DataFrame([{"cik": int(r["cik_str"]), "ticker": str(r["ticker"]).upper(), "name": r["title"]} for r in rows])
    return df.drop_duplicates("ticker").reset_index(drop=True)


def load_free_prices(prices: Path, tickers: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily prices by ticker -> (`daily_returns`, `entity_map`), with PERMNO set to the CIK.

    `prices` columns: date, ticker, and adj_close (or close); optional mcap, shares_outstanding,
    volume. Size (`mcap`) is taken from mcap, else adj_close x shares, else a 60-day average of
    dollar volume as a proxy. No delisting returns exist in this mode.
    """
    p = _read_table(prices)
    px = "adj_close" if "adj_close" in p.columns else ("adjclose" if "adjclose" in p.columns else "close")
    p = p.assign(ticker=p["ticker"].astype(str).str.upper(), date=_dates(p["date"]),
                 price=pd.to_numeric(p[px], errors="coerce")).dropna(subset=["date", "price"])
    p = p.merge(tickers[["ticker", "cik"]], on="ticker", how="inner")
    # one share class per firm: the ticker with the most price history
    main = p.groupby(["cik", "ticker"]).size().reset_index(name="n").sort_values("n").drop_duplicates("cik", keep="last")
    p = p.merge(main[["cik", "ticker"]], on=["cik", "ticker"]).sort_values(["cik", "date"])
    p["ret"] = p.groupby("cik")["price"].pct_change()
    if "mcap" in p.columns:
        mcap = pd.to_numeric(p["mcap"], errors="coerce")
    elif "shares_outstanding" in p.columns:
        mcap = p["price"] * pd.to_numeric(p["shares_outstanding"], errors="coerce")
    elif "volume" in p.columns:
        dv = p["price"] * pd.to_numeric(p["volume"], errors="coerce")
        mcap = dv.groupby(p["cik"]).transform(lambda s: s.rolling(60, min_periods=5).mean())
        log.warning("no market cap or shares in %s: using 60-day average dollar volume as the size proxy", prices)
    else:
        raise ValueError("prices need one of: mcap, shares_outstanding, volume (for the size control)")
    daily = pd.DataFrame({"permno": p["cik"].astype("int64"), "date": p["date"], "ret": p["ret"],
                          "mcap": mcap.astype(float), "dlret": np.nan}).dropna(subset=["ret"])
    names = tickers.drop_duplicates("cik").set_index("cik")["name"]
    em = main[["cik", "ticker"]].assign(permno=main["cik"].astype("int64"), name=main["cik"].map(names),
                                       valid_from=FAR_PAST, valid_to=FAR_FUTURE)
    return daily.reset_index(drop=True), em[["cik", "permno", "ticker", "name", "valid_from", "valid_to"]].reset_index(drop=True)


# ---------------------------------------------------------------- 3. factors


def _french_text(path: Path) -> str:
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
            return io.TextIOWrapper(z.open(name), encoding="latin-1").read()
    return path.read_text(encoding="latin-1")


def load_french(ff5: Path, momentum: Path) -> pd.DataFrame:
    """Ken French daily 'Fama/French 5 Factors (2x3)' + 'Momentum Factor' (CSV or the .zip as
    downloaded) -> factors_daily: date, mkt_rf, smb, hml, rmw, cma, umd, rf (decimals)."""
    f5 = parse_french_csv(_french_text(ff5))
    mom = parse_french_csv(_french_text(momentum))
    mom = mom.rename(columns={c: "umd" for c in mom.columns if c != "date"})
    out = f5.merge(mom[["date", "umd"]], on="date", how="inner")
    need = ["date", "mkt_rf", "smb", "hml", "rmw", "cma", "umd", "rf"]
    missing = set(need) - set(out.columns)
    if missing:
        raise ValueError(f"factor files are missing columns {sorted(missing)}")
    return out[need].sort_values("date").reset_index(drop=True)


# ---------------------------------------------------------------- firms


def build_firms(filers: pd.DataFrame, entity_map: pd.DataFrame, daily: pd.DataFrame,
                delist: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per PERMNO: identity, SIC sector, fiscal-year-end month, delisting date.

    `book_to_market` is left empty (it needs Compustat); research drops controls that are
    entirely missing and says so in the metrics.
    """
    em_last = entity_map.sort_values("valid_from").drop_duplicates("permno", keep="last")
    firms = em_last[["cik", "permno", "ticker", "name"]].merge(
        filers[["cik", "name", "sector", "fye_month"]].rename(columns={"name": "filer_name"}), on="cik", how="left")
    firms["name"] = firms["name"].where(firms["name"].astype(str).str.strip().ne("")
                                        & firms["name"].notna(), firms["filer_name"])
    firms["sector"] = firms["sector"].fillna("Unknown")
    firms["fye_month"] = firms["fye_month"].fillna(12).astype("int64")
    firms["book_to_market"] = np.nan
    if delist is not None and len(delist):
        firms["delisted_on"] = firms["permno"].map(delist.set_index("permno")["dlstdt"])
    else:
        firms["delisted_on"] = pd.NaT
    return firms[["cik", "permno", "ticker", "name", "sector", "fye_month", "book_to_market", "delisted_on"]]


def read_delistings(delist: Path | None) -> pd.DataFrame | None:
    if delist is None:
        return None
    dl = _read_table(delist)
    return pd.DataFrame({"permno": dl["permno"].astype(int), "dlstdt": _dates(dl["dlstdt"])}).dropna().drop_duplicates("permno")
