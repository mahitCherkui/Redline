"""Redline dashboard (`pip install -e .[dashboard]`, then `streamlit run dashboard/app.py`).

Pick a ticker: side-by-side year-over-year redline of each changed paragraph, labeled by type and
severity; the firm's score history; the paper portfolio. Reads the lake directly.
"""

from __future__ import annotations

import html
import re

import pandas as pd
import streamlit as st

from redline.config import get_settings
from redline.portfolio.paper import PaperLedger
from redline.storage import Lake

st.set_page_config(page_title="Redline", layout="wide")
settings = get_settings()
lake = Lake(settings.lake)

COLORS = {"new_risk": "#b45309", "removed_risk": "#047857", "litigation": "#7c3aed",
          "outlook_softening": "#b91c1c", "concentration": "#0369a1", "liquidity": "#9f1239",
          "accounting": "#4338ca", "boilerplate_update": "#6b7280"}


@st.cache_data
def load():
    firms = lake.read("firms")
    feats = lake.read("features").merge(firms[["permno", "ticker", "name"]], on="permno", how="left")
    changes = lake.read("changes").merge(lake.read("labels"), on="text_hash", how="left")
    scores = lake.read("scores_oos") if lake.exists("scores_oos") else pd.DataFrame()
    return firms, feats, changes, scores


def redline_html(markup: str) -> str:
    s = html.escape(markup)
    s = re.sub(r"\[-(.*?)-\]", r"<del style='background:#fee2e2'>\1</del>", s)
    s = re.sub(r"\{\+(.*?)\+\}", r"<ins style='background:#dcfce7;text-decoration:none'>\1</ins>", s)
    return s


if not lake.exists("features"):
    st.error("No data yet. Run `redline run` first.")
    st.stop()

firms, feats, changes, scores = load()
st.title("Redline")
st.caption("What changed in a company's 10-K, and does it matter? Research and paper trading only.")
if (settings.truth_dir / "paragraphs.parquet").exists():
    st.warning("Synthetic demo universe: companies and filings are generated, not real.")

tab_firm, tab_portfolio = st.tabs(["Company", "Paper portfolio"])
with tab_firm:
    ticker = st.selectbox("Ticker", sorted(feats["ticker"].dropna().unique()))
    f = feats[feats["ticker"] == ticker].sort_values("effective_date")
    c1, c2 = st.columns([2, 1])
    with c1:
        st.subheader("Change score by filing")
        st.line_chart(f.set_index("effective_date")[["llm_score", "sim_cosine"]])
    with c2:
        st.subheader("Change mix")
        mix = f[[c for c in f.columns if c.startswith("cnt_")]].sum().rename(lambda c: c[4:])
        st.bar_chart(mix[mix > 0])
    acc = st.selectbox("Filing", f["accession"][::-1], format_func=lambda a: f"{a} (FY{int(f.set_index('accession').at[a, 'fiscal_year'])})")
    show_bp = st.checkbox("Show boilerplate", value=False)
    ch = changes[changes["accession"] == acc]
    if not show_bp:
        ch = ch[~ch["is_boilerplate"]]
    for r in ch.sort_values(["section", "position"]).itertuples():
        color = COLORS.get(r.label, "#111827")
        st.markdown(
            f"<div style='border-left:4px solid {color};padding:6px 12px;margin:8px 0'>"
            f"<b style='color:{color}'>{r.label}</b> · severity {r.severity} · Item {r.section} · {r.change_type}"
            f" · {r.source} ({r.confidence:.2f})<br>{redline_html(r.redline)}</div>", unsafe_allow_html=True)
    if len(scores):
        permno = f["permno"].dropna().iloc[0] if f["permno"].notna().any() else None
        hist = scores[scores["permno"] == permno]
        if len(hist):
            st.subheader("Out-of-sample model score")
            st.line_chart(hist.set_index("month")["score"])

with tab_portfolio:
    entries = PaperLedger(settings.ledger_path).entries()
    if not entries:
        st.info("No paper rebalances yet.")
    else:
        last = entries[-1]
        st.metric("Latest rebalance", last["asof"], f"{last['n_long']} long / {last['n_short']} short")
        w = pd.Series(last["weights"]).astype(float).rename("weight").to_frame()
        w.index = w.index.astype(int)
        w = w.join(firms.set_index("permno")[["ticker", "sector"]])
        st.subheader("Sector exposure (should be ~0)")
        st.bar_chart(w.groupby("sector")["weight"].sum())
        st.dataframe(w.sort_values("weight"))
