"""Filing-level features and the point-in-time monthly research panel."""

from __future__ import annotations

import numpy as np
import pandas as pd

from redline.taxonomy import CHANGE_CLASSES, SIGNAL_WEIGHTS

SIM_FEATURES = ["sim_cosine", "sim_jaccard", "sim_edit", "changed_share"]
# Model inputs from the classifier: severity mass per change type, the prior-weighted composite
# and its year-over-year change. cnt_* and share_* are kept in the feature table for analysis
# but left out of the model: with them the 26 collinear inputs overfit noisy monthly returns.
LLM_FEATURES = [f"sev_{c}" for c in CHANGE_CLASSES] + ["llm_score", "d_llm_score"]
DESCRIPTIVE_FEATURES = [f"cnt_{c}" for c in CHANGE_CLASSES] + [f"share_{c}" for c in CHANGE_CLASSES]
CONTROLS = ["size", "book_to_market", "momentum", "reversal"]


def filing_features(filings: pd.DataFrame, paragraphs: pd.DataFrame, changes: pd.DataFrame,
                    labels: pd.DataFrame, section_sims: pd.DataFrame) -> pd.DataFrame:
    """filings: accession, cik, permno, effective_date, fiscal_year, form, prev_accession.
    labels: text_hash -> label, severity (from routing: student or teacher)."""
    f = filings.set_index("accession")
    doc_len = paragraphs.assign(n=paragraphs["text"].str.len()).groupby("accession")["n"].sum()

    # similarity baselines: length-weighted over sections
    s = section_sims.copy()
    s["w"] = s["n_paragraphs"].clip(lower=1)
    sim = s.groupby("accession").apply(
        lambda g: pd.Series({c: np.average(g[c].fillna(1.0), weights=g["w"])
                             for c in ["sim_cosine", "sim_jaccard", "sim_edit"]}),
        include_groups=False)

    ch = changes.merge(labels[["text_hash", "label", "severity"]], on="text_hash", how="left")
    ch["label"] = ch["label"].fillna("boilerplate_update")
    ch["severity"] = ch["severity"].fillna(1).astype(int)
    ch["chars"] = ch["text"].str.len()

    counts = ch.pivot_table(index="accession", columns="label", values="text_hash",
                            aggfunc="count", fill_value=0)
    sev = ch.pivot_table(index="accession", columns="label", values="severity",
                         aggfunc="sum", fill_value=0)
    chars = ch.pivot_table(index="accession", columns="label", values="chars",
                           aggfunc="sum", fill_value=0)
    kinds = ch.pivot_table(index="accession", columns="change_type", values="text_hash",
                           aggfunc="count", fill_value=0)

    out = pd.DataFrame(index=f.index)
    for c in CHANGE_CLASSES:
        out[f"cnt_{c}"] = counts.get(c, pd.Series(dtype=float)).reindex(out.index).fillna(0)
        out[f"sev_{c}"] = sev.get(c, pd.Series(dtype=float)).reindex(out.index).fillna(0)
        out[f"share_{c}"] = (chars.get(c, pd.Series(dtype=float)).reindex(out.index).fillna(0)
                             / doc_len.reindex(out.index).replace(0, np.nan)).fillna(0)
    for k in ("added", "deleted", "edited"):
        out[f"n_{k}"] = kinds.get(k, pd.Series(dtype=float)).reindex(out.index).fillna(0)
    total_chars = ch.groupby("accession")["chars"].sum().reindex(out.index).fillna(0)
    out["changed_share"] = (total_chars / doc_len.reindex(out.index).replace(0, np.nan)).fillna(0)
    out = out.join(sim)
    out["llm_score"] = sum(SIGNAL_WEIGHTS[c] * out[f"sev_{c}"] for c in CHANGE_CLASSES)
    out = out.join(f[["cik", "permno", "effective_date", "fiscal_year", "form", "prev_accession"]])
    # only filings with a prior-year comparison carry a signal
    out = out[out["prev_accession"].notna() & out["sim_cosine"].notna()].copy()
    out = out.sort_values(["cik", "effective_date"])
    out["d_llm_score"] = out.groupby("cik")["llm_score"].diff().fillna(0.0)
    return out.reset_index().rename(columns={"index": "accession"})


def rank_normalize(df: pd.DataFrame, cols: list[str], by: str = "month") -> pd.DataFrame:
    """Cross-sectional percentile rank in [-0.5, 0.5] each month (robust to outliers/scale)."""
    out = df.copy()
    for c in cols:
        out[c] = out.groupby(by)[c].rank(pct=True) - 0.5
    return out


def monthly_panel(features: pd.DataFrame, monthly: pd.DataFrame, firms: pd.DataFrame,
                  max_age_days: int = 92) -> pd.DataFrame:
    """For each month-end and firm, the latest filing already public at month-end and at most
    `max_age_days` old, plus next-month return (the label) and standard controls."""
    m = monthly.sort_values(["permno", "month"]).copy()
    m["month_end"] = m["month"].dt.to_timestamp(how="end").dt.normalize()
    g = m.groupby("permno")
    m["ret_fwd1"] = g["ret"].shift(-1)
    m["size"] = np.log(m["mcap"])
    m["reversal"] = m["ret"]
    m["momentum"] = np.expm1(g["ret"].transform(lambda r: np.log1p(r).shift(1).rolling(11).sum()))
    for h in (2, 3, 6, 12):
        fwd = sum(np.log1p(g["ret"].shift(-k)) for k in range(1, h + 1))
        m[f"ret_fwd{h}"] = np.expm1(fwd)

    feats = features.dropna(subset=["permno"]).copy()
    feats["permno"] = feats["permno"].astype(int)
    feats = feats.sort_values("effective_date")
    m = m.sort_values("month_end")
    panel = pd.merge_asof(m, feats, left_on="month_end", right_on="effective_date",
                          by="permno", direction="backward")
    age = (panel["month_end"] - panel["effective_date"]).dt.days
    panel = panel[(age >= 0) & (age <= max_age_days)].copy()
    panel = panel.merge(firms[["permno", "sector", "book_to_market"]], on="permno", how="left")
    return panel.sort_values(["month", "permno"]).reset_index(drop=True)
