"""Year-over-year paragraph alignment (Hungarian matching on cosine similarity) + redlines."""

from __future__ import annotations

import difflib
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from redline.diff.embed import Embedder, cosine_matrix
from redline.diff.similarity import section_similarities


@dataclass(frozen=True)
class Thresholds:
    unchanged: float = 0.80   # matched pairs at or above this are "unchanged"
    match: float = 0.30       # below this a "match" is really an add + a delete


def word_redline(old: str, new: str) -> str:
    """Inline redline: [-removed-] {+added+}."""
    a, b = old.split(), new.split()
    out: list[str] = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if op == "equal":
            out.extend(a[i1:i2])
        if op in ("delete", "replace"):
            out.append("[-" + " ".join(a[i1:i2]) + "-]")
        if op in ("insert", "replace"):
            out.append("{+" + " ".join(b[j1:j2]) + "+}")
    return " ".join(out)


def align_section(prev: pd.DataFrame, curr: pd.DataFrame, embedder: Embedder,
                  th: Thresholds) -> list[dict]:
    """prev/curr: paragraph rows (text, text_hash, position) for one section of two filings."""
    out: list[dict] = []
    prev_hashes = set(prev["text_hash"])
    curr_hashes = set(curr["text_hash"])
    p = prev[~prev["text_hash"].isin(curr_hashes)].reset_index(drop=True)
    c = curr[~curr["text_hash"].isin(prev_hashes)].reset_index(drop=True)
    matched_c: set[int] = set()
    matched_p: set[int] = set()
    if len(p) and len(c):
        sim = cosine_matrix(embedder.encode(c["text"].tolist()), embedder.encode(p["text"].tolist()))
        rows, cols = linear_sum_assignment(-sim)
        for i, j in zip(rows, cols, strict=True):
            s = float(sim[i, j])
            if s < th.match:
                continue
            matched_c.add(i)
            matched_p.add(j)
            if s >= th.unchanged:
                continue
            out.append({"change_type": "edited", "text": c.at[i, "text"],
                        "text_hash": c.at[i, "text_hash"], "prev_text": p.at[j, "text"],
                        "similarity": min(max(s, 0.0), 1.0),
                        "redline": word_redline(p.at[j, "text"], c.at[i, "text"]),
                        "position": int(c.at[i, "position"])})
    for i in range(len(c)):
        if i not in matched_c:
            out.append({"change_type": "added", "text": c.at[i, "text"], "text_hash": c.at[i, "text_hash"],
                        "prev_text": None, "similarity": 0.0, "redline": "{+" + c.at[i, "text"] + "+}",
                        "position": int(c.at[i, "position"])})
    for j in range(len(p)):
        if j not in matched_p:
            out.append({"change_type": "deleted", "text": p.at[j, "text"], "text_hash": p.at[j, "text_hash"],
                        "prev_text": p.at[j, "text"], "similarity": 0.0,
                        "redline": "[-" + p.at[j, "text"] + "-]", "position": int(p.at[j, "position"])})
    return out


def diff_filings(paragraphs: pd.DataFrame, pairs: pd.DataFrame, embedder: Embedder,
                 th: Thresholds = Thresholds()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """pairs: (accession, prev_accession). Returns (changes, section_similarity)."""
    by_acc = {a: g for a, g in paragraphs.groupby("accession", sort=False)}
    changes: list[dict] = []
    sims: list[dict] = []
    for acc, prev_acc in pairs[["accession", "prev_accession"]].itertuples(index=False):
        cur_doc, prev_doc = by_acc.get(acc), by_acc.get(prev_acc)
        if cur_doc is None or prev_doc is None:
            continue
        for section in sorted(set(cur_doc["section"]) | set(prev_doc["section"])):
            cs = cur_doc[cur_doc["section"] == section].sort_values("position")
            ps = prev_doc[prev_doc["section"] == section].sort_values("position")
            sims.append({"accession": acc, "section": section, "n_paragraphs": len(cs),
                         **section_similarities(" ".join(ps["text"]), " ".join(cs["text"]))})
            for rec in align_section(ps, cs, embedder, th):
                changes.append({"accession": acc, "prev_accession": prev_acc, "section": section, **rec})
    return pd.DataFrame(changes), pd.DataFrame(sims)


def tune_unchanged_threshold(similarity: np.ndarray, is_material: np.ndarray) -> tuple[float, float]:
    """Pick the cut that best separates material edits from cosmetic ones (max F1).
    Run on a labeled sample only, then freeze."""
    best = (0.8, -1.0)
    for t in np.linspace(0.5, 0.99, 50):
        pred = similarity < t
        tp = np.sum(pred & is_material)
        fp = np.sum(pred & ~is_material)
        fn = np.sum(~pred & is_material)
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > best[1]:
            best = (float(t), float(f1))
    return best
