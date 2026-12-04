"""Lazy Prices baseline similarity measures between a section and its prior-year version."""

from __future__ import annotations

import difflib
import math
from collections import Counter

from redline.text import tokens


def cosine_tf(a: str, b: str) -> float:
    """Cosine similarity of raw term-frequency vectors (Cohen, Malloy & Nguyen's main measure)."""
    ca, cb = Counter(tokens(a)), Counter(tokens(b))
    if not ca or not cb:
        return float("nan")
    dot = sum(v * cb.get(k, 0) for k, v in ca.items())
    na = math.sqrt(sum(v * v for v in ca.values()))
    nb = math.sqrt(sum(v * v for v in cb.values()))
    return dot / (na * nb)


def jaccard(a: str, b: str) -> float:
    sa, sb = set(tokens(a)), set(tokens(b))
    if not sa and not sb:
        return float("nan")
    return len(sa & sb) / len(sa | sb)


def edit_similarity(a: str, b: str) -> float:
    """1 - normalized word-level edit distance, via difflib's matching-block ratio."""
    ta, tb = tokens(a), tokens(b)
    if not ta and not tb:
        return float("nan")
    return difflib.SequenceMatcher(a=ta, b=tb, autojunk=False).ratio()


def section_similarities(prev: str, curr: str) -> dict[str, float]:
    return {"sim_cosine": cosine_tf(prev, curr), "sim_jaccard": jaccard(prev, curr),
            "sim_edit": edit_similarity(prev, curr)}
