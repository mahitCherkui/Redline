"""Cross-firm boilerplate detection with MinHash + LSH (numpy only).

A paragraph is boilerplate when near-duplicates of it appear in the filings of a large share
of *other* firms in the same fiscal year: generic legal text every company copies.
"""

from __future__ import annotations

import zlib
from collections import defaultdict

import numpy as np
import pandas as pd

from redline.text import tokens

_PRIME = (1 << 61) - 1


class MinHasher:
    def __init__(self, num_perm: int = 64, shingle: int = 5, seed: int = 1):
        rng = np.random.default_rng(seed)
        self.a = rng.integers(1, _PRIME, num_perm, dtype=np.uint64)
        self.b = rng.integers(0, _PRIME, num_perm, dtype=np.uint64)
        self.k = shingle
        self.num_perm = num_perm

    def signature(self, text: str) -> np.ndarray:
        t = tokens(text)
        sh = {" ".join(t[i:i + self.k]) for i in range(max(len(t) - self.k + 1, 1))}
        h = np.array([zlib.crc32(s.encode()) for s in sh], dtype=np.uint64)
        # (a*h + b) mod p, vectorized over shingles x permutations
        vals = (np.outer(h, self.a) + self.b) % np.uint64(_PRIME)
        return vals.min(axis=0)


def lsh_buckets(sigs: np.ndarray, bands: int = 8) -> list[list[tuple]]:
    rows = sigs.shape[1] // bands
    return [[(b, sig[b * rows:(b + 1) * rows].tobytes()) for b in range(bands)] for sig in sigs]


def flag_boilerplate(paragraphs: pd.DataFrame, min_firm_share: float = 0.25,
                     hasher: MinHasher | None = None) -> set[str]:
    """paragraphs: (cik, fiscal_year, text, text_hash). Returns boilerplate text_hashes."""
    hasher = hasher or MinHasher()
    uniq = paragraphs.drop_duplicates("text_hash")[["text_hash", "text"]].reset_index(drop=True)
    sigs = np.vstack([hasher.signature(t) for t in uniq["text"]])
    buckets_of = dict(zip(uniq["text_hash"], lsh_buckets(sigs), strict=True))
    flagged: set[str] = set()
    for _, year in paragraphs.groupby("fiscal_year"):
        n_firms = year["cik"].nunique()
        firms_in_bucket: dict[tuple, set[int]] = defaultdict(set)
        rows = year.drop_duplicates(["cik", "text_hash"])
        for cik, h in zip(rows["cik"], rows["text_hash"], strict=True):
            for key in buckets_of[h]:
                firms_in_bucket[key].add(cik)
        for h in rows["text_hash"].unique():
            reach = max(len(firms_in_bucket[key]) for key in buckets_of[h])
            if reach >= max(3, min_firm_share * n_firms):
                flagged.add(h)
    return flagged
