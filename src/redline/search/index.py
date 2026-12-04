"""Hybrid retrieval over changed paragraphs: BM25 + dense vectors, reciprocal-rank fusion,
then a reranker.

Dense vectors: TF-IDF by default; a sentence-transformers model when installed. In production
the dense side lives in Postgres/pgvector (infra/sql/schema.sql); this in-process index has the
same interface for local use and tests.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd

from redline.diff.embed import TfidfEmbedder, cosine_matrix
from redline.text import tokens

STOP = {"the", "a", "an", "of", "and", "or", "to", "in", "on", "for", "which", "what", "who",
        "companies", "company", "this", "that", "their", "our", "we", "did", "do", "does",
        "added", "add", "quarter", "year", "any", "with", "is", "are", "was", "were"}


class BM25:
    """Okapi BM25 precomputed as a sparse doc x term weight matrix: a query is a column sum."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        from scipy.sparse import csr_matrix

        vocab: dict[str, int] = {}
        rows, cols, vals = [], [], []
        for i, d in enumerate(docs):
            for t, f in Counter(d).items():
                rows.append(i)
                cols.append(vocab.setdefault(t, len(vocab)))
                vals.append(f)
        n = len(docs)
        tf = csr_matrix((vals, (rows, cols)), shape=(n, len(vocab)), dtype=float)
        lengths = np.asarray(tf.sum(axis=1)).ravel()
        avg = lengths.mean() if n else 1.0
        df = np.bincount(cols, minlength=len(vocab))
        idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
        tf = tf.tocoo()
        norm = k1 * (1 - b + b * lengths[tf.row] / avg)
        w = idf[tf.col] * tf.data * (k1 + 1) / (tf.data + norm)
        self.W = csr_matrix((w, (tf.row, tf.col)), shape=tf.shape).tocsc()
        self.vocab = vocab

    def scores(self, query: list[str]) -> np.ndarray:
        ids = [self.vocab[t] for t in set(query) if t in self.vocab]
        if not ids:
            return np.zeros(self.W.shape[0])
        return np.asarray(self.W[:, ids].sum(axis=1)).ravel()


def rrf(rankings: list[np.ndarray], k: int = 60) -> np.ndarray:
    """Reciprocal-rank fusion of several ranked index lists."""
    score: dict[int, float] = {}
    for ranking in rankings:
        for r, idx in enumerate(ranking):
            score[int(idx)] = score.get(int(idx), 0.0) + 1.0 / (k + r + 1)
    return np.array(sorted(score, key=score.__getitem__, reverse=True))


class LexicalReranker:
    """Fallback reranker: share of query terms covered, with a phrase bonus."""

    def score(self, query: str, texts: list[str]) -> np.ndarray:
        q = [t for t in tokens(query) if t not in STOP]
        out = []
        for t in texts:
            tt = set(tokens(t))
            cover = sum(1 for w in q if w in tt) / max(len(q), 1)
            out.append(cover + (0.5 if query.lower() in t.lower() else 0.0))
        return np.array(out)


class CrossEncoderReranker:
    def __init__(self, model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model)

    def score(self, query: str, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.predict([(query, t) for t in texts]))


@dataclass
class SearchIndex:
    docs: pd.DataFrame  # text, text_hash, accession, ticker, fiscal_year, section, label, severity, ...

    def __post_init__(self) -> None:
        self.docs = self.docs.reset_index(drop=True)
        self.bm25 = BM25([[t for t in tokens(x) if t not in STOP] for x in self.docs["text"]])
        self.embedder = TfidfEmbedder().fit(self.docs["text"].tolist())
        self.vectors = self.embedder.encode(self.docs["text"].tolist())
        self.reranker: CrossEncoderReranker | LexicalReranker
        try:
            self.reranker = CrossEncoderReranker()
        except Exception:  # sentence-transformers not installed / no model download
            self.reranker = LexicalReranker()

    def search(self, query: str, k: int = 10, label: str | None = None,
               fiscal_year: int | None = None, candidates: int = 100) -> pd.DataFrame:
        mask = np.ones(len(self.docs), dtype=bool)
        if label:
            mask &= (self.docs["label"] == label).to_numpy()
        if fiscal_year:
            mask &= (self.docs["fiscal_year"] == fiscal_year).to_numpy()
        if not mask.any():
            return self.docs.iloc[0:0]
        q_tokens = [t for t in tokens(query) if t not in STOP]
        bm = self.bm25.scores(q_tokens)
        dense = cosine_matrix(self.embedder.encode([query]), self.vectors).ravel()
        bm[~mask] = -np.inf
        dense[~mask] = -np.inf
        lists = [np.argsort(-bm)[:candidates], np.argsort(-dense)[:candidates]]
        fused = [i for i in rrf(lists) if mask[i]][:candidates]
        cand = self.docs.iloc[fused].copy()
        cand["rerank_score"] = self.reranker.score(query, cand["text"].tolist())
        cand["bm25"] = bm[fused]
        cand["dense"] = dense[fused]
        return cand.sort_values("rerank_score", ascending=False).head(k)
