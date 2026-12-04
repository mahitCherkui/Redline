"""Paragraph embedders.

- `TfidfEmbedder` (default, CPU, no downloads): word 1-2gram TF-IDF, L2-normalized. Good
  enough for aligning near-identical paragraphs year over year.
- `SentenceTransformerEmbedder` (`pip install -e .[nlp]`): bge / e5 family, the plan's choice
  for real filings where rewording is semantic rather than lexical.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


class Embedder(Protocol):
    name: str

    def fit(self, corpus: list[str]) -> Embedder: ...

    def encode(self, texts: list[str]) -> np.ndarray: ...


class TfidfEmbedder:
    name = "tfidf-1-2gram"

    def __init__(self, max_features: int = 50_000):
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=max_features,
                                   sublinear_tf=True, stop_words="english")

    def fit(self, corpus: list[str]) -> TfidfEmbedder:
        self.vec.fit(corpus)
        return self

    def encode(self, texts: list[str]):  # returns sparse, L2-normalized rows
        return normalize(self.vec.transform(texts))


class SentenceTransformerEmbedder:
    def __init__(self, model: str = "BAAI/bge-small-en-v1.5", batch_size: int = 64):
        from sentence_transformers import SentenceTransformer  # optional dependency

        self.name = model
        self.model = SentenceTransformer(model)
        self.batch_size = batch_size

    def fit(self, corpus: list[str]) -> SentenceTransformerEmbedder:
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                 show_progress_bar=False)


def get_embedder(kind: str = "tfidf") -> Embedder:
    if kind == "tfidf":
        return TfidfEmbedder()
    return SentenceTransformerEmbedder(kind)


def cosine_matrix(a, b) -> np.ndarray:
    s = a @ b.T
    return s.toarray() if hasattr(s, "toarray") else np.asarray(s)
