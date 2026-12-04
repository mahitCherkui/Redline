"""The bottom rungs of the model ladder: keyword rules, then embeddings + logistic regression."""

from __future__ import annotations

import re

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from redline.taxonomy import CHANGE_CLASSES

RULES: list[tuple[str, re.Pattern[str]]] = [
    ("liquidity", re.compile(r"going concern|covenant|insufficient|liquidity|fund operations|acceleration", re.I)),
    ("accounting", re.compile(r"material weakness|restat|auditor|accounting firm|internal control", re.I)),
    ("litigation", re.compile(r"class action|lawsuit|subpoena|investigation|litigation|plaintiff|court", re.I)),
    ("concentration", re.compile(r"largest customer|single supplier|sole[- ]source|% of our (net )?revenue|rely on", re.I)),
    ("outlook_softening", re.compile(r"no longer expect|decline|weaken|soften|deteriorat|may not achieve", re.I)),
    ("boilerplate_update", re.compile(r"forward-looking statements|carefully consider the risks", re.I)),
]


def model_input(change_type: str, section: str, text: str) -> str:
    """The text every learned model sees: change type and section are part of the signal."""
    return f"__{change_type}__ __item{section}__ {text}"


class KeywordClassifier:
    name = "keyword_rules"

    def predict_one(self, change_type: str, section: str, text: str) -> str:
        if change_type == "deleted":
            return "removed_risk"
        for label, pat in RULES:
            if pat.search(text):
                return label
        return "new_risk"

    def predict(self, change_types, sections, texts) -> np.ndarray:
        return np.array([self.predict_one(c, s, t) for c, s, t in zip(change_types, sections, texts, strict=True)])


class EmbeddingLogReg:
    """Dense LSA embeddings (TF-IDF -> 128-d SVD) + multinomial logistic regression."""

    name = "embeddings_logreg"

    def __init__(self, dim: int = 128, seed: int = 0):
        self.pipe = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 1), min_df=2, sublinear_tf=True),
            TruncatedSVD(n_components=dim, random_state=seed),
            LogisticRegression(max_iter=2000, C=2.0),
        )

    def fit(self, texts: list[str], labels: list[str]) -> EmbeddingLogReg:
        n_comp = min(self.pipe.steps[1][1].n_components, max(2, len(texts) // 4))
        self.pipe.steps[1][1].n_components = n_comp
        self.pipe.fit(texts, labels)
        return self

    def predict(self, texts: list[str]) -> np.ndarray:
        return self.pipe.predict(texts)


def label_index(labels) -> np.ndarray:
    lookup = {c: i for i, c in enumerate(CHANGE_CLASSES)}
    return np.array([lookup[x] for x in labels])
