"""Distilled student classifier.

Default student (CPU, seconds to train): word 1-2gram + char 3-5gram TF-IDF into a
multinomial logistic regression, temperature-scaled, plus a ridge severity head. It is trained
on *teacher* labels only, never on the gold set.

For the transformer student the plan calls for (DeBERTa-v3 head, or a 7-8B model with
LoRA/QLoRA through PEFT), see `redline.classify.hf_student`; it exposes the same
`predict_proba` interface so routing and evaluation do not change.
"""

from __future__ import annotations

import hashlib
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import train_test_split

from redline.classify.baselines import label_index
from redline.classify.calibration import (
    apply_temperature,
    expected_calibration_error,
    fit_temperature,
)
from redline.taxonomy import CHANGE_CLASSES


@dataclass
class Student:
    C: float = 8.0
    seed: int = 0
    temperature: float = 1.0
    version: str = ""
    metrics: dict = field(default_factory=dict)

    def _features(self, texts: list[str], fit: bool = False):
        if fit:
            self.word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
            self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                                        sublinear_tf=True, max_features=60_000)
            return hstack([self.word.fit_transform(texts), self.char.fit_transform(texts)]).tocsr()
        return hstack([self.word.transform(texts), self.char.transform(texts)]).tocsr()

    def fit(self, texts: list[str], labels: list[str], severities: list[int]) -> Student:
        y = label_index(labels)
        idx_tr, idx_val = train_test_split(np.arange(len(texts)), test_size=0.15,
                                           random_state=self.seed, stratify=y)
        X = self._features(texts, fit=True)
        self.clf = LogisticRegression(C=self.C, max_iter=3000, class_weight="balanced")
        self.clf.fit(X[idx_tr], y[idx_tr])
        val_logits = self._full_logits(X[idx_val])
        raw_ece = expected_calibration_error(apply_temperature(val_logits, 1.0), y[idx_val])
        self.temperature = fit_temperature(val_logits, y[idx_val])
        cal_ece = expected_calibration_error(apply_temperature(val_logits, self.temperature), y[idx_val])
        self.clf.fit(X, y)  # refit on all teacher labels; T stays from the held-out split
        self.sev = Ridge(alpha=1.0).fit(X, np.asarray(severities, dtype=float))
        digest = hashlib.sha1("".join(sorted(texts)[:2000]).encode()).hexdigest()[:8]
        self.version = f"student-tfidf-lr:C{self.C}:{digest}"
        self.metrics = {"val_ece_before_T": raw_ece, "val_ece_after_T": cal_ece,
                        "temperature": self.temperature, "n_train": len(texts)}
        return self

    def _full_logits(self, X) -> np.ndarray:
        """Logits over all taxonomy classes, even ones absent from training (very negative),
        and for the 2-class case where sklearn returns a single column."""
        d = self.clf.decision_function(X)
        if d.ndim == 1:
            d = np.column_stack([-d / 2, d / 2])
        full = np.full((d.shape[0], len(CHANGE_CLASSES)), -1e4)
        full[:, self.clf.classes_] = d
        return full

    def logits(self, texts: list[str]) -> np.ndarray:
        return self._full_logits(self._features(texts))

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return apply_temperature(self.logits(texts), self.temperature)

    def predict(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """-> (labels, severities, confidence)"""
        X = self._features(texts)
        probs = apply_temperature(self._full_logits(X), self.temperature)
        labels = np.array(CHANGE_CLASSES)[probs.argmax(axis=1)]
        sev = np.clip(np.rint(self.sev.predict(X)), 1, 5).astype(int)
        return labels, sev, probs.max(axis=1)

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(self))
        return path

    @staticmethod
    def load(path: Path) -> Student:
        return pickle.loads(path.read_bytes())
