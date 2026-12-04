"""Classifier evaluation on the held-out gold set: the model ladder."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from redline.taxonomy import CHANGE_CLASSES


def per_class(y_true, y_pred) -> pd.DataFrame:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=list(CHANGE_CLASSES),
                                                 zero_division=0)
    return pd.DataFrame({"class": CHANGE_CLASSES, "precision": p, "recall": r, "f1": f, "support": s})


def confusion(y_true, y_pred) -> pd.DataFrame:
    m = confusion_matrix(y_true, y_pred, labels=list(CHANGE_CLASSES))
    return pd.DataFrame(m, index=[f"true:{c}" for c in CHANGE_CLASSES],
                        columns=[f"pred:{c}" for c in CHANGE_CLASSES])


def ladder_row(name: str, y_true, y_pred, extra: dict | None = None) -> dict:
    return {"model": name,
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=list(CHANGE_CLASSES), zero_division=0)),
            "accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
            **(extra or {})}


def kappa(a, b) -> float:
    return float(cohen_kappa_score(a, b))
