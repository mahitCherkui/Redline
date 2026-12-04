"""Confidence routing: the student keeps confident paragraphs, the rest escalate to the teacher."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def routing_curve(student_pred: np.ndarray, student_conf: np.ndarray, teacher_pred: np.ndarray,
                  y_true: np.ndarray, teacher_cost: float, paragraphs_per_filing: float,
                  thresholds: np.ndarray | None = None) -> pd.DataFrame:
    """Accuracy/cost trade-off on the gold set for each confidence threshold."""
    thresholds = np.linspace(0.0, 1.0, 21) if thresholds is None else thresholds
    rows = []
    for t in thresholds:
        escalate = student_conf < t
        final = np.where(escalate, teacher_pred, student_pred)
        share = float(escalate.mean())
        rows.append({
            "threshold": float(t),
            "share_to_teacher": share,
            "macro_f1": float(f1_score(y_true, final, average="macro")),
            "accuracy": float((final == y_true).mean()),
            "cost_per_filing_usd": share * teacher_cost * paragraphs_per_filing,
        })
    return pd.DataFrame(rows)


def route(conf: np.ndarray, threshold: float) -> np.ndarray:
    """Boolean mask of paragraphs to send to the teacher."""
    return conf < threshold
