"""Monitoring: classifier drift, missing filings, data-validation failures, alerting."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from redline.taxonomy import CHANGE_CLASSES

log = logging.getLogger("redline.monitor")


@dataclass
class Alert:
    severity: str   # "warn" | "page"
    check: str
    message: str


def psi(expected: pd.Series, actual: pd.Series, eps: float = 1e-4) -> float:
    """Population stability index between two categorical distributions (shares)."""
    e = expected.reindex(CHANGE_CLASSES).fillna(0) + eps
    a = actual.reindex(CHANGE_CLASSES).fillna(0) + eps
    e, a = e / e.sum(), a / a.sum()
    return float(((a - e) * np.log(a / e)).sum())


def class_mix_drift(reference_labels: pd.Series, recent_labels: pd.Series) -> dict:
    ref = reference_labels.value_counts(normalize=True)
    cur = recent_labels.value_counts(normalize=True)
    return {"psi": psi(ref, cur),
            "reference_mix": ref.round(4).to_dict(), "recent_mix": cur.round(4).to_dict()}


def missing_filings(filings: pd.DataFrame, asof: pd.Timestamp, grace_days: int = 30,
                    delisted: pd.Series | None = None) -> pd.DataFrame:
    """Firms whose next annual filing is overdue: last 10-K + 365d + grace < asof."""
    last = filings[filings["form"] == "10-K"].groupby("cik")["accepted_at"].max()
    due = last + pd.Timedelta(days=365 + grace_days)
    overdue = due[(due < asof) & (last > asof - pd.Timedelta(days=800))]
    out = overdue.rename("due_by").reset_index()
    if delisted is not None:
        out = out[~out["cik"].isin(delisted.dropna().index)]
    return out


def evaluate(drift: dict, mean_conf_ref: float, mean_conf_recent: float, missing: pd.DataFrame,
             dq_issues: list[str], psi_warn: float = 0.1, psi_page: float = 0.25) -> list[Alert]:
    alerts: list[Alert] = []
    if drift["psi"] >= psi_page:
        alerts.append(Alert("page", "class_mix_drift", f"PSI {drift['psi']:.3f} >= {psi_page}"))
    elif drift["psi"] >= psi_warn:
        alerts.append(Alert("warn", "class_mix_drift", f"PSI {drift['psi']:.3f} >= {psi_warn}"))
    if mean_conf_recent < mean_conf_ref - 0.05:
        alerts.append(Alert("warn", "confidence_drop",
                            f"student mean confidence {mean_conf_recent:.3f} vs {mean_conf_ref:.3f} at training"))
    if len(missing):
        alerts.append(Alert("warn", "missing_filings", f"{len(missing)} firms overdue for their 10-K"))
    for issue in dq_issues:
        alerts.append(Alert("page", "data_validation", issue))
    return alerts


def dispatch(alerts: list[Alert]) -> None:
    """Log every alert; POST to REDLINE_ALERT_WEBHOOK (e.g. a Slack incoming webhook) if set."""
    for a in alerts:
        (log.error if a.severity == "page" else log.warning)("ALERT %s %s: %s", a.severity, a.check, a.message)
    url = os.environ.get("REDLINE_ALERT_WEBHOOK")
    if url and alerts:
        import httpx

        text = "\n".join(f"[{a.severity}] {a.check}: {a.message}" for a in alerts)
        try:
            httpx.post(url, json={"text": f"Redline alerts\n{text}"}, timeout=10)
        except httpx.HTTPError as exc:
            log.error("alert webhook failed: %s", exc)


def to_json(alerts: list[Alert]) -> str:
    return json.dumps([asdict(a) for a in alerts], indent=2)
