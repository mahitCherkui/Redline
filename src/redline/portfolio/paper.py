"""Live paper portfolio: an append-only ledger. Never backfilled, never trades real money."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


class BackfillError(RuntimeError):
    pass


@dataclass
class PaperLedger:
    path: Path

    def entries(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]

    def last_asof(self) -> str | None:
        e = self.entries()
        return e[-1]["asof"] if e else None

    def rebalance(self, asof: pd.Timestamp, weights: pd.Series, scores: pd.DataFrame,
                  model_version: str) -> dict:
        """Record one decision. Refuses to write a date at or before the last one, or to use a
        score whose filing became public after `asof`."""
        last = self.last_asof()
        if last is not None and pd.Timestamp(asof) <= pd.Timestamp(last):
            raise BackfillError(f"ledger already has {last}; refusing to backfill {asof.date()}")
        if "effective_date" in scores and (scores["effective_date"] > asof).any():
            raise BackfillError("scores include filings that were not public at the decision time")
        entry = {
            "asof": str(pd.Timestamp(asof).date()),
            "decided_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_commit": git_commit(),
            "model_version": model_version,
            "n_long": int((weights > 0).sum()),
            "n_short": int((weights < 0).sum()),
            "weights": {str(k): round(float(v), 6) for k, v in weights.items() if abs(v) > 1e-6},
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as fh:
            fh.write(json.dumps(entry) + "\n")
        return entry

    def performance(self, monthly: pd.DataFrame) -> pd.DataFrame:
        """Mark each decision to the following month's realized returns."""
        rows = []
        for e in self.entries():
            month = pd.Period(e["asof"], "M") + 1
            r = monthly[monthly["month"] == month].set_index("permno")["ret"]
            w = pd.Series({int(k): v for k, v in e["weights"].items()})
            if r.empty:
                continue
            rows.append({"asof": e["asof"], "month": str(month),
                         "ret": float((w * r.reindex(w.index).fillna(0)).sum() / max(w.abs().sum() / 2, 1e-9))})
        return pd.DataFrame(rows)
