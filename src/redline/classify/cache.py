"""Label cache keyed by (paragraph hash, model version): nothing is paid for twice."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

DDL = """
CREATE TABLE IF NOT EXISTS labels (
  text_hash TEXT NOT NULL,
  model_version TEXT NOT NULL,
  label TEXT NOT NULL,
  severity INTEGER NOT NULL,
  confidence REAL NOT NULL,
  rationale TEXT,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (text_hash, model_version)
)"""


class LabelCache:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(path)
        self.con.execute(DDL)

    def get_many(self, hashes: list[str], model_version: str) -> pd.DataFrame:
        if not hashes:
            return pd.DataFrame(columns=["text_hash", "label", "severity", "confidence", "rationale"])
        out = []
        for i in range(0, len(hashes), 900):
            chunk = hashes[i:i + 900]
            q = ("SELECT text_hash, label, severity, confidence, rationale FROM labels "
                 f"WHERE model_version = ? AND text_hash IN ({','.join('?' * len(chunk))})")
            out.append(pd.read_sql_query(q, self.con, params=[model_version, *chunk]))
        return pd.concat(out, ignore_index=True)

    def put_many(self, rows: pd.DataFrame, model_version: str) -> None:
        self.con.executemany(
            "INSERT OR REPLACE INTO labels (text_hash, model_version, label, severity, confidence, rationale) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            [(r.text_hash, model_version, r.label, int(r.severity), float(r.confidence),
              getattr(r, "rationale", None)) for r in rows.itertuples(index=False)],
        )
        self.con.commit()
