"""Parquet data lake + DuckDB query layer.

Layout (under REDLINE_DATA_DIR/lake):
  raw/<cik>/<accession>.html           source documents
  filings_index.parquet                one row per filing, keyed on acceptance timestamp
  reference/{entity_map,firms}.parquet
  market/{daily_returns,factors_daily}.parquet
  paragraphs/fiscal_year=YYYY/form=10-K/*.parquet   (hive-partitioned)
  changes.parquet, labels.parquet, features.parquet, scores.parquet
"""

from __future__ import annotations

import os
from pathlib import Path

import duckdb
import pandas as pd

TABLES = {
    "filings_index": "filings_index.parquet",
    "entity_map": "reference/entity_map.parquet",
    "firms": "reference/firms.parquet",
    "daily_returns": "market/daily_returns.parquet",
    "factors_daily": "market/factors_daily.parquet",
    "filings": "filings.parquet",
    "changes": "changes.parquet",
    "labels": "labels.parquet",
    "features": "features.parquet",
    "scores": "scores.parquet",
}


class Lake:
    def __init__(self, root: Path):
        self.root = root

    def path(self, name: str) -> Path:
        return self.root / TABLES.get(name, f"{name}.parquet")

    def write(self, name: str, df: pd.DataFrame) -> Path:
        p = self.path(name)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".parquet.tmp")
        df.to_parquet(tmp, index=False)
        os.replace(tmp, p)  # atomic: readers see the old file or the new one, never a partial write
        return p

    def read(self, name: str) -> pd.DataFrame:
        return pd.read_parquet(self.path(name))

    def exists(self, name: str) -> bool:
        return self.path(name).exists()

    def write_partitioned(self, name: str, df: pd.DataFrame, cols: list[str]) -> Path:
        p = self.root / name
        df.to_parquet(p, index=False, partition_cols=cols, existing_data_behavior="delete_matching")
        return p

    def read_partitioned(self, name: str) -> pd.DataFrame:
        return pd.read_parquet(self.root / name)

    def duck(self) -> duckdb.DuckDBPyConnection:
        """In-memory DuckDB with a view per lake table, for SQL exploration and the API."""
        con = duckdb.connect()
        for name in TABLES:
            p = self.path(name)
            if p.exists():
                con.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet('{p.as_posix()}')")
        para = self.root / "paragraphs"
        if para.exists():
            con.execute(
                f"CREATE VIEW paragraphs AS SELECT * FROM read_parquet('{para.as_posix()}/**/*.parquet', hive_partitioning=true)"
            )
        return con
