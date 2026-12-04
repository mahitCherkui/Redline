"""pandera schemas + pipeline data checks. Every stage validates its output before writing."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd
import pandera.pandas as pa

from redline.taxonomy import CHANGE_CLASSES

log = logging.getLogger(__name__)

FilingsIndexSchema = pa.DataFrameSchema(
    {
        "cik": pa.Column(int, pa.Check.gt(0)),
        "accession": pa.Column(str, pa.Check.str_matches(r"^\d{10}-\d{2}-\d{6}$"), unique=True),
        "form": pa.Column(str, pa.Check.isin(["10-K", "10-Q", "10-K405", "10-KT"])),
        "accepted_at": pa.Column("datetime64[ns]"),
        "period_end": pa.Column("datetime64[ns]"),
    },
    checks=[pa.Check(lambda d: (d["accepted_at"] > d["period_end"]).all(),
                     error="acceptance must come after period end (point-in-time)")],
    strict=False,
)

ParagraphSchema = pa.DataFrameSchema(
    {
        "accession": pa.Column(str),
        "section": pa.Column(str, pa.Check.isin(["1A", "3", "7"])),
        "position": pa.Column(int, pa.Check.ge(0)),
        "text": pa.Column(str, pa.Check.str_length(min_value=40)),
        "text_hash": pa.Column(str, pa.Check.str_length(40, 40)),
    },
    strict=False,
)

ChangeSchema = pa.DataFrameSchema(
    {
        "accession": pa.Column(str),
        "prev_accession": pa.Column(str),
        "section": pa.Column(str),
        "change_type": pa.Column(str, pa.Check.isin(["added", "deleted", "edited"])),
        "similarity": pa.Column(float, pa.Check.in_range(-1e-6, 1 + 1e-6), nullable=True),
        "text": pa.Column(str),
    },
    strict=False,
)

LabelSchema = pa.DataFrameSchema(
    {
        "text_hash": pa.Column(str),
        "label": pa.Column(str, pa.Check.isin(list(CHANGE_CLASSES))),
        "severity": pa.Column(int, pa.Check.in_range(1, 5)),
        "confidence": pa.Column(float, pa.Check.in_range(0, 1)),
        "source": pa.Column(str, pa.Check.isin(["student", "teacher", "cache"])),
    },
    strict=False,
)

FeatureSchema = pa.DataFrameSchema(
    {
        "accession": pa.Column(str, unique=True),
        "permno": pa.Column("float64", nullable=True, coerce=True),
        "effective_date": pa.Column("datetime64[ns]"),
    },
    strict=False,
)


@dataclass
class DataQualityReport:
    stage: str
    rows: int
    issues: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues


def quality_checks(stage: str, df: pd.DataFrame, *, min_rows: int = 1,
                   max_null_rate: float = 0.05, key: str | None = None,
                   length_col: str | None = None) -> DataQualityReport:
    """Row counts, null rates, duplicates and length outliers; logged and returned."""
    rep = DataQualityReport(stage, len(df))
    if len(df) < min_rows:
        rep.issues.append(f"row count {len(df)} < {min_rows}")
    if len(df):
        null_rates = df.isna().mean()
        for col, rate in null_rates.items():
            if rate > max_null_rate:
                rep.issues.append(f"null rate {col}={rate:.1%}")
        if key and df[key].duplicated().any():
            rep.issues.append(f"{int(df[key].duplicated().sum())} duplicate {key}")
        if length_col:
            lengths = df[length_col].str.len()
            z = (lengths - lengths.mean()) / (lengths.std() or 1)
            n_out = int((z.abs() > 6).sum())
            if n_out:
                rep.issues.append(f"{n_out} {length_col} length outliers (|z|>6)")
    level = logging.INFO if rep.ok else logging.WARNING
    log.log(level, "dq stage=%s rows=%d issues=%s", stage, rep.rows, rep.issues)
    return rep
