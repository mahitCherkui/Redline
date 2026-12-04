"""Runtime settings, read from environment variables with safe local defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    reports_dir: Path
    seed: int
    # EDGAR requires a declared User-Agent ("Name contact@example.com"). No default on purpose.
    sec_user_agent: str | None
    sec_max_rps: float
    teacher_model: str
    student_confidence_threshold: float
    api_keys: tuple[str, ...]
    redis_url: str | None
    rate_limit_rps: float = 10.0
    rate_limit_burst: int = 20

    @property
    def lake(self) -> Path:
        return self.data_dir / "lake"

    @property
    def raw_dir(self) -> Path:
        return self.lake / "raw"

    @property
    def truth_dir(self) -> Path:
        # Only exists for the synthetic universe: ground-truth labels used for the gold set
        # and the simulated teacher. Real runs never read this.
        return self.data_dir / "truth"

    @property
    def cache_db(self) -> Path:
        return self.data_dir / "cache.sqlite"

    @property
    def runs_dir(self) -> Path:
        return self.data_dir / "runs"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def ledger_path(self) -> Path:
        return self.data_dir / "paper_ledger.jsonl"

    def ensure_dirs(self) -> None:
        for p in (self.lake, self.raw_dir, self.truth_dir, self.runs_dir, self.models_dir,
                  self.reports_dir):
            p.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    keys = os.environ.get("REDLINE_API_KEYS", "dev-key")
    return Settings(
        data_dir=Path(os.environ.get("REDLINE_DATA_DIR", "data")).resolve(),
        reports_dir=Path(os.environ.get("REDLINE_REPORTS_DIR", "reports")).resolve(),
        seed=int(os.environ.get("REDLINE_SEED", "7")),
        sec_user_agent=os.environ.get("SEC_USER_AGENT"),
        sec_max_rps=float(os.environ.get("SEC_MAX_RPS", "10")),
        teacher_model=os.environ.get("REDLINE_TEACHER_MODEL", "claude-opus-5-5"),
        student_confidence_threshold=float(os.environ.get("REDLINE_ROUTE_THRESHOLD", "0.7")),
        api_keys=tuple(k.strip() for k in keys.split(",") if k.strip()),
        redis_url=os.environ.get("REDIS_URL"),
        rate_limit_rps=float(os.environ.get("REDLINE_RATE_LIMIT_RPS", "10")),
        rate_limit_burst=int(os.environ.get("REDLINE_RATE_LIMIT_BURST", "20")),
    )
