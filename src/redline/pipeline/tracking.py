"""Experiment tracking and model registry.

Every run is tied to a git commit and a data-snapshot hash. Writes a JSON record under
data/runs/ always, and also logs to MLflow when it is installed and MLFLOW_TRACKING_URI is set.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from redline.portfolio.paper import git_commit


def snapshot_hash(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        if p.is_file():
            h.update(p.name.encode())
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


def _mlflow():
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        return None
    try:
        import mlflow

        return mlflow
    except ImportError:
        return None


def _flatten(d: dict, prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, f"{key}."))
        elif isinstance(v, int | float) and v == v:  # skip NaN
            out[key] = float(v)
    return out


@dataclass
class RunTracker:
    runs_dir: Path
    name: str = "pipeline"
    run_id: str = field(default_factory=lambda: time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6])
    params: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    data_snapshot: str = ""

    def __post_init__(self) -> None:
        self.started = time.time()
        self._ml = _mlflow()
        if self._ml:
            self._ml.set_experiment("redline")
            self._ml.start_run(run_name=f"{self.name}-{self.run_id}")

    def log_params(self, **kw) -> None:
        self.params.update(kw)
        if self._ml:
            self._ml.log_params({k: str(v)[:250] for k, v in kw.items()})

    def log_metrics(self, section: str, values: dict) -> None:
        self.metrics[section] = values
        if self._ml:
            self._ml.log_metrics(_flatten(values, f"{section}."))

    def finish(self) -> Path:
        rec = {"run_id": self.run_id, "name": self.name, "git_commit": git_commit(),
               "data_snapshot": self.data_snapshot, "seconds": round(time.time() - self.started, 1),
               "params": self.params, "metrics": self.metrics}
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        path = self.runs_dir / f"{self.run_id}.json"
        path.write_text(json.dumps(rec, indent=2, default=str))
        if self._ml:
            self._ml.set_tags({"git_commit": rec["git_commit"], "data_snapshot": self.data_snapshot})
            self._ml.end_run()
        return path


class ModelRegistry:
    """Local registry (staging -> production) mirrored to MLflow's registry when available."""

    def __init__(self, path: Path):
        self.path = path

    def _load(self) -> dict:
        return json.loads(self.path.read_text()) if self.path.exists() else {}

    def _save(self, reg: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(reg, indent=2))

    def register(self, name: str, version: str, artifact: str, metrics: dict) -> None:
        reg = self._load()
        m = reg.setdefault(name, {"versions": {}, "staging": None, "production": None})
        m["versions"][version] = {"artifact": artifact, "metrics": metrics,
                                  "registered_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        m["staging"] = version
        self._save(reg)

    def promote_if_better(self, name: str, metric: str) -> bool:
        """Promote staging to production when it matches or beats production on `metric`."""
        reg = self._load()
        m = reg.get(name)
        if not m or not m["staging"]:
            return False
        stage = m["versions"][m["staging"]]["metrics"].get(metric, float("-inf"))
        prod = m["versions"].get(m["production"] or "", {}).get("metrics", {}).get(metric, float("-inf"))
        if stage >= prod:
            m["production"] = m["staging"]
            self._save(reg)
            return True
        return False

    def production(self, name: str) -> dict | None:
        m = self._load().get(name)
        if not m or not m["production"]:
            return None
        return {"version": m["production"], **m["versions"][m["production"]]}
