"""Prefect deployment of the same DAG (`pip install -e .[ops]`).

    python -m redline.pipeline.prefect_flow            # one run
    prefect deploy src/redline/pipeline/prefect_flow.py:redline_daily -n daily --cron "0 6 * * 1-5"

Each step is a Prefect task with retries; a failure stops downstream steps and is visible in the
Prefect UI. Backfills are a parameterized run over earlier years.
"""

from __future__ import annotations

from prefect import flow, task

from redline.config import get_settings
from redline.pipeline.flows import STEPS, Pipeline, PipelineConfig


@task(retries=2, retry_delay_seconds=300)
def run_step(cfg: dict, step: str, force: bool = False) -> None:
    Pipeline(get_settings(), PipelineConfig(**cfg)).run([step], force=force)


@flow(name="redline-daily", log_prints=True)
def redline_daily(source: str = "synthetic", n_firms: int = 300, start_year: int = 2012,
                  end_year: int = 2023, force: bool = False) -> None:
    cfg = {"source": source, "n_firms": n_firms, "start_year": start_year, "end_year": end_year}
    steps = STEPS if source == "synthetic" else STEPS[1:]  # EDGAR ingest runs as its own job
    for step in steps:
        run_step(cfg, step, force)


if __name__ == "__main__":
    redline_daily()
