import json
import warnings

import pytest

warnings.filterwarnings("ignore", category=FutureWarning)


@pytest.fixture(scope="session")
def tiny_run(tmp_path_factory):
    """Run the whole DAG once on a tiny deterministic synthetic universe."""
    import os

    root = tmp_path_factory.mktemp("redline")
    os.environ["REDLINE_DATA_DIR"] = str(root / "data")
    os.environ["REDLINE_REPORTS_DIR"] = str(root / "reports")
    os.environ["REDLINE_API_KEYS"] = "test-key"

    from redline.config import get_settings
    from redline.pipeline.flows import Pipeline, PipelineConfig

    settings = get_settings()
    cfg = PipelineConfig(n_firms=70, start_year=2012, end_year=2018, first_test_year=2015,
                         gold_size=120, teacher_sample=5000, workers=2)
    Pipeline(settings, cfg).run()
    metrics = json.loads((settings.reports_dir / "metrics.json").read_text())
    return settings, cfg, metrics
