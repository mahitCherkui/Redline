"""End to end on a tiny synthetic universe: the DAG, the API contract and the role packs."""

import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.integration


def test_pipeline_produces_every_section(tiny_run):
    settings, _, m = tiny_run
    for section in ("data", "parse", "diff", "classifier", "features", "research", "live", "monitoring", "pipeline"):
        assert section in m, section
    assert m["data"]["source"] == "synthetic"
    assert m["diff"]["changed_paragraphs"] > 0
    ladder = {r["model"]: r for r in m["classifier"]["ladder"]}
    assert all(0 <= r["macro_f1"] <= 1 for r in ladder.values())
    assert "alpha_added_bps" in m["research"]["headline"]
    assert (settings.reports_dir / "report.md").read_text().startswith("# Redline results report")


def test_features_track_planted_news(tiny_run):
    _, _, m = tiny_run
    assert m["features"]["synthetic_check_corr_llm_score_vs_planted"] > 0.5


def test_no_lookahead_in_panel(tiny_run):
    settings, _, _ = tiny_run
    from redline.storage import Lake

    f = Lake(settings.lake).read("features")
    filings = Lake(settings.lake).read("filings").set_index("accession")
    assert (f["effective_date"] >= filings.loc[f["accession"], "accepted_at"].dt.normalize().to_numpy()).all()


def test_rerun_skips_and_ledger_refuses_backfill(tiny_run, caplog):
    settings, cfg, _ = tiny_run
    from redline.pipeline.flows import Pipeline

    caplog.set_level("INFO")
    Pipeline(settings, cfg).run(["ingest", "parse", "diff"])
    assert caplog.text.count("up to date, skipping") == 3
    m = Pipeline(settings, cfg).run(["score"], force=True)
    assert m["live"]["written"] is False and m["live"]["ledger_entries"] == 1


def test_api_contract(tiny_run):
    settings, _, _ = tiny_run
    from redline.api import app as app_module

    client = TestClient(app_module.app)
    assert client.get("/health").json()["data_ready"] is True
    assert client.get("/scores").status_code == 401
    h = {"X-API-Key": "test-key"}
    live = client.get("/scores", headers=h)
    assert live.status_code == 200 and live.json()["total"] > 0
    item = live.json()["items"][0]
    r = client.get(f"/filings/{item['cik']}", headers=h, params={"limit": 2})
    assert r.status_code == 200 and len(r.json()["items"]) <= 2
    acc = r.json()["items"][0]["accession"]
    ch = client.get(f"/changes/{acc}", headers=h)
    assert ch.status_code == 200
    assert client.get("/changes/0000000000-00-000000", headers=h).status_code == 404
    s = client.get("/search", headers=h, params={"q": "class action lawsuit"})
    assert s.status_code == 200
    if s.json()["items"]:
        assert any(x["label"] == "litigation" for x in s.json()["items"])
    a = client.get("/ask", headers=h, params={"q": "which companies face new litigation", "llm": False})
    assert a.status_code == 200 and a.json()["mode"] == "extractive"
    assert client.get("/portfolio", headers=h).json()["disclaimer"]


def test_rate_limit_returns_429(tiny_run):
    from redline.api import app as app_module

    app_module.limiter.burst = 3
    app_module.limiter.rate = 0.001
    app_module.limiter._state.clear()
    client = TestClient(app_module.app)
    responses = [client.get("/scores", headers={"X-API-Key": "test-key"}) for _ in range(6)]
    limited = [r for r in responses if r.status_code == 429]
    assert limited, [r.status_code for r in responses]
    assert int(limited[0].headers["Retry-After"]) >= 1
    app_module.limiter.burst, app_module.limiter.rate = 20, 10.0
    app_module.limiter._state.clear()


def test_tailor_marks_synthetic_numbers(tiny_run):
    settings, _, m = tiny_run
    from redline.careers.profiles import LEVEL_ORDER, PROFILES
    from redline.careers.tailor import build_pack

    for p in PROFILES:
        for lv in LEVEL_ORDER:
            md = build_pack(p.id, lv, m, settings.reports_dir)
            assert "## Resume bullets" in md
            assert "[synthetic:" in md  # synthetic numbers can never render bare
    real = json.loads(json.dumps(m))
    real["data"]["source"] = "edgar"
    md = build_pack("data-scientist", "senior", real)
    assert "[synthetic:" not in md


def test_labels_cover_all_changes(tiny_run):
    settings, _, _ = tiny_run
    from redline.storage import Lake

    lake = Lake(settings.lake)
    ch, lab = lake.read("changes"), lake.read("labels")
    assert set(ch["text_hash"]) <= set(lab["text_hash"])
    assert set(lab["source"]) <= {"student", "teacher", "rule"}
    assert pd.api.types.is_integer_dtype(lab["severity"])
