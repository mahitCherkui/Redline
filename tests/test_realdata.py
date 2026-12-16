"""Real-data path: EDGAR submissions, CRSP / free prices and Ken French files -> lake -> pipeline.

The inputs are a small synthetic universe written out in the real formats (an EDGAR .txt
submission with SEC header, WRDS CSV exports, Ken French CSVs), so the whole path runs offline.
"""

import json
import zipfile

import numpy as np
import pandas as pd
import pytest

HEADER = """<SEC-DOCUMENT>{acc}.txt : {filed}
<SEC-HEADER>{acc}.hdr.sgml : {filed}
<ACCEPTANCE-DATETIME>{accepted}
ACCESSION NUMBER:\t\t{acc}
CONFORMED SUBMISSION TYPE:\t{form}
PUBLIC DOCUMENT COUNT:\t\t3
CONFORMED PERIOD OF REPORT:\t{period}
FILED AS OF DATE:\t\t{filed}

FILER:

\tCOMPANY DATA:\t
\t\tCOMPANY CONFORMED NAME:\t\t\t{name}
\t\tCENTRAL INDEX KEY:\t\t\t{cik:010d}
\t\tSTANDARD INDUSTRIAL CLASSIFICATION:\tSERVICES-PREPACKAGED SOFTWARE [{sic}]
\t\tFISCAL YEAR END:\t\t\t{fye}
</SEC-HEADER>
<DOCUMENT>
<TYPE>{form}
<SEQUENCE>1
<FILENAME>main.htm
<TEXT>
<XBRL>
{html}
</XBRL>
</TEXT>
</DOCUMENT>
<DOCUMENT>
<TYPE>EX-21
<SEQUENCE>2
<TEXT>
<html><body><p>Item 1A. Risk Factors</p><p>Subsidiaries list, not part of the 10-K body. {pad}</p></body></html>
</TEXT>
</DOCUMENT>
</SEC-DOCUMENT>
"""


def _submission(row, html, name, sic=7372):
    return HEADER.format(acc=row.accession, filed=row.accepted_at.strftime("%Y%m%d"),
                         accepted=row.accepted_at.strftime("%Y%m%d%H%M%S"), form=row.form,
                         period=row.period_end.strftime("%Y%m%d"), name=name, cik=row.cik, sic=sic,
                         fye=row.period_end.strftime("%m%d"), html=html, pad="x" * 200)


def _french_csv(df, cols, names):
    out = ["This file was created by CMPT_ME_BEME_RETS_DAILY using the 202410 CRSP database.", "",
           "," + ",".join(names)]
    for r in df.itertuples(index=False):
        out.append(r.date.strftime("%Y%m%d") + "," + ",".join(f"{getattr(r, c) * 100:.4f}" for c in cols))
    out += ["", "Copyright 2024 Kenneth R. French"]
    return "\n".join(out)


@pytest.fixture(scope="module")
def real_inputs(tmp_path_factory):
    """Synthetic universe exported as EDGAR / WRDS / Ken French files."""
    from redline.ingest.synthetic import UniverseSpec, generate_universe

    root = tmp_path_factory.mktemp("real")
    src_raw = root / "synthetic_raw"
    u = generate_universe(UniverseSpec(n_firms=60, start_year=2012, end_year=2018, seed=3), src_raw)
    files = root / "inputs"
    files.mkdir()

    data_dir = root / "data"
    raw = data_dir / "lake" / "raw"
    names = u["firms"].set_index("cik")["name"]
    downloads = []
    for r in u["filings_index"].itertuples(index=False):
        html = (src_raw / r.path).read_text()
        p = raw / str(r.cik) / f"{r.accession}.txt"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(_submission(r, html, names[r.cik]), encoding="latin-1", errors="ignore")
        downloads.append({"accession": r.accession, "cik": r.cik, "form": r.form, "path": str(p)})
    (data_dir / "lake").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(downloads).to_parquet(data_dir / "lake" / "edgar_downloads.parquet", index=False)

    d = u["daily_returns"]
    pd.DataFrame({"PERMNO": d["permno"], "date": d["date"].dt.strftime("%Y%m%d"),
                  "RET": d["ret"].map(lambda x: f"{x:.6f}"), "PRC": d["mcap"] * 1000 / 5000.0,
                  "SHROUT": 5000.0}).to_csv(files / "dsf.csv", index=False)
    dl = d[d["dlret"].notna()]
    pd.DataFrame({"PERMNO": dl["permno"], "DLSTDT": dl["date"].dt.strftime("%Y-%m-%d"),
                  "DLRET": dl["dlret"]}).to_csv(files / "dsedelist.csv", index=False)
    em = u["entity_map"]
    pd.DataFrame({"cik": em["cik"], "permno": em["permno"], "ticker": em["ticker"], "comnam": em["name"],
                  "linkdt": em["valid_from"].dt.strftime("%Y-%m-%d"),
                  "linkenddt": em["valid_to"].dt.strftime("%Y-%m-%d").where(em["valid_to"] < "2100-01-01", "E")
                  }).to_csv(files / "link.csv", index=False)

    f = u["factors_daily"]
    (files / "ff5.csv").write_text(_french_csv(f, ["mkt_rf", "smb", "hml", "rmw", "cma", "rf"],
                                               ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"]))
    with zipfile.ZipFile(files / "mom.zip", "w") as z:
        z.writestr("F-F_Momentum_Factor_daily.CSV", _french_csv(f, ["umd"], ["Mom   "]))
    return root, data_dir, files, u


def test_submission_header_and_primary_document():
    from redline.ingest.edgar import (
        extract_primary_document,
        fiscal_year_of,
        parse_submission_header,
    )

    row = pd.Series({"accession": "0000320193-23-000106", "accepted_at": pd.Timestamp("2023-11-02 18:06:45"),
                     "form": "10-K", "period_end": pd.Timestamp("2023-09-30"), "cik": 320193})
    text = _submission(row, "<html><body><p>Item 1A. Risk Factors</p><p>Main body.</p></body></html>", "Apple Inc.", 3571)
    h = parse_submission_header(text)
    assert h["accession"] == "0000320193-23-000106" and h["cik"] == 320193 and h["form"] == "10-K"
    assert h["accepted_at"] == pd.Timestamp("2023-11-02 18:06:45")
    assert h["sic"] == 3571 and h["fye_month"] == 9 and h["company"] == "Apple Inc."
    doc = extract_primary_document(text, "10-K")
    assert "Main body." in doc and "Subsidiaries" not in doc and "<XBRL>" not in doc
    assert fiscal_year_of(pd.Timestamp("2023-09-30")) == 2023
    assert fiscal_year_of(pd.Timestamp("2024-01-31")) == 2023  # retailer year ending in January


def test_plain_text_filing_becomes_paragraphs():
    from redline.ingest.edgar import extract_primary_document

    text = "<DOCUMENT>\n<TYPE>10-K\n<TEXT>\nITEM 1A. RISK FACTORS\n\nWe may lose customers & money.\n</TEXT>\n</DOCUMENT>"
    doc = extract_primary_document(text, "10-K")
    assert doc.count("<p>") == 2 and "&amp;" in doc


def test_load_real_crsp_then_pipeline(real_inputs, monkeypatch):
    root, data_dir, files, u = real_inputs
    monkeypatch.setenv("REDLINE_DATA_DIR", str(data_dir))
    monkeypatch.setenv("REDLINE_REPORTS_DIR", str(root / "reports"))
    from redline.cli import main
    from redline.config import get_settings
    from redline.pipeline.flows import Pipeline, PipelineConfig
    from redline.storage import Lake

    main(["load-real", "--ff5", str(files / "ff5.csv"), "--mom", str(files / "mom.zip"),
          "--crsp-dsf", str(files / "dsf.csv"), "--crsp-delist", str(files / "dsedelist.csv"),
          "--crsp-link", str(files / "link.csv")])
    settings = get_settings()
    lake = Lake(settings.lake)

    idx = lake.read("filings_index")
    want = u["filings_index"].set_index("accession")
    assert set(idx["accession"]) == set(want.index)
    got = idx.set_index("accession")
    assert (got["accepted_at"] == want.loc[got.index, "accepted_at"]).all()  # point-in-time key survives
    assert (settings.raw_dir / idx["path"].iloc[0]).exists()

    daily = lake.read("daily_returns")
    assert daily["dlret"].notna().sum() == u["daily_returns"]["dlret"].notna().sum()  # delistings kept
    em = lake.read("entity_map")
    assert not em.duplicated(["cik", "valid_from"]).any()
    assert set(lake.read("firms")["sector"]) == {"Technology"}
    assert json.loads((settings.lake / "source.json").read_text())["returns_source"] == "crsp"

    # The simulated teacher needs ground truth; reuse the synthetic truth so the run stays offline.
    settings.truth_dir.mkdir(parents=True, exist_ok=True)
    u["truth_paragraphs"].to_parquet(settings.truth_dir / "paragraphs.parquet", index=False)
    cfg = PipelineConfig(source="edgar", teacher="simulated", first_test_year=2015, gold_size=100,
                         teacher_sample=5000, workers=2)
    Pipeline(settings, cfg).run()
    m = json.loads((settings.reports_dir / "metrics.json").read_text())
    assert m["data"]["source"] == "edgar" and m["data"]["returns_source"] == "crsp"
    assert m["diff"]["changed_paragraphs"] > 0 and m["features"]["filings_with_features"] > 0
    assert "book_to_market" not in m["research"]["controls_used"]
    assert "momentum" in m["research"]["controls_used"]
    report = (settings.reports_dir / "report.md").read_text()
    assert "Synthetic universe" not in report and "Book-to-market was unavailable" in report


def test_free_prices_mode(tmp_path):
    from redline.ingest.realdata import load_company_tickers, load_free_prices

    (tmp_path / "t.json").write_text(json.dumps({
        "0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
        "1": {"cik_str": 1652044, "ticker": "GOOGL", "title": "Alphabet Inc."},
        "2": {"cik_str": 1652044, "ticker": "GOOG", "title": "Alphabet Inc."}}))
    dates = pd.bdate_range("2020-01-01", periods=80)
    rows = [{"date": d.strftime("%Y-%m-%d"), "ticker": t, "adj_close": 100 * (1.001 ** i) * (2 if t == "GOOGL" else 1),
             "volume": 1e6} for t in ("AAPL", "GOOGL", "GOOG") for i, d in enumerate(dates[: 80 if t != "GOOG" else 40])]
    pd.DataFrame(rows).to_csv(tmp_path / "prices.csv", index=False)
    daily, em = load_free_prices(tmp_path / "prices.csv", load_company_tickers(tmp_path / "t.json"))
    assert set(em["ticker"]) == {"AAPL", "GOOGL"}  # one share class per firm: the longest history
    assert (em["permno"] == em["cik"]).all()
    assert np.allclose(daily["ret"], 0.001)
    assert daily["dlret"].isna().all()
    assert daily["mcap"].notna().any()  # dollar-volume size proxy
