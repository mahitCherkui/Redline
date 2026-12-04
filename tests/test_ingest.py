import asyncio
import time

import pandas as pd
import pytest

from redline.ingest.edgar import (
    EdgarClient,
    RateLimiter,
    parse_acceptance_datetime,
    parse_master_index,
)
from redline.ingest.parse import extract_sections, html_to_blocks, parse_filing
from redline.reference.entity import effective_trading_date, resolve_point_in_time
from redline.reference.market import monthly_returns, parse_french_csv

HTML = """<html><body>
<table><tr><td>Item 1A.</td><td>Risk Factors</td><td>12</td></tr></table>
<p>Item 1A. Risk Factors</p>
<p>Our business depends on a small number of customers and losing one would hurt revenue.</p>
<p>Short.</p>
<p>Item 1B. Unresolved Staff Comments</p><p>None.</p>
<p>Item 3. Legal Proceedings</p>
<p>We are a defendant in a patent lawsuit filed in Delaware seeking unspecified damages.</p>
<p>Item 7. Management's Discussion and Analysis of Financial Condition</p>
<p>Revenue declined because demand for our products weakened during the year.</p>
<p>Item 7A. Quantitative and Qualitative Disclosures</p><p>Rates.</p>
</body></html>"""


def test_sections_skip_toc_and_short_blocks():
    paras = parse_filing(HTML)
    by = {p.section: p.text for p in paras}
    assert set(by) == {"1A", "3", "7"}
    assert "customers" in by["1A"] and "patent" in by["3"] and "demand" in by["7"]
    assert all(len(p.text) >= 40 for p in paras)


def test_10q_items_map_to_same_keys():
    html = ("<p>Item 2. Management's Discussion and Analysis</p><p>" + "Sales fell sharply this quarter in all regions. " * 2 +
            "</p><p>Item 1A. Risk Factors</p><p>" + "New tariffs may raise our costs in the coming year. " * 2 + "</p>")
    secs = extract_sections(html_to_blocks(html), form="10-Q")
    assert set(secs) == {"7", "1A"}


def test_master_index_and_acceptance_time():
    idx = ("Description: Master Index\n\nCIK|Company Name|Form Type|Date Filed|Filename\n"
           "--------------------------------------------------------------------------------\n"
           "320193|APPLE INC|10-K|2023-11-03|edgar/data/320193/0000320193-23-000106.txt\n"
           "320193|APPLE INC|8-K|2023-11-02|edgar/data/320193/0000320193-23-000105.txt\n")
    df = parse_master_index(idx)
    assert len(df) == 1 and df.iloc[0]["accession"] == "0000320193-23-000106"
    ts = parse_acceptance_datetime("<SEC-HEADER>\n<ACCEPTANCE-DATETIME>20231102180812\n")
    assert ts == pd.Timestamp("2023-11-02 18:08:12")


def test_edgar_client_requires_user_agent():
    with pytest.raises(ValueError):
        EdgarClient(user_agent="")


def test_rate_limiter_caps_rate():
    async def go():
        lim = RateLimiter(rate=20)
        t = time.monotonic()
        for _ in range(11):
            await lim.acquire()
        return time.monotonic() - t

    assert asyncio.run(go()) >= 0.45  # 10 waits at 20/s


def test_point_in_time_entity_and_effective_date():
    em = pd.DataFrame({"cik": [1, 1], "permno": [10, 10], "ticker": ["OLD", "NEW"], "name": ["a", "b"],
                       "valid_from": pd.to_datetime(["2010-01-01", "2020-07-01"]),
                       "valid_to": pd.to_datetime(["2020-06-30", "2099-12-31"])})
    f = pd.DataFrame({"cik": [1, 1], "accession": ["x", "y"],
                      "accepted_at": pd.to_datetime(["2020-03-02 17:30", "2021-03-01 09:00"])})
    out = resolve_point_in_time(f, em).set_index("accession")
    assert out.at["x", "ticker"] == "OLD" and out.at["y", "ticker"] == "NEW"
    days = pd.bdate_range("2020-03-01", "2020-03-10")
    eff = effective_trading_date(f["accepted_at"].iloc[:1], days)
    assert eff.iloc[0] == pd.Timestamp("2020-03-03")  # after the close -> next trading day


def test_monthly_returns_include_delisting_return():
    d = pd.DataFrame({"permno": 1, "date": pd.to_datetime(["2020-01-02", "2020-01-03"]),
                      "ret": [0.10, 0.0], "dlret": [None, -0.5], "mcap": [1.0, 1.0]})
    m = monthly_returns(d)
    assert m.iloc[0]["ret"] == pytest.approx(1.1 * 0.5 - 1)


def test_parse_french_csv():
    text = "Header text\n\n,Mkt-RF,SMB,HML,RF\n20200102,1.00,-0.50,0.20,0.01\n20200103,-0.30,0.10,0.00,0.01\n\nAnnual\n"
    df = parse_french_csv(text)
    assert list(df.columns[:2]) == ["date", "mkt_rf"] and df["mkt_rf"].iloc[0] == pytest.approx(0.01)


def test_ttl_cache_survives_redis_outage():
    from redline.api.ratelimit import TTLCache

    class DownRedis:
        def get(self, key):
            raise ConnectionError("redis down")

        def setex(self, *args):
            raise ConnectionError("redis down")

    cache = TTLCache(ttl_s=60)
    cache._redis = DownRedis()
    cache.set("k", {"v": 1})
    assert cache.get("k") == {"v": 1}


def test_lake_write_is_atomic(tmp_path):
    import pandas as pd

    from redline.storage import Lake

    lake = Lake(tmp_path)
    lake.write("t", pd.DataFrame({"a": [1]}))
    lake.write("t", pd.DataFrame({"a": [2]}))
    assert lake.read("t")["a"].tolist() == [2]
    assert not list(tmp_path.rglob("*.tmp"))
