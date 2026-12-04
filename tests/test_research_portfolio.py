import numpy as np
import pandas as pd
import pytest

from redline.portfolio.optimizer import neutral_weights
from redline.portfolio.paper import BackfillError, PaperLedger
from redline.research.factor import FF6, factor_alpha, fama_macbeth
from redline.research.sorts import quintile_returns
from redline.research.stats import deflated_sharpe, max_drawdown, sharpe
from redline.research.walkforward import WalkForwardConfig, purged_splits


def test_purged_splits_leave_a_gap():
    months = pd.PeriodIndex(pd.period_range("2012-01", "2019-12", freq="M"))
    cfg = WalkForwardConfig(first_test_year=2016, label_horizon_months=1, embargo_months=1)
    for train, test, year in purged_splits(months, cfg):
        assert months[train].max() <= pd.Period(f"{year}-01", "M") - 2
        assert set(months[test].year) == {year}


def test_factor_alpha_recovers_planted_alpha():
    rng = np.random.default_rng(1)
    months = pd.period_range("2010-01", periods=180, freq="M")
    f = pd.DataFrame({"month": months, **{k: rng.normal(0, 0.03, 180) for k in FF6}})
    ls = pd.Series(0.01 + 0.5 * f["mkt_rf"].to_numpy() + rng.normal(0, 0.01, 180), index=months)
    out = factor_alpha(ls, f)
    assert out["alpha_bps"] == pytest.approx(100, abs=25) and out["alpha_t"] > 5


def test_fama_macbeth_recovers_slope():
    rng = np.random.default_rng(2)
    rows = []
    for m in pd.period_range("2015-01", periods=60, freq="M"):
        x = rng.normal(size=100)
        rows.append(pd.DataFrame({"month": m, "x": x, "ret_fwd1": 0.02 * x + rng.normal(0, 0.05, 100)}))
    fm = fama_macbeth(pd.concat(rows), ["x"])
    assert fm.loc["x", "coef"] == pytest.approx(0.02, abs=0.005) and fm.loc["x", "t_nw"] > 5


def test_quintile_sort_long_short_sign():
    rng = np.random.default_rng(3)
    rows = []
    for m in pd.period_range("2015-01", periods=24, freq="M"):
        s = rng.normal(size=50)
        rows.append(pd.DataFrame({"month": m, "permno": range(50), "score": s, "mcap": 1.0,
                                  "ret_fwd1": 0.01 * s + rng.normal(0, 0.001, 50)}))
    q = quintile_returns(pd.concat(rows), "score")
    assert (q["LS"] > 0).all()


def test_stats():
    r = pd.Series([0.01, -0.02, 0.03, 0.01] * 12)
    assert sharpe(r) > 0 and -1 <= max_drawdown(r) <= 0
    dsr = deflated_sharpe(r, [0.1, 0.2, 0.05, 0.3])
    assert 0 <= dsr <= 1
    # more trials -> harder to clear the bar
    assert deflated_sharpe(r, [0.1, 0.4] * 50) <= deflated_sharpe(r, [0.1, 0.4])


def test_neutral_weights_are_neutral():
    rng = np.random.default_rng(4)
    cross = pd.DataFrame({"permno": range(60), "sector": np.repeat(["A", "B", "C"], 20),
                          "size": rng.normal(7, 1, 60), "score": rng.normal(size=60)})
    w = neutral_weights(cross)
    assert abs(w.sum()) < 1e-4
    for sec in "ABC":
        assert abs(w[cross["sector"].to_numpy() == sec].sum()) < 1e-4
    assert w.abs().sum() <= 2.0 + 1e-4
    assert np.corrcoef(w, cross["score"])[0, 1] > 0.5


def test_ledger_is_append_only(tmp_path):
    led = PaperLedger(tmp_path / "ledger.jsonl")
    w = pd.Series({1: 0.5, 2: -0.5})
    scores = pd.DataFrame({"effective_date": pd.to_datetime(["2023-01-15"])})
    led.rebalance(pd.Timestamp("2023-01-31"), w, scores, "m1")
    with pytest.raises(BackfillError):
        led.rebalance(pd.Timestamp("2023-01-31"), w, scores, "m1")
    with pytest.raises(BackfillError):  # lookahead: filing public after the decision date
        led.rebalance(pd.Timestamp("2023-02-28"), w, pd.DataFrame({"effective_date": pd.to_datetime(["2023-03-01"])}), "m1")
    assert len(led.entries()) == 1
