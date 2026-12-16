"""The research suite: ablation (the headline), costs, factor alpha, Fama-MacBeth, IC,
robustness, event study and the Deflated Sharpe Ratio over every variant that was run."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm

from redline.features.build import CONTROLS, LLM_FEATURES, SIM_FEATURES, rank_normalize
from redline.portfolio.costs import CostModel, net_returns, turnover_from_weights
from redline.portfolio.optimizer import optimized_backtest
from redline.research.factor import FF6, factor_alpha, fama_macbeth
from redline.research.signal import ic_decay, ic_summary
from redline.research.sorts import long_short_weights, quintile_returns
from redline.research.stats import deflated_sharpe, sharpe, summarize
from redline.research.walkforward import WalkForwardConfig, feature_importance, walk_forward
from redline.taxonomy import CHANGE_CLASSES

log = logging.getLogger(__name__)

VARIANTS = {
    "similarity_only": SIM_FEATURES,
    "similarity_plus_llm": SIM_FEATURES + LLM_FEATURES,
    "llm_only": LLM_FEATURES,
}


@dataclass
class ResearchResult:
    metrics: dict = field(default_factory=dict)
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    series: dict[str, pd.Series] = field(default_factory=dict)
    trial_sharpes: list[float] = field(default_factory=list)  # per-period SR of every variant
    preds: dict[str, pd.DataFrame] = field(default_factory=dict)  # out-of-sample scores


def _evaluate_scores(name: str, panel: pd.DataFrame, scores: pd.DataFrame, factors_m: pd.DataFrame,
                     costs: CostModel, res: ResearchResult) -> dict:
    data = panel.merge(scores[["month", "permno", "score"]], on=["month", "permno"], how="inner")
    ew = quintile_returns(data, "score", weight="equal")
    vw = quintile_returns(data, "score", weight="value")
    if ew.empty:
        return {"variant": name, "months": 0}
    w = long_short_weights(data, "score")
    cost = costs.monthly_costs(w, data[["month", "permno", "size"]])
    net = net_returns(ew["LS"], cost)
    alpha = factor_alpha(ew["LS"], factors_m)
    alpha_net = factor_alpha(net, factors_m)
    ic = ic_summary(data, "score")
    res.series[f"ls_gross_{name}"] = ew["LS"]
    res.series[f"ls_net_{name}"] = net
    res.trial_sharpes.append(float(ew["LS"].mean() / ew["LS"].std()))
    return {
        "variant": name, "months": len(ew),
        "ls_mean_bps": float(ew["LS"].mean() * 1e4),
        "alpha_bps": alpha.get("alpha_bps", float("nan")), "alpha_t": alpha["alpha_t"],
        "alpha_net_bps": alpha_net.get("alpha_bps", float("nan")), "alpha_net_t": alpha_net["alpha_t"],
        "sharpe_gross": sharpe(ew["LS"]), "sharpe_net": sharpe(net),
        "vw_sharpe_gross": sharpe(vw["LS"]) if not vw.empty else float("nan"),
        "max_drawdown_net": summarize(net)["max_drawdown"],
        "turnover": turnover_from_weights(w), "mean_ic": ic["mean_ic"], "ic_t": ic["ic_t_nw"],
    }


def spanning_test(base: pd.Series, extended: pd.Series, factors_m: pd.DataFrame) -> dict:
    """Does the extended strategy earn alpha after controlling for FF6 *and* the baseline?"""
    df = (pd.DataFrame({"ext": extended, "base": base})
          .join(factors_m.set_index("month")[FF6], how="inner").dropna())
    if len(df) < 24:
        return {"increment_alpha_bps": float("nan"), "increment_t": float("nan")}
    r = sm.OLS(df["ext"], sm.add_constant(df[["base", *FF6]])).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
    return {"increment_alpha_bps": float(r.params["const"] * 1e4), "increment_t": float(r.tvalues["const"])}


def run_research(panel: pd.DataFrame, factors_m: pd.DataFrame, cfg: WalkForwardConfig,
                 costs: CostModel | None = None) -> ResearchResult:
    costs = costs or CostModel()
    res = ResearchResult()
    feats_all = SIM_FEATURES + LLM_FEATURES
    # Controls that are entirely missing (e.g. book-to-market without Compustat) are dropped, not imputed.
    controls = [c for c in CONTROLS if c in panel.columns and panel[c].notna().any()]
    res.metrics["controls_used"] = controls
    pn = rank_normalize(panel, feats_all + [c for c in controls if c != "size"])

    # 1. Simple, pre-specified signals (no fitting): Lazy Prices similarity and the prior-weight score
    simple = []
    for sig in ("sim_cosine", "llm_score"):
        s = pn[["month", "permno", sig]].rename(columns={sig: "score"})
        simple.append(_evaluate_scores(f"simple_{sig}", pn, s, factors_m, costs, res))
    res.tables["simple_signals"] = pd.DataFrame(simple)

    # 2. Ablation with purged walk-forward GBM ranker: the headline
    rows, models, preds = [], {}, {}
    for name, feats in VARIANTS.items():
        p, model = walk_forward(pn, feats, cfg, model="ridge")
        preds[name], models[name] = p, model
        rows.append(_evaluate_scores(name, pn, p, factors_m, costs, res))
    # Challenger: gradient-boosted ranker on the full feature set. Reported, and counted as a
    # trial in the Deflated Sharpe Ratio, whether or not it wins.
    p, model = walk_forward(pn, VARIANTS["similarity_plus_llm"], cfg, model="gbm")
    preds["similarity_plus_llm_gbm"], models["similarity_plus_llm_gbm"] = p, model
    rows.append(_evaluate_scores("similarity_plus_llm_gbm", pn, p, factors_m, costs, res))
    abl = pd.DataFrame(rows)
    res.preds = preds
    res.tables["ablation"] = abl
    span = spanning_test(res.series.get("ls_gross_similarity_only", pd.Series(dtype=float)),
                         res.series.get("ls_gross_similarity_plus_llm", pd.Series(dtype=float)),
                         factors_m)
    a = abl.set_index("variant")
    res.metrics["headline"] = {
        "alpha_bps_similarity_only": float(a.loc["similarity_only", "alpha_bps"]) if "similarity_only" in a.index else None,
        "alpha_bps_similarity_plus_llm": float(a.loc["similarity_plus_llm", "alpha_bps"]) if "similarity_plus_llm" in a.index else None,
        "alpha_bps_llm_only": float(a.loc["llm_only", "alpha_bps"]) if "llm_only" in a.index else None,
        "alpha_added_bps": float(a.loc["similarity_plus_llm", "alpha_bps"] - a.loc["similarity_only", "alpha_bps"]) if len(a) else None,
        "alpha_llm_only_minus_similarity_bps": float(a.loc["llm_only", "alpha_bps"] - a.loc["similarity_only", "alpha_bps"]) if len(a) else None,
        **span,
    }
    best = "similarity_plus_llm"
    if models.get(best) is not None:
        res.tables["feature_importance"] = feature_importance(models[best], pn, VARIANTS[best])

    # 3. Optimized factor- and sector-neutral portfolio on the headline scores
    opt, opt_w = optimized_backtest(pn, preds[best])
    if len(opt):
        opt_cost = costs.monthly_costs(opt_w, pn[["month", "permno", "size"]])
        opt_net = net_returns(opt, opt_cost)
        res.series["optimized_net"] = opt_net
        res.trial_sharpes.append(float(opt.mean() / opt.std()))
        res.metrics["optimized"] = {**summarize(opt_net, "optimized_net"),
                                    **{f"gross_{k}": v for k, v in factor_alpha(opt, factors_m).items()},
                                    "turnover": turnover_from_weights(opt_w)}

    # 4. Signal quality and IC decay of the headline model's scores
    data = pn.merge(preds[best][["month", "permno", "score"]], on=["month", "permno"])
    res.tables["ic_decay"] = ic_decay(data, "score")

    # 5. Fama-MacBeth with controls
    fm_cols = ["sim_cosine", "llm_score", "d_llm_score", *controls]
    fm = pn.copy()
    fm["size"] = fm.groupby("month")["size"].rank(pct=True) - 0.5
    res.tables["fama_macbeth"] = fama_macbeth(fm, fm_cols).reset_index().rename(columns={"index": "regressor"})

    # 6. Robustness on the headline model
    rob = []
    data["size_bucket"] = np.where(data.groupby("month")["size"].rank(pct=True) > 0.5, "large", "small")
    for bucket, g in data.groupby("size_bucket"):
        ls = quintile_returns(g, "score", min_names=10)
        if not ls.empty:
            rob.append({"cut": f"size={bucket}", "ls_mean_bps": ls["LS"].mean() * 1e4, "sharpe": sharpe(ls["LS"]),
                        "alpha_t": factor_alpha(ls["LS"], factors_m)["alpha_t"]})
            res.trial_sharpes.append(float(ls["LS"].mean() / ls["LS"].std()))
    months = sorted(data["month"].unique())
    half = months[len(months) // 2] if months else None
    for label, g in (("first_half", data[data["month"] < half]), ("second_half", data[data["month"] >= half])):
        ls = quintile_returns(g, "score")
        if not ls.empty:
            rob.append({"cut": f"period={label}", "ls_mean_bps": ls["LS"].mean() * 1e4, "sharpe": sharpe(ls["LS"]),
                        "alpha_t": factor_alpha(ls["LS"], factors_m)["alpha_t"]})
    for h in (3, 6):
        ls = quintile_returns(data, "score", ret=f"ret_fwd{h}")
        if not ls.empty:
            monthly_equiv = ls["LS"] / h
            rob.append({"cut": f"holding={h}m (overlapping)", "ls_mean_bps": monthly_equiv.mean() * 1e4,
                        "sharpe": float("nan"), "alpha_t": float("nan")})
    for form, g in data.groupby("form"):
        ls = quintile_returns(g, "score")
        if not ls.empty:
            rob.append({"cut": f"form={form}", "ls_mean_bps": ls["LS"].mean() * 1e4, "sharpe": sharpe(ls["LS"]),
                        "alpha_t": factor_alpha(ls["LS"], factors_m)["alpha_t"]})
    res.tables["robustness"] = pd.DataFrame(rob)

    # 7. Deflated Sharpe of the headline net strategy against every variant we tried
    net_best = res.series.get(f"ls_net_{best}")
    if net_best is not None and len(net_best) > 12:
        res.metrics["deflated_sharpe"] = {
            "dsr_probability": deflated_sharpe(net_best, res.trial_sharpes),
            "n_trials": len(res.trial_sharpes),
        }
    return res


def event_study_groups(features: pd.DataFrame) -> pd.DataFrame:
    """Dominant change type per filing (largest severity mass), for the event study."""
    sev = features[[f"sev_{c}" for c in CHANGE_CLASSES]]
    dom = sev.idxmax(axis=1).str.replace("sev_", "", regex=False)
    dom[sev.sum(axis=1) == 0] = "no_change"
    out = features[["accession", "permno", "effective_date"]].copy()
    out["dominant_change"] = dom.to_numpy()
    out["llm_score_quintile"] = pd.qcut(features["llm_score"].rank(method="first"), 5,
                                        labels=[f"Q{i}" for i in range(1, 6)]).astype(str)
    return out


__all__ = ["run_research", "event_study_groups", "ResearchResult", "CONTROLS"]
