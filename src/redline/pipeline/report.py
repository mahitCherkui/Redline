"""Write reports/report.md: every number the README and resume bullets draw from."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from redline.storage import Lake


def _table(df: pd.DataFrame, floatfmt: str = "{:.3f}", max_rows: int = 40) -> str:
    if df is None or df.empty:
        return "_(empty)_\n"
    d = df.head(max_rows).copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else floatfmt.format(v))
    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "|" + "|".join("---" for _ in d.columns) + "|"
    rows = ["| " + " | ".join(map(str, r)) + " |" for r in d.itertuples(index=False)]
    return "\n".join([head, sep, *rows]) + "\n"


def _read(lake: Lake, name: str) -> pd.DataFrame | None:
    return lake.read(name) if lake.exists(name) else None


def write_report(lake: Lake, metrics: dict, out_dir: Path) -> Path:
    data = metrics.get("data", {})
    synthetic = data.get("source") == "synthetic"
    clf = metrics.get("classifier", {})
    res = metrics.get("research", {})
    head = res.get("headline", {})
    lines = ["# Redline results report", ""]
    if synthetic:
        lines += ["> **Synthetic universe.** These numbers come from generated filings with a *planted* "
                  "effect. They show the machinery works end to end; they are not evidence about real "
                  "markets and must not go on a resume as results. Re-run on EDGAR + CRSP for real numbers.", ""]
    if data.get("returns_source") == "free_prices":
        lines += ["> **Free-data proxy.** Returns come from **free price data**, not CRSP: no delisting returns, current tickers only (firms that were delisted or renamed are missing), and size may be a dollar-volume proxy. Survivorship bias likely flatters these results; say \"free-data proxy\" wherever you quote them, and re-run on CRSP when you can.", ""]
    controls = res.get("controls_used")
    if controls is not None and "book_to_market" not in controls:
        lines += ["> Book-to-market was unavailable (it needs Compustat), so it is left out of the controls.", ""]
    lines += ["## Scale", "",
              f"- Filings: {data.get('filings')} across {data.get('firms')} firms, fiscal years {data.get('years')}",
              f"- Filing pairs diffed: {metrics.get('diff', {}).get('filing_pairs')}; changed paragraphs: "
              f"{metrics.get('diff', {}).get('changed_paragraphs')} "
              f"({metrics.get('diff', {}).get('boilerplate_flagged')} flagged as cross-firm boilerplate)",
              f"- Paragraphs classified: {clf.get('paragraphs_to_classify')}", ""]

    lines += ["## Classifier (held-out gold set)", ""]
    ladder = _read(lake, "eval_ladder")
    lines += [_table(ladder)]
    g = clf.get("gold", {})
    cal = clf.get("calibration", {})
    inf = clf.get("inference", {})
    lines += [f"- Gold set: {g.get('size')} paragraphs; Cohen's kappa (second pass, n={g.get('second_pass_n')}): "
              f"{g.get('cohens_kappa', float('nan')):.3f}" if g else "- No gold set",
              f"- Student ECE on gold: {cal.get('gold_ece_before_T', float('nan')):.3f} before temperature scaling, "
              f"{cal.get('gold_ece_after_T', float('nan')):.3f} after (T={cal.get('temperature', float('nan')):.2f})",
              f"- Student throughput: {inf.get('student_paragraphs_per_second')} paragraphs/s on CPU; "
              f"{inf.get('share_routed_to_teacher', 0):.1%} routed to the teacher",
              f"- Estimated teacher cost per filing: ${inf.get('est_cost_per_filing_usd_routed', 0):.4f} routed vs "
              f"${inf.get('est_cost_per_filing_usd_teacher_only', 0):.4f} teacher-only ({inf.get('teacher_cost_basis')})", ""]
    lines += ["### Per-class (student)", "", _table(_read(lake, "eval_per_class_student"))]
    lines += ["### Routing curve (accuracy vs cost)", "", _table(_read(lake, "eval_routing_curve"), max_rows=21)]

    lines += ["## Signal and portfolio", "", "### Ablation (headline)", "", _table(_read(lake, "research_ablation"))]
    if head:
        lines += [f"- **Alpha added by LLM features over the similarity baseline:** "
                  f"{head.get('alpha_added_bps', float('nan')):.1f} bps/month (FF5+UMD); spanning-test increment "
                  f"{head.get('increment_alpha_bps', float('nan')):.1f} bps/month, t = {head.get('increment_t', float('nan')):.2f}", ""]
    lines += ["### Pre-specified single signals (no fitting)", "", _table(_read(lake, "research_simple_signals"))]
    opt = res.get("optimized", {})
    if opt:
        lines += ["### Factor- and sector-neutral optimized portfolio (net of costs)", "",
                  f"Sharpe {opt.get('sharpe', float('nan')):.2f}, max drawdown {opt.get('max_drawdown', float('nan')):.1%}, "
                  f"turnover {opt.get('turnover', float('nan')):.2f}/month, gross alpha "
                  f"{opt.get('gross_alpha_bps', float('nan')):.1f} bps (t = {opt.get('gross_alpha_t', float('nan')):.2f})", ""]
    dsr = res.get("deflated_sharpe", {})
    if dsr:
        lines += [f"- Deflated Sharpe Ratio: {dsr['dsr_probability']:.3f} probability of skill after {dsr['n_trials']} variants", ""]
    lines += ["### IC decay", "", _table(_read(lake, "research_ic_decay"))]
    lines += ["### Fama-MacBeth (rank-normalized regressors)", "", _table(_read(lake, "research_fama_macbeth"), "{:.4f}")]
    lines += ["### Robustness", "", _table(_read(lake, "research_robustness"))]
    lines += ["### Event study: CAR by dominant change type", "", _table(_read(lake, "research_event_study_type"), "{:.4f}")]
    lines += ["### Feature importance (headline model)", "", _table(_read(lake, "research_feature_importance"), "{:.4f}", 15)]

    live = metrics.get("live", {})
    mon = metrics.get("monitoring", {})
    pipe = metrics.get("pipeline", {})
    lines += ["## Live and operations", "",
              f"- Paper ledger: {live.get('ledger_entries')} rebalance(s); latest as of {live.get('asof')}",
              f"- Class-mix drift PSI: {mon.get('class_mix_psi', float('nan')):.3f}; alerts: {len(mon.get('alerts', []))}",
              f"- Pipeline runtime this run: {pipe.get('total_seconds')} s before the report step "
              f"({json.dumps(pipe.get('step_seconds', {}))}); skipped as up to date: "
              f"{', '.join(pipe.get('skipped_steps', [])) or 'none'}",
              f"- Data-quality issues: {len(pipe.get('data_quality_issues', []))}", ""]
    out = out_dir / "report.md"
    out.write_text("\n".join(lines))
    return out
