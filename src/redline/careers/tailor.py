"""`redline tailor`: build a role- and level-specific pack from the numbers your run produced.

Numbers from a synthetic run are rendered as `[synthetic: 0.946]` so they cannot be pasted
onto a resume by accident. Missing numbers stay as `[metric_name]` placeholders.
"""

from __future__ import annotations

import json
import string
from pathlib import Path

from redline.careers.profiles import (
    FAMILIES,
    LEVEL_ORDER,
    LEVELS,
    PROFILE_BY_ID,
    PROFILES,
    RoleProfile,
)


def _fmt(v, kind: str = "num") -> str:
    if v is None or (isinstance(v, float) and v != v):
        return ""
    if kind == "pct":
        return f"{v:.0%}"
    if kind == "int":
        return f"{int(v):,}"
    if kind == "bps":
        return f"{v:.0f}".replace("-0", "0") if abs(v) < 0.5 else f"{v:.0f}"
    if kind == "car":
        return f"{v:+.1%}"
    return f"{v:.2f}" if abs(v) < 100 else f"{v:,.0f}"


def metric_values(metrics: dict, reports_dir: Path | None = None) -> dict[str, str]:
    """Flatten reports/metrics.json (+ optional loadtest/coverage files) into template values."""
    d = metrics.get("data", {})
    diff = metrics.get("diff", {})
    clf = metrics.get("classifier", {})
    res = metrics.get("research", {})
    head = res.get("headline", {})
    ladder = {r["model"].split("_", 1)[1] if r["model"][0].isdigit() else r["model"]: r for r in clf.get("ladder", [])}
    routed: dict = next((r for k, r in ladder.items() if k.startswith("routed")), {})
    inf = clf.get("inference", {})
    abl = {r["variant"]: r for r in res.get("ablation", [])}
    opt = res.get("optimized", {})
    dsr = res.get("deflated_sharpe", {})
    out = {
        "n_filings": _fmt(d.get("filings"), "int"), "n_firms": _fmt(d.get("firms"), "int"), "years": d.get("years", ""),
        "n_changed": _fmt(diff.get("changed_paragraphs"), "int"),
        "n_paragraphs": _fmt(metrics.get("parse", {}).get("paragraphs"), "int"),
        "parse_fps": _fmt(metrics.get("parse", {}).get("filings_per_second")),
        "gold_n": _fmt(clf.get("gold", {}).get("size"), "int"),
        "kappa": _fmt(clf.get("gold", {}).get("cohens_kappa")),
        "keyword_f1": _fmt(ladder.get("keyword_rules", {}).get("macro_f1")),
        "student_f1": _fmt(ladder.get("student_distilled", {}).get("macro_f1")),
        "teacher_f1": _fmt(ladder.get("teacher_llm", {}).get("macro_f1")),
        "routed_f1": _fmt(routed.get("macro_f1")),
        "share_routed": _fmt(inf.get("share_routed_to_teacher"), "pct"),
        "student_pps": _fmt(inf.get("student_paragraphs_per_second"), "int"),
        "ece_before": _fmt(clf.get("calibration", {}).get("gold_ece_before_T")),
        "ece_after": _fmt(clf.get("calibration", {}).get("gold_ece_after_T")),
        "alpha_sim": _fmt(head.get("alpha_bps_similarity_only"), "bps"),
        "alpha_combo": _fmt(head.get("alpha_bps_similarity_plus_llm"), "bps"),
        "alpha_llm_only": _fmt(head.get("alpha_bps_llm_only"), "bps"),
        "alpha_llm_only_t": _fmt(abl.get("llm_only", {}).get("alpha_t")),
        "alpha_gbm": _fmt(abl.get("similarity_plus_llm_gbm", {}).get("alpha_bps"), "bps"),
        "months_oos": _fmt(abl.get("similarity_only", {}).get("months"), "int"),
        "n_trials": _fmt(dsr.get("n_trials"), "int"), "dsr": _fmt(dsr.get("dsr_probability")),
        "opt_sharpe": _fmt(opt.get("sharpe")), "opt_turnover": _fmt(opt.get("turnover")),
        "psi": _fmt(metrics.get("monitoring", {}).get("class_mix_psi")),
        "dq_issues": _fmt(len(metrics.get("pipeline", {}).get("data_quality_issues", [])), "int"),
        "pipeline_seconds": _fmt(metrics.get("pipeline", {}).get("total_seconds")),
    }
    a, b = inf.get("est_cost_per_filing_usd_routed"), inf.get("est_cost_per_filing_usd_teacher_only")
    out["cost_cut"] = _fmt(1 - a / b, "pct") if a is not None and b else ""
    # event study figures come from the lake table summarized in metrics by the report step
    car = metrics.get("event_study", {}).get("outlook_softening", {})
    out["car_outlook_60"] = _fmt(car.get("mean_car_0_60"), "car")
    out["car_outlook_60_t"] = _fmt(car.get("t_car_0_60"))
    if reports_dir:
        lt = reports_dir / "loadtest.json"
        if lt.exists():
            j = json.loads(lt.read_text())
            out.update(p50_ms=_fmt(j.get("p50_ms"), "int"), p95_ms=_fmt(j.get("p95_ms"), "int"), rps=_fmt(j.get("rps")))
        cov = reports_dir / "tests.json"
        if cov.exists():
            j = json.loads(cov.read_text())
            out.update(n_tests=_fmt(j.get("passed"), "int"), coverage=f"{j['coverage_pct']}%" if "coverage_pct" in j else "")
    return {k: v for k, v in out.items() if v not in ("", None)}


class _Fill(dict):
    def __init__(self, values: dict[str, str], synthetic: bool):
        super().__init__(values)
        self.synthetic = synthetic

    def __missing__(self, key: str) -> str:
        return f"[{key}]"

    def __getitem__(self, key: str) -> str:
        if key not in self.keys():
            return self.__missing__(key)
        v = super().__getitem__(key)
        return f"[synthetic: {v}]" if self.synthetic else v


def _render(template: str, fill: _Fill) -> str:
    return string.Formatter().vformat(template, (), fill)


def build_pack(role: str, level: str, metrics: dict, reports_dir: Path | None = None) -> str:
    p: RoleProfile = PROFILE_BY_ID[role]
    lv = LEVELS[level]
    synthetic = metrics.get("data", {}).get("source") == "synthetic"
    fill = _Fill(metric_values(metrics, reports_dir), synthetic)
    rank = LEVEL_ORDER.index(level)
    bullets = [b for b in p.bullets if LEVEL_ORDER.index(b.min_level) <= rank]
    # senior+ lead with the decision-shaped bullet; juniors lead with the build bullet
    bullets = bullets[::-1][:3] if rank >= 2 else bullets[:3]

    md = [f"# Redline for a {lv['label']} {p.title}", "",
          f"_Family: {FAMILIES[p.family]} · generated by `redline tailor --role {p.id} --level {level}`_", ""]
    if synthetic:
        md += ["> Numbers below come from the **synthetic** demo run and are shown as `[synthetic: x]`. "
               "Re-run on real EDGAR + CRSP data before using any of them. Placeholders like `[p95_ms]` "
               "mean that measurement has not been run yet.", ""]
    if metrics.get("data", {}).get("returns_source") == "free_prices":
        md += ["> **Free-data proxy.** Returns come from **free price data**, not CRSP: no delisting returns, current tickers only (firms that were delisted or renamed are missing), and size may be a dollar-volume proxy. Survivorship bias likely flatters these results; say \"free-data proxy\" wherever you quote them, and re-run on CRSP when you can.", ""]
    md += ["## One-line pitch", "", p.pitch, "",
           "## How to frame it at this level", "", lv["framing"], "",
           "Emphasize: " + "; ".join(lv["emphasize"]) + ".", "",
           "## Lead with", ""] + [f"{i}. {x}" for i, x in enumerate(p.lead_with, 1)]
    md += ["", "## Mention briefly", ""] + [f"- {x}" for x in p.mention_briefly]
    md += ["", "## Leave off the resume for this role", ""] + [f"- {x}" for x in p.leave_out]
    md += ["", "## Resume bullets (pick three)", "",
           "**Redline: LLM-powered SEC filing change detection and alpha research** | "
           + ", ".join(p.keywords[:7]), ""]
    for b in bullets:
        md.append(f"- {_render(b.text, fill)}  ")
        md.append(f"  <sub>evidence: {b.evidence}</sub>")
    md += ["", "## Five-minute demo", ""] + [f"{i}. {_render(x, fill)}" for i, x in enumerate(p.demo, 1)]
    md += ["", "## Interview questions you should expect", ""]
    for q in p.interview:
        md += [f"**{q.question}**  ", f"Where: `{q.where}`  ", f"Say: {q.points}", ""]
    md += [f"## {lv['extra_section']}", ""]
    md += _level_section(level, p)
    md += ["", "## Build next for this role", ""] + [f"- {x}" for x in p.next_extras]
    md += ["", "## ATS keywords this project legitimately covers", "", ", ".join(p.keywords), ""]
    return "\n".join(md)


def _level_section(level: str, p: RoleProfile) -> list[str]:
    if level == "junior":
        return ["Write three honest sentences: one thing that broke and how you found it, one concept you "
                "now understand (e.g. why random k-fold leaks in time series), one thing you'd do differently.",
                f"Prepare to explain every line of the first item under 'Lead with': {p.lead_with[0]}."]
    if level == "mid":
        return ["Pick one trade-off and own it, with the number that decided it. Good candidates:",
                "- Routing threshold: accuracy vs teacher cost (eval_routing_curve)",
                "- TF-IDF vs sentence-transformer embeddings for alignment (speed vs semantic recall)",
                "- Linear vs gradient-boosted ranker (stability on noisy monthly returns)"]
    if level == "senior":
        return ["Name the decision, the alternatives, the evidence, and what would change your mind:",
                "- Point-in-time keying on EDGAR acceptance time instead of period end (rejected: filing date, period end)",
                "- Distill + route instead of LLM-for-everything (rejected: LLM-only on cost; student-only on rare-class recall)",
                "- Deflated Sharpe and a frozen taxonomy instead of reporting the best variant",
                "- Append-only ledger enforced in code, not policy"]
    return ["Present it as a platform others extend:",
            "- Extension points: new document sources (earnings calls) reuse diff → classify → features unchanged",
            "- Contracts: pandera schemas and the API's Pydantic models are the interfaces between teams",
            "- Risk retired: lookahead, survivorship, label leakage, snooping, cost blow-up (each has a check)",
            "- Not built on purpose: real-money execution, intraday data, a custom vector DB",
            "- Roadmap: streaming ingestion → alerts within 60 s; self-hosted student; sector-level Bayesian model"]


def list_profiles() -> str:
    rows = ["| role id | title | family |", "|---|---|---|"]
    rows += [f"| `{p.id}` | {p.title} | {FAMILIES[p.family]} |" for p in PROFILES]
    return "\n".join(rows) + "\n\nLevels: " + ", ".join(LEVEL_ORDER)
