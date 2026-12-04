"""Synthetic SEC-like universe for offline development, tests and CI.

THIS IS NOT REAL DATA. It produces 10-K HTML documents, a filings index, an entity map,
daily returns and factor returns with a *planted* effect: filings whose year-over-year changes
are bad news (by true change type and severity) drift down over the next 60 trading days.

Its purpose is to prove the machinery end to end: the pipeline should recover the planted
effect, and the ablation should show type-aware features beat raw similarity because that is
how the data was built. Numbers from a synthetic run are never research results.
"""

from __future__ import annotations

import string
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from redline.taxonomy import CHANGE_CLASSES, SIGNAL_WEIGHTS
from redline.text import para_hash

# --------------------------------------------------------------------------------------------
# Text templates
# --------------------------------------------------------------------------------------------

SLOTS: dict[str, list[str]] = {
    "topic": ["artificial intelligence", "generative AI models", "climate disclosure rules",
              "data privacy regulation", "tariffs on imported components", "export controls",
              "semiconductor shortages", "cryptocurrency custody", "biometric data",
              "carbon pricing", "digital services taxes", "quantum-safe encryption standards"],
    "region": ["the European Union", "China", "India", "Latin America", "Southeast Asia",
               "the United Kingdom", "Canada", "the Middle East"],
    "metric": ["revenue", "gross margin", "operating income", "bookings", "unit volume",
               "subscriber growth", "free cash flow", "average selling prices"],
    "product": ["cloud platform", "medical devices", "industrial sensors", "consumer apps",
                "specialty chemicals", "payment terminals", "analog chips", "logistics software",
                "electric drivetrains", "generic pharmaceuticals"],
    "tech": ["machine learning models", "third-party large language models", "autonomous systems",
             "open-source software", "cloud hosting providers"],
    "asset": ["our customer databases", "our payment systems", "our manufacturing control systems",
              "our cloud infrastructure"],
    "court": ["United States District Court for the Southern District of New York",
              "United States District Court for the District of Delaware",
              "Superior Court of California", "United States District Court for the Northern District of Illinois"],
    "law": ["the Securities Exchange Act of 1934", "federal antitrust laws", "state consumer protection laws",
            "the Foreign Corrupt Practices Act", "the False Claims Act"],
    "agency": ["Securities and Exchange Commission", "Department of Justice", "Federal Trade Commission",
               "Environmental Protection Agency", "Food and Drug Administration"],
    "matter": ["our revenue recognition practices", "sales to government customers",
               "product safety reports", "pricing practices", "emissions data"],
    "party": ["a non-practicing entity", "a former distributor", "a competitor", "a group of shareholders"],
    "cust": ["Our largest customer", "A single distributor", "Our top two customers",
             "A major government agency customer"],
    "supplier": ["a sole-source contract manufacturer", "a single foundry partner",
                 "one active-ingredient supplier", "a single logistics provider"],
    "component": ["key components", "wafers", "active pharmaceutical ingredients", "battery cells"],
    "area": ["revenue recognition", "inventory valuation", "income tax accounting",
             "lease accounting", "goodwill impairment testing", "IT general controls"],
    "asu": ["2016-02", "2016-13", "2014-09", "2017-04", "2020-06"],
    "reason": ["lower customer demand", "inventory corrections at distributors",
               "pricing pressure", "the loss of a key contract", "macroeconomic uncertainty"],
    "segment": ["enterprise", "small business", "hospital", "automotive", "government"],
    "industry": ["enterprise software", "medical technology", "industrial automation",
                 "consumer internet", "specialty materials", "semiconductors", "payments",
                 "biopharmaceuticals", "logistics", "clean energy"],
    "fx": ["euro", "yen", "renminbi", "British pound", "Mexican peso"],
}

# class -> (section, templates)
EVENT_TEMPLATES: dict[str, tuple[str, list[str]]] = {
    "new_risk": ("1A", [
        "We face increasing risks related to {topic}, which could adversely affect our {metric} and results of operations.",
        "Emerging regulation of {topic} in {region} may require significant changes to our {product} and increase our compliance costs.",
        "Our use of {tech} exposes us to new operational, legal and reputational risks that we may not be able to mitigate.",
        "Cybersecurity incidents targeting {asset} have increased, and a breach could disrupt operations and harm our reputation.",
        "Geopolitical tensions involving {region} could restrict our ability to sell {product} in that market.",
        "Changes in how {segment} customers buy {product} could make our current business model less effective.",
        "A shift toward {topic} by our customers could reduce demand for our existing {product} faster than we can adapt.",
    ]),
    "litigation": ("3", [
        "On {month} {day}, a putative class action was filed against the Company in the {court} alleging violations of {law}.",
        "We received a subpoena from the {agency} requesting documents related to {matter}, and we are cooperating with the inquiry.",
        "The Company is a defendant in patent infringement litigation brought by {party} seeking damages of approximately ${amt} million.",
        "The {agency} has opened a formal investigation into {matter}, and we cannot predict its outcome or any penalties.",
        "{party_cap} has asserted claims against us seeking ${amt} million, and we intend to defend ourselves vigorously.",
    ]),
    "outlook_softening": ("7", [
        "We may not achieve our previously stated {metric} targets, and demand for our {product} has weakened.",
        "We now expect {metric} to decline in the coming fiscal year due to {reason}.",
        "Visibility into customer demand has deteriorated, and we may be required to reduce our workforce and capital spending.",
        "Bookings for our {product} came in below our expectations, and we have lowered our internal forecasts for {metric}.",
    ]),
    "concentration": ("1A", [
        "{cust} accounted for approximately {pct}% of our net revenue, and the loss of this customer would materially harm our results.",
        "We rely on {supplier} for substantially all of our {component}, and any disruption in supply could halt production.",
        "Shipments of our {product} to {segment} customers were concentrated in a small number of accounts this year.",
    ]),
    "liquidity": ("7", [
        "Because of recurring losses in our {product} business, there is substantial doubt about our ability to continue as a going concern within one year.",
        "We may be unable to comply with the financial covenants under our credit facility, which could result in acceleration of ${amt} million of indebtedness.",
        "Our cash and cash equivalents may not be sufficient to fund operations of our {product} business over the next twelve months, and additional financing may not be available on acceptable terms.",
        "Our existing resources may not be adequate to meet our obligations as they come due over the next {n} months.",
        "We have drawn the remaining ${amt} million available under our revolving facility and are evaluating strategic alternatives for our {product} business.",
    ]),
    "accounting": ("7", [
        "We identified a material weakness in our internal control over financial reporting related to {area}.",
        "We restated our previously issued financial statements to correct errors in {area}.",
        "Our independent registered public accounting firm resigned, and we are in the process of engaging a successor auditor.",
        "Errors were identified in previously reported {metric}, and certain prior-period amounts related to {area} have been revised.",
    ]),
}

SEVERITY_CUES = {
    1: ("Although we do not believe this is currently material, ", ""),
    2: ("", ""),
    3: ("", " The impact on our business could be significant."),
    4: ("", " This could materially and adversely affect our financial condition and results of operations."),
    5: ("", " This could threaten our ability to continue operations."),
}

STABLE_TEMPLATES: dict[str, list[str]] = {
    "1A": [
        "{name} competes in the {industry} market, where many competitors have greater financial, technical and marketing resources than we do.",
        "Our {product} revenue depends on continued adoption by {segment} customers, and adoption may be slower than we anticipate.",
        "Fluctuations in the {fx} exchange rate may affect our reported results because a portion of our costs are denominated in that currency.",
        "We depend on the continued service of our senior management and key {product} engineers, and the loss of any of them could disrupt our business.",
        "Our ability to protect our intellectual property is limited, and competitors may develop products similar to our {product}.",
        "Changes in tax laws in {region} could increase our effective tax rate and reduce our net income.",
        "Our {product} results of operations fluctuate from quarter to quarter, which makes our future performance in {region} difficult to predict.",
        "Acquisitions we pursue may not deliver the expected benefits and could divert management attention from our core {product} business.",
        "Natural disasters, pandemics or other catastrophic events could interrupt our {product} operations in {region}.",
    ],
    "3": [
        "From time to time, we are involved in legal proceedings arising in the ordinary course of business, none of which we currently believe will have a material adverse effect on us.",
    ],
    "7": [
        "Revenue from our {product} is recognized when control transfers to the customer, generally upon shipment or as services are delivered.",
        "Operating expenses consist primarily of personnel costs, facilities and marketing programs supporting our {segment} customers.",
        "We fund operations primarily through cash generated from operations and, when needed, borrowings under our revolving credit facility.",
    ],
}

OUTLOOK_BASE = "We expect continued growth in {metric} driven by strong demand for our {product} across {segment} customers."
OUTLOOK_SOFT = "We no longer expect growth in {metric}, as demand for our {product} across {segment} customers has softened."

# Common boilerplate shared across firms; the variant changes over time (template updates).
BOILERPLATE_VARIANTS: list[list[str]] = [
    [
        "This report contains forward-looking statements within the meaning of the Private Securities Litigation Reform Act of 1995, which involve risks and uncertainties.",
        "This Annual Report on Form 10-K contains forward-looking statements within the meaning of the Private Securities Litigation Reform Act of 1995 that are subject to risks and uncertainties.",
        "This Annual Report on Form 10-K, including the sections entitled Risk Factors and Management's Discussion and Analysis, contains forward-looking statements within the meaning of the Private Securities Litigation Reform Act of 1995.",
    ],
    [
        "Investors should carefully consider the risks described below, together with other information in this report, before making an investment decision.",
        "You should carefully consider the risks and uncertainties described below, together with all of the other information in this Annual Report on Form 10-K, before deciding to invest in our securities.",
        "An investment in our securities involves a high degree of risk; you should carefully consider the risks described below and all other information in this Annual Report on Form 10-K.",
    ],
]

MINOR_SWAPS = [("could", "may"), ("significant", "material"), ("adversely affect", "harm"),
               ("we anticipate", "we expect"), ("greater", "substantially greater"),
               ("difficult", "challenging")]

SECTORS = ["Technology", "Healthcare", "Industrials", "Consumer", "Materials", "Financials",
           "Energy", "Communication", "Utilities", "Real Estate"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
NAME_A = ["Apex", "Blue", "Cedar", "Delta", "Ember", "Falcon", "Granite", "Harbor", "Iron",
          "Juniper", "Keystone", "Lumen", "Meridian", "Northway", "Orion", "Pioneer", "Quarry",
          "Ridge", "Summit", "Tidal", "Union", "Vector", "Willow", "Zenith"]
NAME_B = ["Systems", "Holdings", "Technologies", "Therapeutics", "Industries", "Networks",
          "Materials", "Labs", "Dynamics", "Brands", "Logistics", "Energy"]
SECTION_TITLES = {
    "1": "Item 1. Business",
    "1A": "Item 1A. Risk Factors",
    "1B": "Item 1B. Unresolved Staff Comments",
    "3": "Item 3. Legal Proceedings",
    "4": "Item 4. Mine Safety Disclosures",
    "7": "Item 7. Management's Discussion and Analysis of Financial Condition and Results of Operations",
    "7A": "Item 7A. Quantitative and Qualitative Disclosures About Market Risk",
    "8": "Item 8. Financial Statements and Supplementary Data",
}

FACTOR_COLS = ["mkt_rf", "smb", "hml", "rmw", "cma", "umd"]


@dataclass(frozen=True)
class UniverseSpec:
    n_firms: int = 300
    start_year: int = 2012
    end_year: int = 2023
    seed: int = 7
    drift_per_unit: float = 0.0025  # total 60-day abnormal drift per unit of signed bad news
    drift_days: int = 60


class _Filler:
    def __init__(self, rng: np.random.Generator, firm_slots: dict[str, str]):
        self.rng = rng
        self.firm_slots = firm_slots

    def __call__(self, template: str) -> str:
        values = dict(self.firm_slots)
        for key, options in SLOTS.items():
            if key not in values:
                values[key] = options[int(self.rng.integers(len(options)))]
        values["amt"] = str(int(self.rng.integers(5, 900)))
        values["pct"] = str(int(self.rng.integers(10, 45)))
        values["month"] = MONTHS[int(self.rng.integers(12))]
        values["day"] = str(int(self.rng.integers(1, 28)))
        values["n"] = str(int(self.rng.integers(6, 18)))
        values["party_cap"] = values["party"][0].upper() + values["party"][1:]
        return template.format(**values)


LEADS = ["", "", "", "", "In addition, ", "As previously disclosed, ", "During the fiscal year, ",
         "Furthermore, ", "As a result of recent developments, "]


def _with_lead(text: str, rng: np.random.Generator) -> str:
    lead = LEADS[int(rng.integers(len(LEADS)))]
    return lead + text[0].lower() + text[1:] if lead else text


def _with_severity(text: str, sev: int) -> str:
    pre, post = SEVERITY_CUES[sev]
    if pre:
        text = pre + text[0].lower() + text[1:]
    return text + post


def _minor_edit(text: str, rng: np.random.Generator) -> str:
    swaps = [(a, b) for a, b in MINOR_SWAPS if a in text] + [(b, a) for a, b in MINOR_SWAPS if b in text]
    if swaps:
        a, b = swaps[int(rng.integers(len(swaps)))]
        return text.replace(a, b, 1)
    return text.replace(".", ", in our view.", 1) if text.endswith(".") else text + " "


def _ticker(rng: np.random.Generator, used: set[str]) -> str:
    while True:
        t = "".join(rng.choice(list(string.ascii_uppercase), size=int(rng.integers(3, 5))))
        if t not in used:
            used.add(t)
            return t


def _render_html(name: str, form: str, fy: int, sections: dict[str, list[str]], industry: str) -> str:
    toc = "".join(
        f"<tr><td>{SECTION_TITLES[k].split('.')[0]}.</td><td>{SECTION_TITLES[k].split('. ', 1)[1]}</td><td>{i * 7 + 3}</td></tr>"
        for i, k in enumerate(SECTION_TITLES)
    )
    body = [f"<html><head><title>{name} {form} {fy}</title></head><body>",
            "<p style='text-align:center'><b>UNITED STATES SECURITIES AND EXCHANGE COMMISSION</b></p>",
            f"<p>FORM {form}</p><p>ANNUAL REPORT FOR THE FISCAL YEAR {fy}</p>",
            f"<table>{toc}</table>",
            "<p><b>PART I</b></p>"]
    for key, title in SECTION_TITLES.items():
        body.append(f"<p><b>{title}</b></p>")
        paras = sections.get(key)
        if key == "1":
            paras = [f"{name} is a {industry} company. We design, manufacture and sell products and services to customers worldwide."]
        elif key in ("1B", "4"):
            paras = ["None." if key == "1B" else "Not applicable."]
        elif key == "7A":
            paras = ["We are exposed to market risks, including changes in interest rates and foreign currency exchange rates."]
        elif key == "8":
            paras = ["The financial statements required by this item are included at the end of this report."]
        for p in paras or []:
            body.append(f"<p>{p}</p>")
        if key == "4":
            body.append("<p><b>PART II</b></p>")
    body.append("</body></html>")
    return "\n".join(body)


def generate_universe(spec: UniverseSpec, raw_dir: Path) -> dict[str, pd.DataFrame]:
    """Write synthetic 10-K HTML under raw_dir and return index/reference/market/truth tables."""
    rng = np.random.default_rng(spec.seed)
    raw_dir.mkdir(parents=True, exist_ok=True)

    # ---------------- firms + entity map ----------------
    used: set[str] = set()
    firms = []
    for i in range(spec.n_firms):
        firms.append({
            "cik": 1_000_000 + i * 37,
            "permno": 10_000 + i,
            "ticker": _ticker(rng, used),
            "name": f"{NAME_A[i % len(NAME_A)]} {NAME_B[(i * 7) % len(NAME_B)]} {'Inc.' if i % 3 else 'Corp.'}",
            "sector": SECTORS[int(rng.integers(len(SECTORS)))],
            "fye_month": int(rng.choice([3, 6, 9, 12], p=[0.12, 0.13, 0.15, 0.60])),
            "log_mcap0": float(rng.normal(7.0, 1.5)),
            "beta_mkt": float(rng.normal(1.0, 0.3)),
            "beta_smb": float(rng.normal(0.2, 0.4)),
            "beta_hml": float(rng.normal(0.0, 0.4)),
            "idio_vol": 0.0,
            "industry": SLOTS["industry"][int(rng.integers(len(SLOTS["industry"])))],
        })
    firms_df = pd.DataFrame(firms)
    size_z = (firms_df["log_mcap0"] - firms_df["log_mcap0"].mean()) / firms_df["log_mcap0"].std()
    firms_df["idio_vol"] = 0.018 * np.exp(-0.2 * size_z)
    firms_df["book_to_market"] = np.exp(rng.normal(-0.6, 0.5, len(firms_df)))

    # ---------------- market calendar + factors ----------------
    dates = pd.bdate_range(f"{spec.start_year - 1}-01-01", f"{spec.end_year + 1}-12-31")
    n_days = len(dates)
    factors = pd.DataFrame({
        "date": dates,
        "mkt_rf": rng.normal(0.00035, 0.011, n_days),
        "smb": rng.normal(0.0, 0.005, n_days),
        "hml": rng.normal(0.0, 0.005, n_days),
        "rmw": rng.normal(0.0001, 0.004, n_days),
        "cma": rng.normal(0.0, 0.004, n_days),
        "umd": rng.normal(0.0002, 0.007, n_days),
        "rf": 0.00006,
    })

    # ---------------- filings, paragraphs, truth ----------------
    filings: list[dict] = []
    truth: list[dict] = []
    entity_rows: list[dict] = []
    delist: dict[int, pd.Timestamp] = {}
    distress_final = {}
    drift_events: list[tuple[int, pd.Timestamp, float]] = []

    for f in firms_df.itertuples(index=False):
        firm_slots = {k: SLOTS[k][int(rng.integers(len(SLOTS[k])))] for k in
                      ("product", "segment", "region", "fx", "metric")}
        firm_slots["name"] = f.name
        firm_slots["industry"] = f.industry
        fill = _Filler(rng, firm_slots)

        sections: dict[str, list[str]] = {
            "1A": [BOILERPLATE_VARIANTS[0][0], BOILERPLATE_VARIANTS[1][0]]
                  + [fill(t) for t in rng.choice(STABLE_TEMPLATES["1A"], size=6, replace=False)],
            "3": [fill(STABLE_TEMPLATES["3"][0])],
            "7": [fill(t) for t in STABLE_TEMPLATES["7"]] + [fill(OUTLOOK_BASE)],
        }
        base_txt = sections["7"][-1]
        outlook_soft = OUTLOOK_SOFT.format(**{**firm_slots, "metric": firm_slots["metric"]})
        boiler_stage = [0, 0]
        d = float(rng.normal(0, 1))
        seq = 0

        # ticker change for ~5% of firms
        change_year = int(rng.integers(spec.start_year + 2, spec.end_year)) if rng.random() < 0.05 else None
        ticker = f.ticker
        start = pd.Timestamp(f"{spec.start_year - 1}-01-01")
        if change_year:
            new_ticker = _ticker(rng, used)
            cut = pd.Timestamp(f"{change_year}-07-01")
            entity_rows.append({"cik": f.cik, "permno": f.permno, "ticker": ticker, "name": f.name,
                                "valid_from": start, "valid_to": cut - pd.Timedelta(days=1)})
            entity_rows.append({"cik": f.cik, "permno": f.permno, "ticker": new_ticker,
                                "name": f.name.replace("Inc.", "Group Inc."),
                                "valid_from": cut, "valid_to": pd.Timestamp("2099-12-31")})
        else:
            entity_rows.append({"cik": f.cik, "permno": f.permno, "ticker": ticker, "name": f.name,
                                "valid_from": start, "valid_to": pd.Timestamp("2099-12-31")})

        for fy in range(spec.start_year, spec.end_year + 1):
            d = 0.6 * d + float(rng.normal(0, 1))
            events: list[tuple[str, int]] = []
            year_start = len(truth)
            if fy > spec.start_year:
                # minor, non-substantive edits
                for sec, paras in sections.items():
                    for j, p in enumerate(paras):
                        if rng.random() < 0.12:
                            new = _minor_edit(p, rng)
                            if new != p:
                                paras[j] = new
                                # cosmetic rewording: by the labeling rules this is a
                                # boilerplate_update if the aligner surfaces it at all
                                truth.append({"cik": f.cik, "fiscal_year": fy, "section": sec,
                                              "text": new, "prev_text": p, "kind": "minor_edit",
                                              "label": "boilerplate_update", "severity": 1})
                n_events = min(int(rng.poisson(1.2 + 0.8 * max(d, 0.0))), 6)
                base_p = np.array([0.26, 0.14, 0.10, 0.12, 0.08, 0.05, 0.07, 0.18])
                tilt = np.array([1, 1, 1, 1, 1, 1, 1, 1], dtype=float)
                for k, c in enumerate(CHANGE_CLASSES):
                    if c in ("litigation", "outlook_softening", "concentration", "liquidity", "accounting"):
                        tilt[k] = np.exp(0.6 * d)
                probs = base_p * tilt / (base_p * tilt).sum()
                for _ in range(n_events):
                    c = CHANGE_CLASSES[int(rng.choice(len(CHANGE_CLASSES), p=probs))]
                    if c in ("litigation", "outlook_softening", "concentration", "liquidity", "accounting"):
                        sev = int(np.clip(round(2.5 + 0.8 * d + rng.normal(0, 0.8)), 1, 5))
                    elif c == "boilerplate_update":
                        sev = 1
                    else:
                        sev = int(np.clip(round(2 + rng.normal(0, 1)), 1, 5))

                    if c == "removed_risk":
                        candidates = [j for j, p in enumerate(sections["1A"])
                                      if p not in BOILERPLATE_VARIANTS[0] + BOILERPLATE_VARIANTS[1]]
                        if len(candidates) <= 3:
                            continue
                        j = candidates[int(rng.integers(len(candidates)))]
                        gone = sections["1A"].pop(j)
                        sev = 2
                        truth.append({"cik": f.cik, "fiscal_year": fy, "section": "1A", "text": gone,
                                      "prev_text": gone, "kind": "deleted", "label": c, "severity": sev})
                    elif c == "boilerplate_update":
                        which = int(rng.integers(2))
                        if boiler_stage[which] >= 2:
                            continue
                        old = BOILERPLATE_VARIANTS[which][boiler_stage[which]]
                        boiler_stage[which] += 1
                        new = BOILERPLATE_VARIANTS[which][boiler_stage[which]]
                        if old not in sections["1A"]:
                            continue
                        sections["1A"][sections["1A"].index(old)] = new
                        truth.append({"cik": f.cik, "fiscal_year": fy, "section": "1A", "text": new,
                                      "prev_text": old, "kind": "edited", "label": c, "severity": sev})
                    elif c == "outlook_softening" and base_txt in sections["7"]:
                        sections["7"][sections["7"].index(base_txt)] = _with_severity(outlook_soft, sev)
                        truth.append({"cik": f.cik, "fiscal_year": fy, "section": "7",
                                      "text": _with_severity(outlook_soft, sev), "prev_text": base_txt,
                                      "kind": "edited", "label": c, "severity": sev})
                    else:
                        sec, temps = EVENT_TEMPLATES[c]
                        text = _with_severity(_with_lead(fill(temps[int(rng.integers(len(temps)))]), rng), sev)
                        if rng.random() < 0.2 and c in ("outlook_softening", "liquidity", "accounting"):
                            sec = "1A"
                        sections[sec].append(text)
                        truth.append({"cik": f.cik, "fiscal_year": fy, "section": sec, "text": text,
                                      "prev_text": None, "kind": "added", "label": c, "severity": sev})
                    events.append((c, sev))
                # disclosures resolved: old litigation gets dropped sometimes
                if len(sections["3"]) > 2 and rng.random() < 0.3:
                    gone = sections["3"].pop(1)
                    truth.append({"cik": f.cik, "fiscal_year": fy, "section": "3", "text": gone,
                                  "prev_text": gone, "kind": "deleted", "label": "removed_risk",
                                  "severity": 2})
                    events.append(("removed_risk", 2))

            # timing: period end, acceptance timestamp (point-in-time key)
            period_end = pd.Timestamp(year=fy, month=f.fye_month, day=1) + pd.offsets.MonthEnd(0)
            filed = period_end + pd.Timedelta(days=int(rng.integers(55, 86)))
            while filed.weekday() >= 5:
                filed += pd.Timedelta(days=1)
            minutes = int(rng.integers(6 * 60, 21 * 60 + 30))
            accepted_at = filed + pd.Timedelta(minutes=minutes)
            if accepted_at > pd.Timestamp(f"{spec.end_year + 1}-11-30"):
                continue
            if f.permno in delist and accepted_at >= delist[f.permno]:
                break
            seq += 1
            accession = f"{f.cik:010d}-{fy % 100 + 1:02d}-{seq:06d}"
            html = _render_html(f.name, "10-K", fy, sections, f.industry)
            path = raw_dir / str(f.cik) / f"{accession}.html"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(html, encoding="utf-8")
            filings.append({"cik": f.cik, "accession": accession, "form": "10-K", "fiscal_year": fy,
                            "period_end": period_end, "accepted_at": accepted_at,
                            "path": str(path.relative_to(raw_dir))})
            for row in truth[year_start:]:
                row["accession"] = accession
            signed = sum(SIGNAL_WEIGHTS[c] * s for c, s in events)
            if events:
                drift_events.append((f.permno, accepted_at, signed))

        distress_final[f.permno] = d
        # delisting for the most distressed tail
        if d > 1.6 and rng.random() < 0.5:
            delist[f.permno] = pd.Timestamp(f"{int(rng.integers(spec.start_year + 4, spec.end_year + 1))}-{int(rng.integers(1, 12)):02d}-15")

    # drop filings and truth after delisting
    filings_df = pd.DataFrame(filings)
    truth_df = pd.DataFrame(truth)
    if not truth_df.empty:
        truth_df = truth_df.dropna(subset=["accession"])
    permno_of = dict(zip(firms_df["cik"], firms_df["permno"], strict=True))
    if delist:
        keep = [not (permno_of[c] in delist and a >= delist[permno_of[c]])
                for c, a in zip(filings_df["cik"], filings_df["accepted_at"], strict=True)]
        filings_df = filings_df[keep].reset_index(drop=True)
        truth_df = truth_df[truth_df["accession"].isin(filings_df["accession"])].reset_index(drop=True)
    truth_df["text_hash"] = truth_df["text"].map(para_hash)

    # ---------------- daily stock returns with planted drift ----------------
    fac = factors[FACTOR_COLS].to_numpy()
    rows = []
    date_index = pd.Index(dates)
    drift = {p: np.zeros(n_days) for p in firms_df["permno"]}
    for permno, accepted_at, signed in drift_events:
        start = date_index.searchsorted(accepted_at.normalize() + (pd.Timedelta(days=1) if accepted_at.hour >= 16 else pd.Timedelta(0)))
        end = min(start + spec.drift_days, n_days)
        if start < n_days:
            drift[permno][start:end] += spec.drift_per_unit * signed / spec.drift_days
    for f in firms_df.itertuples(index=False):
        betas = np.array([f.beta_mkt, f.beta_smb, f.beta_hml, 0.0, 0.0, 0.0])
        eps = rng.normal(0, f.idio_vol, n_days)
        ret = factors["rf"].to_numpy() + fac @ betas + eps + drift[f.permno]
        log_cap = f.log_mcap0 + np.cumsum(np.log1p(ret))
        df = pd.DataFrame({"permno": f.permno, "date": dates, "ret": ret,
                           "mcap": np.exp(log_cap), "dlret": np.nan})
        if f.permno in delist:
            cut = delist[f.permno]
            df = df[df["date"] <= cut].copy()
            if len(df):
                df.loc[df.index[-1], "dlret"] = -0.30
        rows.append(df)
    returns = pd.concat(rows, ignore_index=True)

    entity = pd.DataFrame(entity_rows)
    firms_out = firms_df[["cik", "permno", "ticker", "name", "sector", "fye_month", "book_to_market"]].copy()
    firms_out["delisted_on"] = firms_out["permno"].map(delist)
    filing_truth = (truth_df.dropna(subset=["label"])
                    .assign(w=lambda t: t["label"].map(SIGNAL_WEIGHTS) * t["severity"])
                    .groupby("accession")["w"].sum().rename("planted_signed_news").reset_index())
    return {
        "filings_index": filings_df,
        "entity_map": entity,
        "firms": firms_out,
        "daily_returns": returns,
        "factors_daily": factors,
        "truth_paragraphs": truth_df,
        "truth_filings": filing_truth,
    }
