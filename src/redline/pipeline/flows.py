"""The daily DAG: ingest -> parse -> diff -> classify -> features -> research -> score -> monitor -> report.

Plain Python so it runs anywhere (tests, CI, a laptop). `redline.pipeline.prefect_flow` wraps
the same steps as Prefect tasks for scheduling, retries and backfills in production.
Each step is fingerprinted (config + input files) and skipped when nothing changed.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from redline.classify.baselines import EmbeddingLogReg, KeywordClassifier, model_input
from redline.classify.cache import LabelCache
from redline.classify.calibration import apply_temperature, expected_calibration_error
from redline.classify.evaluate import confusion, kappa, ladder_row, per_class
from redline.classify.gold import assert_no_leakage, synthetic_gold, validate_gold
from redline.classify.routing import route, routing_curve
from redline.classify.student import Student
from redline.classify.teacher import (
    ClaudeTeacher,
    SimulatedTeacher,
    label_with_cache,
    teacher_cost_per_paragraph,
)
from redline.config import Settings
from redline.diff.align import Thresholds, diff_filings, tune_unchanged_threshold
from redline.diff.boilerplate import flag_boilerplate
from redline.diff.embed import cosine_matrix, get_embedder
from redline.features.build import (
    LLM_FEATURES,
    SIM_FEATURES,
    filing_features,
    monthly_panel,
    rank_normalize,
)
from redline.ingest.parse import parse_filing
from redline.ingest.synthetic import UniverseSpec, generate_universe
from redline.pipeline import monitoring
from redline.pipeline.tracking import ModelRegistry, RunTracker, snapshot_hash
from redline.portfolio.optimizer import neutral_weights
from redline.portfolio.paper import BackfillError, PaperLedger
from redline.reference.entity import effective_trading_date, resolve_point_in_time
from redline.reference.market import monthly_factors, monthly_returns
from redline.research.backtest import event_study_groups, run_research
from redline.research.event_study import cars, summarize_cars
from redline.research.walkforward import WalkForwardConfig, _fit_predict
from redline.storage import Lake
from redline.taxonomy import CHANGE_CLASSES
from redline.validation.schemas import (
    ChangeSchema,
    FeatureSchema,
    FilingsIndexSchema,
    LabelSchema,
    ParagraphSchema,
    quality_checks,
)

log = logging.getLogger("redline.pipeline")

def _code_version() -> str:
    """Hash of the package source, so a code change invalidates cached steps."""
    h = hashlib.sha1()
    for p in sorted(Path(__file__).resolve().parents[1].rglob("*.py")):
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


CODE_VERSION = _code_version()

STEPS = ["ingest", "parse", "diff", "classify", "features", "research", "score", "monitor", "report"]


@dataclass
class PipelineConfig:
    source: str = "synthetic"          # "synthetic" | "edgar"
    n_firms: int = 300
    start_year: int = 2012
    end_year: int = 2023
    seed: int = 7
    embedder: str = "tfidf"            # or a sentence-transformers model id
    teacher: str = "auto"              # "auto" | "simulated" | "claude"
    teacher_sample: int = 20_000
    gold_size: int = 500
    route_threshold: float = 0.7
    first_test_year: int = 2016
    workers: int = 4


def _parse_one(args: tuple[str, str, str, str, int, int]) -> list[dict]:
    path, accession, form, raw_root, cik, fy = args
    html = (Path(raw_root) / path).read_text(encoding="utf-8", errors="ignore")
    return [{"accession": accession, "cik": cik, "fiscal_year": fy, "form": form,
             "section": p.section, "position": p.position, "text": p.text, "text_hash": p.text_hash}
            for p in parse_filing(html, form)]


@dataclass
class Pipeline:
    settings: Settings
    cfg: PipelineConfig = field(default_factory=PipelineConfig)

    def __post_init__(self) -> None:
        self.settings.ensure_dirs()
        self.lake = Lake(self.settings.lake)
        self.manifest_path = self.settings.data_dir / "manifest.json"
        self.manifest = json.loads(self.manifest_path.read_text()) if self.manifest_path.exists() else {}
        self.tracker = RunTracker(self.settings.runs_dir)
        self.tracker.log_params(**asdict(self.cfg))
        self.registry = ModelRegistry(self.settings.models_dir / "registry.json")
        self.dq_issues: list[str] = []
        self.timings: dict[str, float] = {}
        self.skipped: list[str] = []
        self.metrics_path = self.settings.reports_dir / "metrics.json"

    # ------------------------------------------------------------------ plumbing
    def _fingerprint(self, step: str, inputs: list[str]) -> str:
        h = hashlib.sha1(json.dumps({"step": step, "cfg": asdict(self.cfg), "code": CODE_VERSION},
                                    sort_keys=True).encode())
        for name in inputs:
            p = self.lake.path(name)
            if p.exists():
                st = p.stat()
                h.update(f"{name}:{st.st_size}:{st.st_mtime_ns}".encode())
        return h.hexdigest()

    def _dq(self, stage: str, df: pd.DataFrame, **kw) -> None:
        rep = quality_checks(stage, df, **kw)
        self.dq_issues += [f"{stage}: {i}" for i in rep.issues]

    def _metrics(self) -> dict:
        return json.loads(self.metrics_path.read_text()) if self.metrics_path.exists() else {}

    def _pipeline_metrics(self) -> dict:
        return {"step_seconds": dict(self.timings), "skipped_steps": list(self.skipped),
                "total_seconds": round(sum(self.timings.values()), 1),
                "data_quality_issues": self.dq_issues}

    def _save_metrics(self, section: str, values: dict) -> None:
        m = self._metrics()
        m[section] = values
        self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
        self.metrics_path.write_text(json.dumps(m, indent=2, default=_jsonable))
        self.tracker.log_metrics(section, values)

    def run(self, steps: list[str] | None = None, force: bool = False) -> dict:
        steps = steps or STEPS
        io = {"ingest": ([], ["filings_index"]), "parse": (["filings_index"], ["paragraphs_done"]),
              "diff": (["filings_index", "paragraphs_done"], ["changes"]),
              "classify": (["changes"], ["labels"]), "features": (["labels", "changes"], ["features"]),
              "research": (["features"], ["scores_oos"]), "score": (["features"], []),
              "monitor": (["labels"], []), "report": ([], [])}
        for step in steps:
            inputs, outputs = io[step]
            fp = self._fingerprint(step, inputs)
            if (not force and self.manifest.get(step) == fp and outputs
                    and all(self.lake.exists(o) for o in outputs)):
                log.info("step %-9s up to date, skipping", step)
                self.skipped.append(step)
                continue
            t0 = time.time()
            log.info("step %-9s running", step)
            getattr(self, f"step_{step}")()
            self.timings[step] = round(time.time() - t0, 2)
            log.info("step %-9s done in %.1fs", step, self.timings[step])
            self.manifest[step] = self._fingerprint(step, inputs)
            self.manifest_path.write_text(json.dumps(self.manifest, indent=2))
        self._save_metrics("pipeline", self._pipeline_metrics())
        self.tracker.data_snapshot = snapshot_hash([self.lake.path(n) for n in
                                                    ("filings_index", "changes", "labels", "features")])
        self.tracker.finish()
        return self._metrics()

    # ------------------------------------------------------------------ steps
    def step_ingest(self) -> None:
        if self.cfg.source != "synthetic":
            self._check_real_lake()
            return
        spec = UniverseSpec(n_firms=self.cfg.n_firms, start_year=self.cfg.start_year,
                            end_year=self.cfg.end_year, seed=self.cfg.seed)
        u = generate_universe(spec, self.settings.raw_dir)
        FilingsIndexSchema.validate(u["filings_index"])
        self._dq("filings_index", u["filings_index"], key="accession")
        for name in ("filings_index", "entity_map", "firms", "daily_returns", "factors_daily"):
            self.lake.write(name, u[name])
        u["truth_paragraphs"].to_parquet(self.settings.truth_dir / "paragraphs.parquet", index=False)
        u["truth_filings"].to_parquet(self.settings.truth_dir / "filings.parquet", index=False)
        self._save_metrics("data", {"source": "synthetic", "firms": int(u["firms"].shape[0]),
                                    "filings": int(len(u["filings_index"])),
                                    "years": f"{self.cfg.start_year}-{self.cfg.end_year}",
                                    "daily_return_rows": int(len(u["daily_returns"]))})

    def _check_real_lake(self) -> None:
        """Real data is loaded by `redline ingest-edgar` + `redline load-real`; here we only check
        that every input table is present and record what the run is based on."""
        need = ("filings_index", "entity_map", "firms", "daily_returns", "factors_daily")
        missing = [n for n in need if not self.lake.exists(n)]
        if missing:
            raise SystemExit(f"missing lake tables {missing}: run `redline ingest-edgar` then "
                             "`redline load-real` (see docs/real-data.md)")
        src_path = self.settings.lake / "source.json"
        src = json.loads(src_path.read_text()) if src_path.exists() else {"returns_source": "unknown"}
        idx = self.lake.read("filings_index")
        FilingsIndexSchema.validate(idx)
        self._dq("filings_index", idx, key="accession")
        self._save_metrics("data", {"source": "edgar", "returns_source": src.get("returns_source", "unknown"),
                                    "firms": int(idx["cik"].nunique()), "filings": int(len(idx)),
                                    "years": f"{int(idx['fiscal_year'].min())}-{int(idx['fiscal_year'].max())}",
                                    "daily_return_rows": int(len(self.lake.read("daily_returns")))})

    def step_parse(self) -> None:
        idx = self.lake.read("filings_index")
        done_path = self.lake.path("paragraphs_done")
        done = set(pd.read_parquet(done_path)["accession"]) if done_path.exists() else set()
        todo = idx[~idx["accession"].isin(done)]
        log.info("parse: %d new filings (%d already parsed)", len(todo), len(done))
        args = [(r.path, r.accession, r.form, str(self.settings.raw_dir), int(r.cik), int(r.fiscal_year))
                for r in todo.itertuples(index=False)]
        rows: list[dict] = []
        t0 = time.time()
        if args:
            with ProcessPoolExecutor(self.cfg.workers) as pool:
                for chunk in pool.map(_parse_one, args, chunksize=32):
                    rows.extend(chunk)
        new = pd.DataFrame(rows)
        if len(new):
            ParagraphSchema.validate(new)
            self._dq("paragraphs", new, length_col="text")
            existing = self.lake.read_partitioned("paragraphs") if (self.lake.root / "paragraphs").exists() else None
            allp = pd.concat([existing, new], ignore_index=True) if existing is not None else new
            allp["fiscal_year"] = allp["fiscal_year"].astype(int)
            self.lake.write_partitioned("paragraphs", allp, ["fiscal_year", "form"])
            missing = set(todo["accession"]) - set(new["accession"])
            if missing:
                self.dq_issues.append(f"parse: {len(missing)} filings produced no sections")
        self.lake.write("paragraphs_done", pd.DataFrame({"accession": sorted(done | set(new.get("accession", [])))}))
        n = len(args)
        self._save_metrics("parse", {"filings_parsed": n, "paragraphs": int(len(new)),
                                     "filings_per_second": round(n / max(time.time() - t0, 1e-6), 1)})

    def _filings(self) -> pd.DataFrame:
        idx = self.lake.read("filings_index")
        em = self.lake.read("entity_map")
        fac = self.lake.read("factors_daily")
        f = resolve_point_in_time(idx, em)
        f["effective_date"] = effective_trading_date(f["accepted_at"], pd.DatetimeIndex(fac["date"]))
        key = {(c, fm, fy): a for c, fm, fy, a in f[["cik", "form", "fiscal_year", "accession"]].itertuples(index=False)}
        f["prev_accession"] = [key.get((c, fm, fy - 1)) for c, fm, fy in
                               f[["cik", "form", "fiscal_year"]].itertuples(index=False)]
        unmapped = int(f["permno"].isna().sum())
        if unmapped:
            log.warning("%d filings have no valid permno at acceptance time", unmapped)
        return f

    def step_diff(self) -> None:
        filings = self._filings()
        self.lake.write("filings", filings)
        para = self.lake.read_partitioned("paragraphs")
        para["fiscal_year"] = para["fiscal_year"].astype(int)
        first_years = para[para["fiscal_year"] < int(para["fiscal_year"].min()) + 3]
        embedder = get_embedder(self.cfg.embedder).fit(first_years["text"].drop_duplicates().tolist())
        pairs = filings.dropna(subset=["prev_accession"])[["accession", "prev_accession"]]
        t0 = time.time()
        changes, sims = diff_filings(para, pairs, embedder, Thresholds())
        secs = time.time() - t0
        boiler = flag_boilerplate(para[["cik", "fiscal_year", "text", "text_hash"]])
        changes["is_boilerplate"] = changes["text_hash"].isin(boiler)
        ChangeSchema.validate(changes)
        self._dq("changes", changes.drop(columns=["prev_text"]), length_col="text")
        self.lake.write("changes", changes)
        self.lake.write("section_similarity", sims)
        out = {"filing_pairs": int(len(pairs)), "changed_paragraphs": int(len(changes)),
               "by_type": changes["change_type"].value_counts().to_dict(),
               "boilerplate_flagged": int(changes["is_boilerplate"].sum()),
               "pairs_per_second": round(len(pairs) / max(secs, 1e-6), 1), "embedder": embedder.name}
        truth_path = self.settings.truth_dir / "paragraphs.parquet"
        if truth_path.exists():  # synthetic only: tune/validate the "unchanged" threshold
            t = pd.read_parquet(truth_path)
            ed = t[t["kind"].isin(["edited", "minor_edit"])].dropna(subset=["prev_text"]).head(3000)
            if len(ed):
                a = embedder.encode(ed["text"].tolist())
                b = embedder.encode(ed["prev_text"].tolist())
                s = np.asarray(cosine_matrix(a, b)).diagonal()
                thr, f1 = tune_unchanged_threshold(s, (ed["kind"] == "edited").to_numpy())
                out["threshold_tuning"] = {"best_unchanged_threshold": thr, "f1": f1,
                                           "frozen_threshold": Thresholds().unchanged}
        self._save_metrics("diff", out)

    def _teacher(self):
        kind = self.cfg.teacher
        if kind == "auto":
            kind = "simulated" if self.cfg.source == "synthetic" else "claude"
        if kind == "claude":
            return ClaudeTeacher(model=self.settings.teacher_model)
        truth_path = self.settings.truth_dir / "paragraphs.parquet"
        if not truth_path.exists():
            raise SystemExit("the simulated teacher needs synthetic ground truth; use --teacher claude on real data")
        return SimulatedTeacher(truth=pd.read_parquet(truth_path), seed=self.cfg.seed)

    def step_classify(self) -> None:
        ch = self.lake.read("changes")
        items = ch[~ch["is_boilerplate"]].drop_duplicates("text_hash").reset_index(drop=True)
        items["input"] = [model_input(c, s, t) for c, s, t in zip(items.change_type, items.section, items.text, strict=True)]
        teacher = self._teacher()
        cache = LabelCache(self.settings.cache_db)
        out: dict = {"teacher": teacher.version, "paragraphs_to_classify": int(len(items))}

        # ---- gold set (held out of all training)
        truth_path = self.settings.truth_dir / "paragraphs.parquet"
        gold_path = Path("eval/gold/gold.parquet")
        gold_b = None
        if truth_path.exists():
            gold, gold_b = synthetic_gold(items, pd.read_parquet(truth_path), n=self.cfg.gold_size, seed=self.cfg.seed)
        elif gold_path.exists():
            gold = validate_gold(pd.read_parquet(gold_path)).merge(items, on="text_hash", how="inner",
                                                                   suffixes=("", "_item"))
        else:
            gold = items.iloc[0:0].assign(label=[], severity=[])
            log.warning("no gold set found (eval/gold/gold.parquet); skipping classifier evaluation")

        # ---- teacher labels for training (never the gold paragraphs)
        pool = items[~items["text_hash"].isin(gold["text_hash"])]
        train_items = pool.sample(min(self.cfg.teacher_sample, len(pool)), random_state=self.cfg.seed)
        t_labels = label_with_cache(teacher, train_items, cache)
        train = train_items.merge(t_labels, on="text_hash")
        assert_no_leakage(train["text_hash"], gold["text_hash"])
        train[["text_hash", "change_type", "section", "text", "label", "severity"]].pipe(
            lambda d: self.lake.write("labels_teacher", d))

        # ---- distill the student
        student = Student(seed=self.cfg.seed).fit(train["input"].tolist(), train["label"].tolist(),
                                                  train["severity"].astype(int).tolist())
        out["student"] = {"version": student.version, **student.metrics}

        # ---- the model ladder on gold
        if len(gold):
            y = gold["label"].to_numpy()
            ladder = []
            kw = KeywordClassifier().predict(gold.change_type, gold.section, gold.text)
            ladder.append(ladder_row("1_keyword_rules", y, kw))
            emb = EmbeddingLogReg(seed=self.cfg.seed).fit(train["input"].tolist(), train["label"].tolist())
            ladder.append(ladder_row("2_embeddings_logreg", y, emb.predict(gold["input"].tolist())))
            s_lab, s_sev, s_conf = student.predict(gold["input"].tolist())
            ladder.append(ladder_row("3_student_distilled", y, s_lab,
                                     {"severity_mae": float(np.mean(np.abs(s_sev - gold["severity"].to_numpy())))}))
            g_teacher = label_with_cache(teacher, gold, cache).set_index("text_hash")
            t_lab = g_teacher.reindex(gold["text_hash"])["label"].fillna("new_risk").to_numpy()
            t_sev = g_teacher.reindex(gold["text_hash"])["severity"].fillna(2).to_numpy()
            ladder.append(ladder_row("4_teacher_llm", y, t_lab,
                                     {"severity_mae": float(np.mean(np.abs(t_sev - gold["severity"].to_numpy())))}))
            routed = np.where(route(s_conf, self.cfg.route_threshold), t_lab, s_lab)
            ladder.append(ladder_row(f"5_routed@{self.cfg.route_threshold}", y, routed,
                                     {"share_to_teacher": float(route(s_conf, self.cfg.route_threshold).mean())}))
            ladder_df = pd.DataFrame(ladder)
            self.lake.write("eval_ladder", ladder_df)
            self.lake.write("eval_per_class_student", per_class(y, s_lab))
            self.lake.write("eval_per_class_teacher", per_class(y, t_lab))
            self.lake.write("eval_confusion_student", confusion(y, s_lab).reset_index())
            yi = np.array([CHANGE_CLASSES.index(v) for v in y])
            logits = student.logits(gold["input"].tolist())
            out["calibration"] = {"gold_ece_before_T": expected_calibration_error(apply_temperature(logits, 1.0), yi),
                                  "gold_ece_after_T": expected_calibration_error(apply_temperature(logits, student.temperature), yi),
                                  "temperature": student.temperature}
            out["ladder"] = ladder_df.to_dict(orient="records")
            out["gold"] = {"size": int(len(gold)),
                           "class_counts": gold["label"].value_counts().to_dict()}
            if gold_b is not None and len(gold_b):
                both = gold.merge(gold_b, on="text_hash")
                out["gold"]["second_pass_n"] = int(len(both))
                out["gold"]["cohens_kappa"] = kappa(both["label"], both["label_b"])
            n_filings_with_changes = max(ch["accession"].nunique(), 1)
            curve = routing_curve(s_lab, s_conf, t_lab, y, teacher_cost_per_paragraph(self.settings.teacher_model),
                                  len(items) / n_filings_with_changes)
            self.lake.write("eval_routing_curve", curve)

        # ---- inference on every changed paragraph: student first, escalate low confidence
        t0 = time.time()
        lab, sev, conf = student.predict(items["input"].tolist())
        secs = time.time() - t0
        labels = pd.DataFrame({"text_hash": items["text_hash"], "label": lab, "severity": sev,
                               "confidence": conf, "source": "student"})
        esc = route(conf, self.cfg.route_threshold)
        if esc.any():
            t_out = label_with_cache(teacher, items[esc], cache).set_index("text_hash")
            hit = labels["text_hash"].isin(t_out.index) & esc
            labels.loc[hit, "label"] = t_out.loc[labels.loc[hit, "text_hash"], "label"].to_numpy()
            labels.loc[hit, "severity"] = t_out.loc[labels.loc[hit, "text_hash"], "severity"].astype(int).to_numpy()
            labels.loc[hit, "source"] = "teacher"
        bp = ch[ch["is_boilerplate"]].drop_duplicates("text_hash")
        labels = pd.concat([labels, pd.DataFrame({"text_hash": bp["text_hash"], "label": "boilerplate_update",
                                                  "severity": 1, "confidence": 1.0, "source": "rule"})],
                           ignore_index=True).drop_duplicates("text_hash")
        labels["severity"] = labels["severity"].astype(int)
        LabelSchema.validate(labels[labels["source"] != "rule"])
        self.lake.write("labels", labels)
        n_filings = max(ch["accession"].nunique(), 1)
        per = teacher_cost_per_paragraph(self.settings.teacher_model)
        out["inference"] = {
            "paragraphs": int(len(items)), "student_paragraphs_per_second": round(len(items) / max(secs, 1e-6), 1),
            "share_routed_to_teacher": float(esc.mean()),
            "est_cost_per_filing_usd_routed": float(esc.sum() * per / n_filings),
            "est_cost_per_filing_usd_teacher_only": float(len(items) * per / n_filings),
            "teacher_cost_basis": f"{self.settings.teacher_model} list price, ~{per * 1000:.2f} USD per 1k paragraphs",
            "label_sources": labels["source"].value_counts().to_dict(),
            "class_mix": labels["label"].value_counts(normalize=True).round(4).to_dict(),
            "train_mean_confidence": float(student.predict(train["input"].tolist())[2].mean()),
        }
        path = student.save(self.settings.models_dir / f"{student.version.replace(':', '_')}.pkl")
        f1 = next((r["macro_f1"] for r in out.get("ladder", []) if r["model"].startswith("3_")), 0.0)
        self.registry.register("student", student.version, str(path), {"gold_macro_f1": f1})
        out["registry"] = {"promoted_to_production": self.registry.promote_if_better("student", "gold_macro_f1")}
        self._save_metrics("classifier", out)

    def step_features(self) -> None:
        filings = self.lake.read("filings")
        para = self.lake.read_partitioned("paragraphs")
        feats = filing_features(filings, para, self.lake.read("changes"), self.lake.read("labels"),
                                self.lake.read("section_similarity"))
        FeatureSchema.validate(feats)
        self._dq("features", feats[["accession", "llm_score", "sim_cosine", "effective_date"]], key="accession")
        self.lake.write("features", feats)
        tp = self.settings.truth_dir / "filings.parquet"
        out: dict[str, float] = {"filings_with_features": int(len(feats))}
        if tp.exists():  # sanity: does the measured score track the planted bad news?
            t = feats.merge(pd.read_parquet(tp), on="accession", how="inner")
            out["synthetic_check_corr_llm_score_vs_planted"] = float(t["llm_score"].corr(t["planted_signed_news"], method="spearman"))
            out["synthetic_check_corr_sim_vs_planted"] = float(t["sim_cosine"].corr(t["planted_signed_news"], method="spearman"))
        self._save_metrics("features", out)

    def _panel(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        daily = self.lake.read("daily_returns")
        monthly = monthly_returns(daily)
        fm = monthly_factors(self.lake.read("factors_daily"))
        panel = monthly_panel(self.lake.read("features"), monthly, self.lake.read("firms"))
        return panel, fm, monthly

    def step_research(self) -> None:
        panel, fm, _ = self._panel()
        res = run_research(panel, fm, WalkForwardConfig(first_test_year=self.cfg.first_test_year, seed=self.cfg.seed))
        for name, df in res.tables.items():
            self.lake.write(f"research_{name}", df)
        series = pd.DataFrame(res.series)
        series.index = series.index.astype(str)
        self.lake.write("research_series", series.reset_index().rename(columns={"index": "month"}))
        # event study by dominant change type and by score quintile
        feats = self.lake.read("features")
        ev = cars(event_study_groups(feats), self.lake.read("daily_returns"), self.lake.read("factors_daily"))
        if len(ev):
            by_type = summarize_cars(ev, "dominant_change")
            self.lake.write("research_event_study_type", by_type)
            self.lake.write("research_event_study_quintile", summarize_cars(ev, "llm_score_quintile"))
            self._save_metrics("event_study", by_type.set_index("dominant_change").to_dict(orient="index"))
        # out-of-sample scores of the headline model, for the API and the dashboard
        oos = res.preds["similarity_plus_llm"].copy()
        oos["month"] = oos["month"].astype(str)
        self.lake.write("scores_oos", oos)
        self._save_metrics("research", {**res.metrics, "ablation": res.tables["ablation"].to_dict(orient="records"),
                                        "panel_rows": int(len(panel)),
                                        "months": int(panel["month"].nunique())})

    def step_score(self) -> None:
        """Fit on all labeled history, score the latest cross-section, record a paper rebalance."""
        panel, _, _ = self._panel()
        feats = SIM_FEATURES + LLM_FEATURES
        pn = rank_normalize(panel, feats)
        latest = pn["month"].max()
        train = pn[(pn["month"] < latest - 1) & pn["ret_fwd1"].notna()]
        cross = pn[pn["month"] == latest].copy()
        if train.empty or cross.empty:
            log.warning("score: nothing to score")
            return
        _, cross["score"] = _fit_predict(train, cross, feats, self.cfg.seed, "ridge")
        w = neutral_weights(cross)
        cross["weight"] = cross["permno"].map(w).fillna(0.0)
        firms = self.lake.read("firms")[["permno", "ticker", "name"]]
        live = cross[["month", "permno", "cik", "accession", "effective_date", "score", "weight"]].merge(firms, on="permno", how="left")
        live["month"] = live["month"].astype(str)
        live["cik"] = live["cik"].astype("Int64")
        self.lake.write("scores", live)
        asof = pd.Period(latest, "M").to_timestamp(how="end").normalize()
        ledger = PaperLedger(self.settings.ledger_path)
        model = self.registry.production("student") or {"version": "unregistered"}
        try:
            entry = ledger.rebalance(asof, w, live, f"ridge+{model['version']}")
            info = {"asof": entry["asof"], "n_long": entry["n_long"], "n_short": entry["n_short"], "written": True}
        except BackfillError as exc:
            info = {"asof": str(asof.date()), "written": False, "reason": str(exc)}
        info["ledger_entries"] = len(ledger.entries())
        self._save_metrics("live", info)

    def step_monitor(self) -> None:
        labels = self.lake.read("labels")
        ch = self.lake.read("changes")
        filings = self.lake.read("filings")
        teacher = self.lake.read("labels_teacher")
        recent_cut = filings["accepted_at"].max() - pd.Timedelta(days=365)
        recent_acc = set(filings.loc[filings["accepted_at"] >= recent_cut, "accession"])
        recent = labels[labels["text_hash"].isin(ch.loc[ch["accession"].isin(recent_acc), "text_hash"])]
        older = labels[labels["text_hash"].isin(ch.loc[~ch["accession"].isin(recent_acc), "text_hash"])]
        reference = older[older["source"] != "rule"]["label"] if len(older) else teacher["label"]
        drift = monitoring.class_mix_drift(reference, recent[recent["source"] != "rule"]["label"])
        ref_conf = self._metrics().get("classifier", {}).get("inference", {}).get("train_mean_confidence", 1.0)
        rec_conf = float(recent.loc[recent["source"] == "student", "confidence"].mean()) if len(recent) else ref_conf
        firms = self.lake.read("firms")
        delisted = firms.set_index("cik")["delisted_on"]
        missing = monitoring.missing_filings(filings, filings["accepted_at"].max(), delisted=delisted[delisted.notna()])
        alerts = monitoring.evaluate(drift, ref_conf, rec_conf, missing, self.dq_issues)
        monitoring.dispatch(alerts)
        (self.settings.reports_dir / "monitoring.json").write_text(monitoring.to_json(alerts))
        self._save_metrics("monitoring", {"class_mix_psi": drift["psi"], "recent_mean_confidence": rec_conf,
                                          "train_mean_confidence": ref_conf, "missing_filings": int(len(missing)),
                                          "alerts": [a.__dict__ for a in alerts]})

    def step_report(self) -> None:
        from redline.pipeline.report import write_report

        metrics = self._metrics()
        metrics["pipeline"] = self._pipeline_metrics()  # this run so far, not the previous run's
        write_report(self.lake, metrics, self.settings.reports_dir)


def _jsonable(o):
    if isinstance(o, np.integer | np.floating):
        return o.item()
    if isinstance(o, pd.Timestamp | pd.Period):
        return str(o)
    return str(o)
