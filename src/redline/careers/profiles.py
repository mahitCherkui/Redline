"""Role and seniority profiles: what to lead with, what to cut, how to say it.

Bullet templates use {placeholders} filled from reports/metrics.json by `redline tailor`.
Each bullet names the evidence (a file or command) a reviewer can check.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Bullet:
    text: str
    min_level: str = "junior"      # junior < mid < senior < staff
    evidence: str = ""


@dataclass(frozen=True)
class InterviewQ:
    question: str
    where: str
    points: str


@dataclass(frozen=True)
class RoleProfile:
    id: str
    title: str
    family: str                    # "data" | "ai_ml" | "swe"
    pitch: str
    lead_with: list[str]
    mention_briefly: list[str]
    leave_out: list[str]
    keywords: list[str]
    bullets: list[Bullet]
    demo: list[str]
    interview: list[InterviewQ]
    next_extras: list[str] = field(default_factory=list)


LEVELS: dict[str, dict] = {
    "junior": {
        "label": "Junior / new grad",
        "framing": "Show you can build a correct, tested piece and explain every line. Depth on one "
                   "component beats breadth across ten.",
        "verbs": ["Built", "Implemented", "Wrote", "Tested"],
        "emphasize": ["correctness and tests", "clear explanation of one component end to end",
                      "what you learned and what surprised you"],
        "extra_section": "What I learned",
    },
    "mid": {
        "label": "Mid-level",
        "framing": "Show ownership of a component from design to monitoring, with numbers that "
                   "prove it works and a trade-off you made on purpose.",
        "verbs": ["Owned", "Designed and built", "Shipped", "Reduced"],
        "emphasize": ["end-to-end ownership", "measured results", "one deliberate trade-off"],
        "extra_section": "Trade-offs I made",
    },
    "senior": {
        "label": "Senior",
        "framing": "Lead with decisions, not tasks: which alternatives you rejected and why, how you "
                   "made the result trustworthy, what you would change. Numbers are table stakes.",
        "verbs": ["Led", "Designed", "Established", "Drove"],
        "emphasize": ["design decisions and rejected alternatives", "rigor and failure modes",
                      "standards others can reuse (schemas, eval harness, runbooks)"],
        "extra_section": "Decisions and what I rejected",
    },
    "staff": {
        "label": "Staff / principal",
        "framing": "Frame the project as a platform and a bet: the problem it solves for a team, the "
                   "architecture that lets others extend it, the risks you retired, and the roadmap.",
        "verbs": ["Architected", "Set direction for", "De-risked", "Defined"],
        "emphasize": ["system boundaries and extension points", "risk, governance and cost",
                      "what you chose not to build and why", "roadmap"],
        "extra_section": "Architecture bets and roadmap",
    },
}
LEVEL_ORDER = ["junior", "mid", "senior", "staff"]


def _q(question: str, where: str, points: str) -> InterviewQ:
    return InterviewQ(question, where, points)


PROFILES: list[RoleProfile] = [
    # ------------------------------------------------------------------ DATA
    RoleProfile(
        id="data-analyst", title="Data Analyst", family="data",
        pitch="A SQL-first analysis of how company risk disclosures change year over year, and whether those changes matter for stock returns.",
        lead_with=["SQL over the DuckDB/Parquet lake (examples/data/queries.sql)",
                   "Data model: filings, changes, labels, features (examples/data/data_model.md)",
                   "Event study readout: returns after each change type",
                   "Decision memo that turns results into a recommendation (examples/data/decision_memo.md)"],
        mention_briefly=["The classifier, as the source of the labels you analyze",
                         "Dashboard (dashboard/app.py) as the delivery surface"],
        leave_out=["LoRA / distillation internals", "Kubernetes, Terraform", "cvxpy optimizer details"],
        keywords=["SQL", "DuckDB", "Parquet", "data modeling", "event study", "data validation",
                  "dashboards", "A/B-style comparison", "Python", "pandas"],
        bullets=[
            Bullet("Wrote SQL analyses over a {n_filings}-filing Parquet/DuckDB lake ({n_firms} firms, {years}) to measure how {n_changed} year-over-year disclosure changes split across 8 risk categories",
                   evidence="examples/data/queries.sql; `redline sql`"),
            Bullet("Ran an event study of returns after each change type; filings dominated by outlook softening showed a {car_outlook_60} 60-day abnormal return (t = {car_outlook_60_t})",
                   evidence="reports/report.md#event-study"),
            Bullet("Built pandera data-quality checks (row counts, null rates, duplicates, outliers) on every pipeline stage; {dq_issues} open issues on the latest run",
                   min_level="mid", evidence="src/redline/validation/schemas.py"),
            Bullet("Turned a 4-variant model comparison into a written recommendation, including where the extra features did not pay for themselves after costs",
                   min_level="senior", evidence="examples/data/decision_memo.md"),
        ],
        demo=["`redline sql \"SELECT label, COUNT(*) FROM changes JOIN labels USING (text_hash) GROUP BY 1 ORDER BY 2 DESC\"`",
              "Open examples/data/queries.sql and run the point-in-time join query; explain why acceptance time, not period end, is the key",
              "Show the event-study table in reports/report.md and say what you would and would not conclude from it",
              "`streamlit run dashboard/app.py`: pick a ticker, show the redline and score history"],
        interview=[
            _q("How do you make sure a feature only uses information available at the time?", "src/redline/reference/entity.py (effective_trading_date)",
               "Key every filing on EDGAR acceptance timestamp; after-16:00 filings count from the next trading day; joins use merge_asof backward."),
            _q("How would you check this data is right before anyone uses it?", "src/redline/validation/schemas.py",
               "Schemas per table, row-count and null-rate thresholds, duplicate accessions, length outliers; failures page instead of silently writing."),
            _q("Walk me through one query you're proud of.", "examples/data/queries.sql",
               "Pick the change-mix-by-year or point-in-time join; explain grain, join keys and the trap it avoids."),
        ],
        next_extras=["dbt models on the warehouse tables, with tests and docs", "Public read-only API with usage analytics"],
    ),
    RoleProfile(
        id="data-scientist", title="Data Scientist (product / experimentation)", family="data",
        pitch="An experiment-style test of whether LLM-labeled disclosure changes add predictive value over a published text-similarity baseline, with the controls that make the answer believable.",
        lead_with=["The ablation as a controlled experiment: similarity-only vs + LLM vs LLM-only",
                   "Statistical rigor: Newey-West t-stats, Fama-MacBeth, Deflated Sharpe Ratio for multiple testing",
                   "Purged walk-forward validation (leakage control)",
                   "Decision memo: what the result means and what to do next"],
        mention_briefly=["The classifier's gold-set evaluation, as measurement validity", "The live paper portfolio as the out-of-sample check"],
        leave_out=["Docker/ECS details", "Rate limiting, Redis"],
        keywords=["experimentation", "causal inference", "statistical testing", "multiple testing", "regression",
                  "time series", "feature engineering", "Python", "SQL", "pandas", "statsmodels", "scikit-learn"],
        bullets=[
            Bullet("Designed a 3-arm ablation (similarity-only vs +LLM vs LLM-only) over {months_oos} out-of-sample months; LLM-only features earned {alpha_llm_only} bps/month of FF5+momentum alpha (t = {alpha_llm_only_t}) vs {alpha_sim} bps for the similarity baseline",
                   evidence="reports/report.md#ablation"),
            Bullet("Controlled for leakage and data snooping with purged, embargoed walk-forward CV, nested hyperparameter selection and a Deflated Sharpe Ratio across {n_trials} variants (DSR = {dsr})",
                   evidence="src/redline/research/walkforward.py; src/redline/research/stats.py"),
            Bullet("Validated the measurement itself: a {gold_n}-paragraph hand-labeled gold set with inter-annotator kappa {kappa}, so the downstream effect is not an artifact of noisy labels",
                   min_level="mid", evidence="eval/labeling_guidelines.md"),
            Bullet("Reported every arm as measured (combined model {alpha_combo} vs baseline {alpha_sim} bps/month) and based the ship decision on net-of-cost results, not the best gross number",
                   min_level="senior", evidence="examples/data/decision_memo.md"),
        ],
        demo=["Open reports/report.md at the ablation table; state the hypothesis before showing the numbers",
              "Explain purging and embargo with src/redline/research/walkforward.py:purged_splits",
              "Show the Deflated Sharpe line and why 9 variants changes how impressive a Sharpe is",
              "Read the decision memo's recommendation and its stated risks"],
        interview=[
            _q("How do you know the result isn't from trying many things?", "src/redline/research/stats.py (deflated_sharpe)",
               "Every variant is logged as a trial; DSR deflates the best Sharpe by the expected max of N lucky trials; taxonomy and prompts frozen before the final test."),
            _q("Why walk-forward and not k-fold?", "src/redline/research/walkforward.py",
               "Returns are time-ordered and labels overlap; random folds leak the future. Purge removes rows whose label window crosses the test start; embargo adds a gap."),
            _q("What would make you distrust this finding?", "examples/data/decision_memo.md",
               "Second-half-only concentration, small-cap-only alpha, costs eating it, label drift; each has a robustness row."),
        ],
        next_extras=["Bayesian hierarchical model of change-type effects by sector (PyMC)", "dbt models with tests and docs"],
    ),
    RoleProfile(
        id="analytics-engineer", title="Analytics Engineer", family="data",
        pitch="A modeled, tested warehouse of SEC filing changes that analysts can query with confidence.",
        lead_with=["Dimensional model and DDL (infra/sql/schema.sql, examples/data/data_model.md)",
                   "Data contracts: pandera schemas, uniqueness and point-in-time checks",
                   "Partitioned Parquet + DuckDB, idempotent incremental loads"],
        mention_briefly=["The research results as the consumer of the models"],
        leave_out=["Model training internals", "Portfolio optimization"],
        keywords=["SQL", "data modeling", "dimensional modeling", "data contracts", "DuckDB", "PostgreSQL",
                  "dbt", "data quality", "ELT", "Parquet"],
        bullets=[
            Bullet("Modeled filings, paragraph changes, labels and monthly features as a star schema over {n_filings} filings, with uniqueness, accepted-value and point-in-time tests on every table",
                   evidence="infra/sql/schema.sql; src/redline/validation/schemas.py"),
            Bullet("Made loads idempotent and incremental with content hashes and step fingerprints; a no-change rerun skips all heavy steps",
                   evidence="src/redline/pipeline/flows.py (_fingerprint)"),
            Bullet("Defined the data contracts other teams build on (schemas, grain, keys), documented in a single data model reference",
                   min_level="senior", evidence="examples/data/data_model.md"),
        ],
        demo=["Walk the grain of each table in examples/data/data_model.md", "Run a test-breaking change (duplicate accession) and show validation stopping the write",
              "`redline sql` against the views DuckDB builds over the lake"],
        interview=[
            _q("What is the grain of your changes table and why?", "examples/data/data_model.md",
               "One row per (filing, changed paragraph); deletions keep the prior paragraph's text so the row is self-describing."),
            _q("How do you handle a company that changes ticker?", "src/redline/reference/entity.py",
               "CIK→PERMNO map with validity ranges; resolve at acceptance time; never map to a later identity."),
        ],
        next_extras=["dbt models on the warehouse tables, with tests and docs"],
    ),
    RoleProfile(
        id="data-engineer", title="Data Engineer", family="data",
        pitch="A point-in-time ETL pipeline that turns raw SEC filings and market data into validated, queryable tables and runs daily without a person.",
        lead_with=["Async EDGAR ingestion with rate limiting, retries and a declared User-Agent",
                   "HTML/iXBRL parsing and section extraction", "Partitioned Parquet lake + DuckDB; Postgres/pgvector warehouse DDL",
                   "Idempotent, incremental, fingerprinted DAG steps; Prefect flow; validation gates"],
        mention_briefly=["The classifier and research as downstream consumers"],
        leave_out=["Factor regression math", "Prompt wording"],
        keywords=["ETL", "data pipelines", "Python", "SQL", "asyncio", "Parquet", "DuckDB", "PostgreSQL",
                  "Prefect", "data validation", "Docker", "AWS S3", "idempotency"],
        bullets=[
            Bullet("Built an async EDGAR ingestion client (httpx/asyncio) capped at the SEC's 10 requests/s with exponential-backoff retries, feeding a Parquet lake partitioned by fiscal year and form",
                   evidence="src/redline/ingest/edgar.py; src/redline/storage.py"),
            Bullet("Parsed {n_filings} filings into {n_paragraphs} section-level paragraphs at {parse_fps} filings/s, keyed on EDGAR acceptance time for point-in-time correctness",
                   evidence="src/redline/ingest/parse.py; reports/metrics.json"),
            Bullet("Made every DAG step idempotent and incremental (content hashes + input/code fingerprints) with pandera validation gates; end-to-end runtime {pipeline_seconds}s on a laptop",
                   min_level="mid", evidence="src/redline/pipeline/flows.py"),
            Bullet("Designed survivorship-safe entity resolution (CIK→PERMNO with validity ranges, delisting returns kept) so renamed, merged and failed firms stay in the sample",
                   min_level="senior", evidence="src/redline/reference/"),
        ],
        demo=["`redline run --steps ingest parse` and show the partitioned lake", "Rerun and show every step skipping (fingerprints)",
              "Corrupt one file and show validation stop the write", "Show the Prefect flow in src/redline/pipeline/prefect_flow.py"],
        interview=[
            _q("What happens if the pipeline dies halfway?", "src/redline/pipeline/flows.py",
               "Steps write whole tables atomically per run; fingerprints mean a rerun resumes at the first changed step; parse is incremental by accession."),
            _q("How do you respect SEC rate limits under concurrency?", "src/redline/ingest/edgar.py (RateLimiter)",
               "One shared token bucket for all coroutines plus a semaphore; 429/5xx retried with capped exponential backoff and jitter."),
            _q("How would you backfill 15 years?", "README backfill section",
               "Full-index by quarter, download in parallel within the limit, parse with a process pool; Spark job as the scale-out option."),
        ],
        next_extras=["Spark (PySpark) batch job for the full-history backfill", "Real-time ingestion via Kafka or Redis Streams"],
    ),
    RoleProfile(
        id="quant-researcher", title="Quant Researcher", family="data",
        pitch="A replication and extension of Lazy Prices: do LLM-classified disclosure changes predict factor-adjusted returns beyond text similarity?",
        lead_with=["Factor attribution (FF5 + momentum, Newey-West), Fama-MacBeth", "Purged walk-forward, Deflated Sharpe, transaction costs",
                   "Factor- and sector-neutral optimizer (cvxpy)", "Robustness grid and ablation"],
        mention_briefly=["Distilled classifier as the feature source", "Live paper ledger"],
        leave_out=["API rate limiting", "Docker details"],
        keywords=["alpha research", "factor models", "backtesting", "Fama-MacBeth", "statistical arbitrage",
                  "portfolio construction", "cvxpy", "NLP signals", "Python"],
        bullets=[
            Bullet("Replicated the Lazy Prices similarity signal ({alpha_sim} bps/month FF6 alpha) and tested LLM-classified change types against it in purged walk-forward backtests net of size-dependent costs",
                   evidence="reports/report.md"),
            Bullet("Built a cvxpy long-short optimizer neutral to sector and size; net Sharpe {opt_sharpe}, turnover {opt_turnover}/month",
                   evidence="src/redline/portfolio/optimizer.py"),
            Bullet("Deflated the headline Sharpe for {n_trials} tested variants (DSR = {dsr}) and logged every variant before the final test",
                   min_level="mid", evidence="src/redline/research/stats.py"),
        ],
        demo=["Show ablation + spanning test", "Show the robustness grid", "Explain the cost model and turnover"],
        interview=[
            _q("Why might the alpha be fake?", "src/redline/research/backtest.py",
               "Lookahead (acceptance time), survivorship (delisting returns kept), overlapping labels (purge), snooping (DSR), costs (net numbers)."),
        ],
        next_extras=["Mean-variance and risk-parity with Ledoit-Wolf shrinkage", "Earnings-call transcript module"],
    ),
    # ------------------------------------------------------------------ AI / ML
    RoleProfile(
        id="ml-engineer", title="Machine Learning Engineer", family="ai_ml",
        pitch="A production ML system that distills an expensive LLM labeler into a fast student, routes by calibrated confidence, and is versioned, monitored and served.",
        lead_with=["Distillation: teacher LLM labels → student classifier; the model ladder on a held-out gold set",
                   "Confidence routing and calibration (temperature scaling, ECE): accuracy vs cost curve",
                   "Model registry (staging → production), drift monitoring (PSI on class mix, confidence)",
                   "Serving: FastAPI, caching, latency"],
        mention_briefly=["The research results as the business metric"], leave_out=["Fama-MacBeth details"],
        keywords=["machine learning", "MLOps", "knowledge distillation", "model evaluation", "calibration",
                  "model monitoring", "drift detection", "MLflow", "FastAPI", "Docker", "PyTorch", "Hugging Face", "scikit-learn"],
        bullets=[
            Bullet("Distilled an LLM teacher into a CPU student classifier for 8 disclosure-change types: {student_f1} macro-F1 on a {gold_n}-paragraph gold set (teacher {teacher_f1}, keyword baseline {keyword_f1}) at {student_pps} paragraphs/s",
                   evidence="reports/report.md#classifier"),
            Bullet("Added calibrated confidence routing: {share_routed} of paragraphs escalate to the teacher, cutting estimated labeling cost per filing by {cost_cut} vs teacher-only while raising macro-F1 to {routed_f1}",
                   evidence="src/redline/classify/routing.py; eval_routing_curve"),
            Bullet("Put the model behind a registry with automatic staging→production promotion on gold-set F1 and drift monitoring (class-mix PSI {psi})",
                   min_level="mid", evidence="src/redline/pipeline/tracking.py; src/redline/pipeline/monitoring.py"),
            Bullet("Compared a regularized linear ranker with a gradient-boosted challenger out of sample ({alpha_combo} vs {alpha_gbm} bps/month alpha) and promoted the one that held up, keeping the other logged as a trial",
                   min_level="senior", evidence="reports/report.md#ablation"),
        ],
        demo=["Show the model ladder table, then the routing curve; pick a threshold out loud",
              "`redline promote` and show the registry JSON", "Trigger the drift monitor with a shifted class mix",
              "`uvicorn redline.api.app:app` and hit /changes/{accession}"],
        interview=[
            _q("Why distill instead of calling the LLM for everything?", "src/redline/classify/routing.py",
               "Cost and latency at hundreds of thousands of paragraphs; route only the uncertain tail; the curve shows where accuracy saturates."),
            _q("How do you know the confidence numbers mean anything?", "src/redline/classify/calibration.py",
               "Temperature scaling fit on a held-out split; ECE before/after; routing uses calibrated probabilities."),
            _q("How would you catch the model degrading in production?", "src/redline/pipeline/monitoring.py",
               "PSI on predicted class mix vs reference, mean-confidence drop, data-validation failures; alerts page via webhook."),
        ],
        next_extras=["Self-hosted student with vLLM or ONNX Runtime + quantization", "Feature store (Feast)", "Prometheus + Grafana"],
    ),
    RoleProfile(
        id="applied-scientist", title="Applied Scientist / ML Scientist", family="ai_ml",
        pitch="A rigorous evaluation of LLM labeling and distillation on a hand-labeled gold set, connected to a measurable downstream effect.",
        lead_with=["Gold set design, labeling guidelines, inter-annotator agreement", "Model ladder and per-class error analysis, confusion matrix",
                   "Calibration and routing trade-offs", "Downstream validity: does better labeling change the economic result?"],
        mention_briefly=["Serving and infra"], leave_out=["Terraform", "rate limiting"],
        keywords=["NLP", "LLM", "evaluation", "fine-tuning", "LoRA", "transformers", "knowledge distillation",
                  "calibration", "error analysis", "PyTorch", "Hugging Face"],
        bullets=[
            Bullet("Built a {gold_n}-paragraph gold set with written guidelines and a second labeling pass (Cohen's kappa {kappa}); evaluated a 4-rung model ladder from keyword rules ({keyword_f1}) to the LLM teacher ({teacher_f1})",
                   evidence="eval/labeling_guidelines.md; reports/report.md"),
            Bullet("Distilled the teacher into a student ({student_f1} macro-F1) and provided a DeBERTa-v3 / LoRA-QLoRA fine-tuning path with the same interface",
                   evidence="src/redline/classify/student.py; src/redline/classify/hf_student.py"),
            Bullet("Measured calibration (ECE {ece_before} → {ece_after} with temperature scaling) and the accuracy/cost frontier of confidence routing",
                   min_level="mid", evidence="src/redline/classify/calibration.py"),
            Bullet("Showed the labels matter downstream: type-aware features earned {alpha_llm_only} bps/month alpha vs {alpha_sim} for type-blind similarity in the same backtest",
                   min_level="senior", evidence="reports/report.md#ablation"),
        ],
        demo=["Walk the labeling guidelines and one hard example", "Show per-class F1 and the confusion matrix; name the dominant confusion",
              "Explain why the student can beat its teacher on gold (label-noise averaging)"],
        interview=[
            _q("How did you prevent the gold set leaking into training?", "src/redline/classify/gold.py (assert_no_leakage)",
               "Gold sampled first, excluded by paragraph hash from the teacher pool; an assertion fails the run if any overlap."),
            _q("Your student beats the teacher on gold. Bug?", "reports/report.md",
               "Not necessarily: the student averages over independent teacher errors; verify with per-class tables and by injecting known noise."),
        ],
        next_extras=["Self-hosted student with vLLM/ONNX + quantization", "Earnings-call transcript module"],
    ),
    RoleProfile(
        id="llm-engineer", title="AI / LLM Engineer", family="ai_ml",
        pitch="An LLM application that labels SEC filing changes with schema-validated structured output, caches every call, routes cheap vs expensive models, and answers questions with citations.",
        lead_with=["Structured outputs (Pydantic schema), few-shot prompt, prompt versioning", "Cost control: caching by paragraph hash + model version, confidence routing to a cheap student",
                   "RAG: hybrid BM25 + vector retrieval, reranking, answers citing exact paragraphs", "Evaluation on a gold set before any prompt change"],
        mention_briefly=["Backtest results as the downstream metric"], leave_out=["Fama-MacBeth"],
        keywords=["LLM", "RAG", "prompt engineering", "structured outputs", "embeddings", "vector database",
                  "pgvector", "evaluation", "Claude API", "FastAPI", "Python"],
        bullets=[
            Bullet("Built an LLM labeling service with schema-validated structured output and a versioned few-shot prompt; every result cached by paragraph hash + model version so nothing is paid for twice",
                   evidence="src/redline/classify/teacher.py; src/redline/classify/cache.py"),
            Bullet("Cut estimated LLM cost per filing by {cost_cut} by routing only low-confidence paragraphs ({share_routed}) to the LLM, while macro-F1 rose to {routed_f1}",
                   evidence="reports/report.md#routing-curve"),
            Bullet("Shipped a RAG endpoint (BM25 + dense retrieval with reciprocal-rank fusion and reranking) that answers questions like 'which companies added AI risk factors' with citations to the exact filing paragraphs",
                   min_level="mid", evidence="src/redline/search/; GET /ask"),
            Bullet("Gated prompt and model changes on a frozen gold set and logged every variant, so prompt tuning could not overfit the test set",
                   min_level="senior", evidence="src/redline/classify/prompts.py; eval/"),
        ],
        demo=["Show the prompt + schema, then one cached and one fresh call", "Hit /ask with and without llm=true",
              "Show the routing curve and pick the threshold"],
        interview=[
            _q("How do you stop the LLM from returning junk?", "src/redline/classify/teacher.py",
               "Structured output against a Pydantic schema; stop_reason checked; failures logged and excluded, never coerced."),
            _q("How do you evaluate a RAG system?", "src/redline/search/index.py",
               "Retrieval recall on labeled queries, citation precision, answer faithfulness; start with the extractive mode as a baseline."),
        ],
        next_extras=["Self-hosted inference with vLLM", "Real-time ingestion and alerts within 60 seconds"],
    ),
    RoleProfile(
        id="mlops-engineer", title="MLOps / ML Platform Engineer", family="ai_ml",
        pitch="The platform around an ML signal: orchestration, experiment tracking, model registry, CI/CD, containers and monitoring.",
        lead_with=["Prefect DAG with fingerprinted, idempotent steps", "MLflow tracking + registry; every run tied to git commit + data snapshot",
                   "Docker images, compose, GitHub Actions CI/CD, scheduled runs", "Monitoring and alerting"],
        mention_briefly=["Model internals"], leave_out=["Factor math"],
        keywords=["MLOps", "MLflow", "Prefect", "Docker", "CI/CD", "GitHub Actions", "AWS", "monitoring",
                  "model registry", "reproducibility", "Terraform"],
        bullets=[
            Bullet("Containerized the pipeline, API and dashboard and wired GitHub Actions (ruff, mypy, pytest on a fixture universe, image builds) with a scheduled daily run",
                   evidence=".github/workflows/; infra/"),
            Bullet("Tied every run to a git commit and data-snapshot hash with MLflow tracking and a staging→production model registry",
                   evidence="src/redline/pipeline/tracking.py"),
            Bullet("Added drift and data-quality monitoring with paging alerts (class-mix PSI, confidence drop, missing filings, validation failures)",
                   min_level="mid", evidence="src/redline/pipeline/monitoring.py"),
        ],
        demo=["`docker compose up`", "Show a run record in data/runs/", "Show the CI workflow"],
        interview=[_q("How do you reproduce last month's backtest exactly?", "src/redline/pipeline/tracking.py",
                      "Checkout the run's git commit, restore the data snapshot by hash, rerun with the logged params.")],
        next_extras=["Kubernetes + Helm", "Prometheus + Grafana", "Terraform for AWS"],
    ),
    # ------------------------------------------------------------------ SWE
    RoleProfile(
        id="backend-engineer", title="Backend Software Engineer", family="swe",
        pitch="A production backend: a typed REST API over a data pipeline, with auth, rate limiting, caching, pagination, tests and load-tested latency.",
        lead_with=["FastAPI service: /filings, /changes, /scores, /portfolio, /search, /ask", "Auth (API keys), token-bucket rate limiting, TTL/Redis cache, pagination, OpenAPI",
                   "Testing: unit + integration on a fixture universe; latency benchmark and a Locust scenario", "Reliability: idempotent pipeline, append-only ledger, health checks"],
        mention_briefly=["ML and research as what the API serves"], leave_out=["Fama-MacBeth", "LoRA"],
        keywords=["Python", "REST API", "FastAPI", "Pydantic", "PostgreSQL", "Redis", "Docker", "pytest",
                  "CI/CD", "system design", "load testing", "caching", "rate limiting"],
        bullets=[
            Bullet("Built a FastAPI service with typed Pydantic responses, API-key auth, per-key token-bucket rate limiting, Redis-backed caching and pagination over {n_filings} filings and {n_changed} changes",
                   evidence="src/redline/api/app.py"),
            Bullet("Benchmarked the API at p50 {p50_ms} ms / p95 {p95_ms} ms and {rps} req/s on one worker, after replacing a per-document BM25 loop with a sparse-matrix scorer",
                   evidence="`redline bench-api`; reports/loadtest.json; src/redline/search/index.py"),
            Bullet("Wrote {n_tests} unit and integration tests ({coverage} line coverage) covering the pipeline on a fixture universe, the API contract, rate limits and the no-backfill ledger, run in CI on every push",
                   min_level="mid", evidence="tests/; .github/workflows/ci.yml"),
            Bullet("Designed the append-only paper-trading ledger so a decision can never be rewritten or backfilled, and enforced it in code and tests",
                   min_level="senior", evidence="src/redline/portfolio/paper.py"),
        ],
        demo=["`uvicorn redline.api.app:app` and open /docs", "curl with and without X-API-Key; hammer until 429",
              "Run `pytest -q`, then `redline bench-api` against the running server", "Walk examples/swe/design_doc.md"],
        interview=[
            _q("How does your rate limiter behave under concurrency?", "src/redline/api/ratelimit.py",
               "Token bucket per key behind a lock; burst then steady rate; in multi-process deploys move state to Redis."),
            _q("Where would this break at 100x traffic?", "examples/swe/design_doc.md",
               "In-process index and lake loads; move search to pgvector, put Redis in front, scale API horizontally, precompute hot endpoints."),
            _q("How do you test a pipeline with external data?", "tests/test_pipeline_integration.py",
               "Generate a tiny deterministic synthetic universe; run the full DAG; assert contracts, not exact numbers."),
        ],
        next_extras=["Real-time ingestion with Kafka/Redis Streams", "Public read-only API with usage analytics", "Run the API as an ECS service in the existing Terraform, with Redis-backed rate limits"],
    ),
    RoleProfile(
        id="platform-engineer", title="Platform / Infrastructure / SRE", family="swe",
        pitch="The infrastructure that runs a data and ML system daily without a person: containers, IaC, CI/CD, observability and runbooks.",
        lead_with=["Docker images + compose; Terraform for S3, ECS Fargate, RDS Postgres", "CI/CD with scheduled runs and deploy on merge",
                   "Observability: structured logs, alerts, drift and freshness checks", "Runbooks and failure modes"],
        mention_briefly=["What the system computes"], leave_out=["Factor regressions"],
        keywords=["AWS", "Terraform", "Docker", "ECS", "CI/CD", "GitHub Actions", "observability", "SLOs",
                  "incident response", "PostgreSQL"],
        bullets=[
            Bullet("Defined the AWS stack (S3 lake, ECS Fargate scheduled tasks, RDS Postgres) in Terraform and containerized the pipeline, API and dashboard",
                   evidence="infra/terraform/; infra/docker/"),
            Bullet("Set freshness, drift and validation alerts with a runbook for each, so a missed EDGAR day or a schema break pages instead of silently skewing results",
                   evidence="src/redline/pipeline/monitoring.py; examples/swe/runbook.md"),
            Bullet("Defined SLOs (daily run by 07:00 ET, API p95 < 300 ms) and the error budget policy",
                   min_level="senior", evidence="examples/swe/design_doc.md"),
        ],
        demo=["`terraform plan` in infra/terraform", "Show alerts firing on an injected failure", "Walk the runbook"],
        interview=[_q("What happens when EDGAR is down?", "examples/swe/runbook.md",
                      "Retries with backoff, then the step fails loudly; next scheduled run resumes incrementally; missing-filings check catches gaps.")],
        next_extras=["Kubernetes + Helm", "Prometheus + Grafana"],
    ),
    RoleProfile(
        id="full-stack-engineer", title="Full-Stack Engineer", family="swe",
        pitch="A product people use: a dashboard that shows exactly what changed in a company's filings, backed by a typed API.",
        lead_with=["Dashboard: side-by-side redlines, labels, severity, score history", "API design for the UI's needs", "Testing and deploy"],
        mention_briefly=["The ML pipeline as a black box with a contract"], leave_out=["Factor models"],
        keywords=["React/Next.js or Streamlit", "TypeScript", "Python", "FastAPI", "REST", "UX", "Docker"],
        bullets=[
            Bullet("Built a dashboard that shows year-over-year redlines of a company's filings with each change labeled by type and severity, plus score history and portfolio exposures",
                   evidence="dashboard/app.py"),
            Bullet("Designed the REST endpoints around the UI's queries (paginated changes per filing, scores by month) with OpenAPI docs",
                   evidence="src/redline/api/app.py"),
        ],
        demo=["`streamlit run dashboard/app.py`", "Walk from a ticker to a single redline and its label"],
        interview=[_q("How would you port the dashboard to Next.js?", "dashboard/README.md",
                      "Generate a TypeScript client from the OpenAPI spec; server components for the scores table; client component for the redline diff view.")],
        next_extras=["Next.js dashboard", "Public read-only API with usage analytics"],
    ),
]

PROFILE_BY_ID = {p.id: p for p in PROFILES}
FAMILIES = {"data": "Data", "ai_ml": "AI / ML", "swe": "Software engineering"}
