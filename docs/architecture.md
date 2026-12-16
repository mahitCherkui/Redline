# Architecture

Redline is a daily batch DAG that writes a Parquet lake, plus a read-only API and dashboard on top of it. This page covers each component, the contracts between them, and the decisions made where the build plan left room for judgment, including the alternatives that were rejected.

## Data flow

```
ingest ─► parse ─► diff ─► classify ─► features ─► research ─► score ─► monitor ─► report
   │         │        │         │           │                     │
   ▼         ▼        ▼         ▼           ▼                     ▼
 filings_  paragraphs changes  labels    features            scores + paper ledger
 index     (by year)           (cached)  (point in time)     (append-only)
```

Every step is a method on `Pipeline` (`src/redline/pipeline/flows.py`). A step is skipped when its fingerprint, a hash of its config slice, the modification times of its inputs and `CODE_VERSION` (a hash of the package source), matches the last successful run. `--force` overrides this, and `--steps` runs a subset. `prefect_flow.py` wraps the same steps as Prefect tasks for scheduled deployment.

## Lake tables (the contracts)

| Table | Grain | Key | Written by | Validated by |
|---|---|---|---|---|
| `filings_index` | filing | `accession` | ingest | `FilingsIndexSchema` |
| `reference/entity_map` | (cik, permno, validity range) | `cik, valid_from` | ingest | range overlap check |
| `reference/firms` | firm | `cik` | ingest | |
| `market/daily_returns` | (permno, date) | both | ingest | |
| `market/factors_daily` | date | `date` | ingest | |
| `paragraphs/fiscal_year=YYYY` | (filing, section, position) | `accession, section, position` | parse | `ParagraphSchema` |
| `filings` | filing, enriched with permno and `effective_date` | `accession` | parse | |
| `changes` | (filing, changed paragraph) | `accession, section, position, change_type` | diff | `ChangeSchema` |
| `labels` | (paragraph hash) for the active model version | `text_hash` | classify | `LabelSchema` |
| `features` | filing | `accession` | features | `FeatureSchema` |
| `scores_oos` | (month, permno) | both | research | |
| `scores` | (month, permno) live | both | score | |
| `paper_ledger.jsonl` | (as-of date, position) | `asof` | score | `PaperLedger` refuses backfill |

The warehouse version of the same contracts, with primary keys and an append-only ledger role, is `infra/sql/schema.sql`.

## Components and decisions

### Ingest (`ingest/`)
- **EDGAR client.** Async `httpx`, token-bucket limited to 10 requests per second, `User-Agent` required (the client refuses to start without an email in it), retries with capped exponential backoff, idempotent downloads (skip files already on disk).
- **Synthetic universe.** The offline default. 300 firms over 2012–2023 with sectors, delistings, ticker changes (CIK→PERMNO ranges), daily returns with a factor structure, and a *planted* drift: each change type's severity moves returns over the following 60 trading days by a known amount. Ground truth is written next to the lake so the classifier and diff can be scored.
- *Rejected:* downloading a public sample of real filings as the default. It needs network access and a User-Agent, there are no free returns to pair it with, and there is no ground truth for the diff. Synthetic data with known answers tests more of the system.

### Parse (`ingest/parse.py`)
HTML → blocks (tables dropped, since they hold numbers, not language) → sections by heading pattern. Items 1A (risk factors), 3 (legal proceedings) and 7 (MD&A) for 10-Ks, and the matching Part I/II items for 10-Qs. When a heading appears twice (the table of contents, then the body), the last match wins.

### Diff (`diff/`)
- **Alignment.** Paragraph embeddings → cosine matrix → Hungarian assignment (`scipy.optimize.linear_sum_assignment`). Pairs at or above 0.80 are unchanged, pairs between 0.30 and 0.80 are edited (with a word-level redline), and unmatched paragraphs are added or deleted. The 0.80 threshold was tuned on synthetic ground truth (best F1 at 0.75) and then *frozen* at 0.80 to favor precision on "unchanged". It is not re-tuned per run, which would be snooping.
- **Boilerplate.** MinHash with LSH (8 bands) over added paragraphs across firms in the same year. A paragraph whose near-duplicates appear in at least 25% of filers that year is flagged as boilerplate (for example a new accounting standard everyone adopts) and kept, but excluded from signals.
- *Rejected:* greedy best-match alignment. It double-assigns when a paragraph is split in two, and the Hungarian method costs only milliseconds per section.

### Classify (`classify/`)
- **Taxonomy.** Eight frozen classes (`taxonomy.py`) with a 1–5 severity and a one-sentence rationale. The Pydantic `ChangeLabel` is the single contract shared by the teacher, the student and the API.
- **Teacher.** `ClaudeTeacher` uses structured outputs (`messages.parse` with `output_format=ChangeLabel`), a cached system prompt with few-shot examples, a versioned prompt (`p1`), and server-side model fallbacks. `SimulatedTeacher` stands in offline: it copies ground truth with an 8% error rate. Labels are cached in SQLite keyed by `(text_hash, model_version)`, so reruns and prompt-free reprocessing cost nothing.
- **Student.** TF-IDF over word 1–2 grams plus character 3–5 grams, multinomial logistic regression with balanced class weights, temperature scaling on a validation split, and a Ridge severity head. About 7,400 paragraphs per second on a CPU. `hf_student.py` has a DeBERTa-v3 or LoRA/QLoRA trainer with the same `fit/predict` interface for GPU use.
- **Routing.** Paragraphs whose student confidence is below the threshold (default 0.70, chosen from the gold routing curve) go to the teacher. That is about 10% of traffic.
- **Gold set.** Drawn *before* any training, stratified by class with each class capped at 30%, and removed from the training pool by hash. `assert_no_leakage` fails the run if any gold hash appears in training. A second, independent labeling pass on 150 items gives Cohen's kappa.
- *Rejected:* calling the LLM on everything (10× the cost, slower, and no faster to evaluate), and fine-tuning a transformer as the default (it needs a GPU; the linear student already beats its teacher on this data, and the HF path is there when real text needs it).

### Features (`features/`)
Per filing: similarity (cosine, Jaccard, edit ratio, changed share), per-class severity sums `sev_*`, an `llm_score` (severity weighted by `SIGNAL_WEIGHTS`) and its year-over-year change. Counts and shares are kept only as descriptive columns, since they duplicate the severity sums. The monthly panel uses `merge_asof(direction="backward")` on `effective_date` with a 92-day staleness limit, and cross-sectionally rank-normalizes each month.

### Research (`research/`)
- **Walk-forward.** Expanding window by year, purged (training rows whose 60-day label window overlaps the test year are dropped) and embargoed one month. Ridge regression with the alpha chosen *inside* the training window on its last 24 months.
- **Ablation.** Similarity only, similarity + LLM, and LLM only. The arms share splits, model and evaluation; only the features differ. A LightGBM ranker (`HistGradientBoosting` if `libomp` is missing) runs as a challenger.
- **Attribution.** Long-short quintile returns regressed on FF5 + momentum with Newey-West standard errors; a spanning test (the LLM arm's returns on the similarity arm's returns plus the factors); Fama-MacBeth with controls; IC and IC decay; event-study CARs by change type.
- **Overfitting control.** The Deflated Sharpe Ratio counts every arm and robustness cut as a trial (9 on the default run).
- *Rejected:* GBM as the headline model. It was the plan's suggestion, but it scored 0 bps out of sample here while Ridge did not. The challenger is kept so the comparison stays visible.

### Portfolio (`portfolio/`)
`cvxpy` maximizes score exposure minus a quadratic penalty on weights, subject to dollar, sector and size neutrality, a gross leverage limit of 2 and a 5% per-name cap (loosened automatically when the cross-section is too small to be feasible). Costs depend on size (smaller firms cost more). `PaperLedger` is append-only JSONL: it raises `BackfillError` on any write dated at or before the last entry, and the git commit of each run is recorded with the entry.

### Serving (`api/`, `search/`, `dashboard/`)
- FastAPI with an `X-API-Key` dependency, a per-key token bucket (in memory, Redis-ready), a TTL cache (Redis when `REDIS_URL` is set), cursor-free offset pagination with a total count, and Pydantic response models (OpenAPI at `/docs`).
- `/changes/{accession}` returns 404 only for an unknown filing. A known filing with no changes returns an empty page, because "nothing changed" is an answer, not an error.
- Search is hybrid: sparse BM25 (a matrix column sum, not a Python loop) plus TF-IDF dense cosine, fused with Reciprocal Rank Fusion, then reranked lexically (or with a cross-encoder when `sentence-transformers` is installed). `/ask` sends the top passages to Claude as citable documents and returns the answer with citations. Without credentials it falls back to an extractive answer and says so.
- *Rejected:* a hosted vector database. At around 10⁵ paragraphs, in-process sparse and dense search answers in milliseconds; pgvector is the next step if the corpus grows 100×.

### Operations (`pipeline/`, `infra/`, `.github/`)
- Tracking: every run writes params, metrics, step timings, the data snapshot hash and the git commit to `data/runs/<id>/` (and to MLflow when `MLFLOW_TRACKING_URI` is set).
- Registry: local JSON with staging and production stages. `promote_if_better` refuses a model that is worse on gold macro-F1.
- Monitoring: PSI on the predicted class mix, mean-confidence drop, missing filings, data-quality failures; alerts go to the log and optionally a webhook.
- CI: ruff, mypy, pytest with coverage, Docker builds. Scheduled workflow: a weekday synthetic run (run twice, so the second proves the steps are skipped) with the report uploaded as an artifact. Terraform: a versioned private S3 lake bucket, ECR, a Postgres warehouse on RDS, an ECS cluster, and an EventBridge rule that runs the pipeline task daily. The API is not yet an ECS service; it runs from the same image with `docker compose`.

## Known gaps

- **S3 sync.** `infra/terraform/main.tf` passes `REDLINE_LAKE_BUCKET` to the containers, but the pipeline reads and writes a local `data/` directory and there is no sync wrapper yet. Before deploying, add `aws s3 sync` at the start and end of the scheduled task, or point `REDLINE_DATA_DIR` at a mounted volume.
- **Real-data parsing is tested on EDGAR-format fixtures, not yet on a large real sample.** `redline load-real` builds the lake from EDGAR submissions, CRSP or free prices, and Ken French files; filer HTML varies, so check the parse step's data-quality issues on the first real run (see [real-data.md](real-data.md)).
- **Dashboard.** Streamlit only. The plan's Next.js front end is not built.
- **LightGBM on macOS** needs `brew install libomp`. Without it the challenger silently uses scikit-learn's `HistGradientBoostingRegressor`.
