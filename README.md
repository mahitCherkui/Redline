# Redline

LLM-powered SEC filing change detection and alpha research platform: paragraph-level 10-K/10-Q diffing, a distilled transformer classifier, factor-neutral backtesting, and a live scoring pipeline.

**Research question.** Does classifying the *type* of year-over-year language change in a filing (new risk, new litigation, weaker outlook…) predict risk-adjusted returns beyond the raw text-similarity signal from *Lazy Prices* (Cohen, Malloy & Nguyen)?

> **Status, stated plainly.** Everything below runs end to end today, offline, on a **synthetic** universe (300 generated companies, 3,510 10-K filings, 2012–2023) with a *planted* effect. That proves the machinery works; it is not evidence about markets. Swap in EDGAR + CRSP + the Claude teacher ([docs/real-data.md](docs/real-data.md)) to get real numbers. `redline tailor` renders synthetic numbers as `[synthetic: x]` so they can't end up on a resume by accident.
>
> Research and paper trading only. Do not trade real money on this signal.

## Quick start

```bash
make setup
```

```bash
.venv/bin/redline run
```

That runs the whole DAG (about 30 seconds on a laptop) and writes `reports/report.md` and `reports/metrics.json`. Then:

```bash
.venv/bin/redline tailor --role data-scientist --level senior
```

```bash
.venv/bin/redline serve
```

```bash
.venv/bin/streamlit run dashboard/app.py
```

The first prints a resume, demo and interview pack for that role and level, built from your run's numbers. The second starts the API (docs at http://127.0.0.1:8000/docs, key `dev-key`). The third opens the dashboard (needs `pip install -e ".[dashboard]"`).

## Pick your discipline

The same system tells a different story for each job. Each guide says what to lead with, what to cut, and how the framing changes from junior to staff.

| Discipline | Guide | Roles covered | Worked examples |
|---|---|---|---|
| Data | [docs/roles/data.md](docs/roles/data.md) | data analyst, data scientist, analytics engineer, data engineer, quant researcher | [examples/data/](examples/data/): SQL, data model, decision memo |
| AI / ML | [docs/roles/ai-ml.md](docs/roles/ai-ml.md) | ML engineer, applied scientist, LLM engineer, MLOps | [examples/ml/](examples/ml/): eval readout, model card |
| Software | [docs/roles/swe.md](docs/roles/swe.md) | backend, platform/SRE, full-stack | [examples/swe/](examples/swe/): design doc, runbook, API session |

Ready-made packs for 14 role and level combinations are in [examples/role-packs/](examples/role-packs/). All 48 (12 roles × 4 levels) from your own run: `make packs` (writes `reports/packs/`).

## Architecture

```mermaid
flowchart LR
  subgraph Ingest
    A[EDGAR async client<br/>10 req/s, backoff] --> B[Parse HTML/iXBRL<br/>Items 1A, 3, 7]
    R[CRSP daily + delisting<br/>Ken French FF5+UMD] --> L
    E[CIK to PERMNO<br/>validity ranges] --> L
  end
  B --> L[(Parquet lake<br/>DuckDB views)]
  L --> D[Diff: Hungarian alignment<br/>+ MinHash boilerplate]
  D --> C{Student classifier<br/>calibrated}
  C -- low confidence --> T[Teacher LLM<br/>structured output, cached]
  C --> F[Filing features<br/>point-in-time]
  T --> F
  F --> Q[Research: ablation, FF6 alpha,<br/>Fama-MacBeth, DSR, costs]
  F --> S[Score + cvxpy neutral weights]
  S --> P[(Append-only<br/>paper ledger)]
  L --> API[FastAPI + hybrid RAG search]
  P --> API
  API --> UI[Dashboard]
  M[Monitoring: drift, freshness,<br/>validation alerts] -.-> C
```

Everything before the classifier replicates the published baseline; the classifier is the new piece; everything after it turns the result into a live, queryable system. Details, including the decisions and what was rejected, are in [docs/architecture.md](docs/architecture.md).

## What the synthetic run shows

From `reports/report.md` on the default run. **Synthetic, planted effect: proof the pipeline works, not a finding.**

| Area | Metric | Value |
|---|---|---|
| Scale | Filings / firms / years | 3,510 / 300 / 2012–2023 |
| Scale | Changed paragraphs (boilerplate flagged) | 4,637 (263) |
| Classifier | Macro-F1 on 500-paragraph gold set: keyword → emb+LR → student → teacher → routed | 0.66 → 0.89 → 0.95 → 0.91 → 0.97 |
| Classifier | Cohen's kappa (second labeling pass, n=150) | 0.91 |
| Efficiency | Routed to teacher; est. cost per filing routed vs teacher-only | 9.5%; $0.0008 vs $0.0082 |
| Efficiency | Student throughput (CPU) | ~7,400 paragraphs/s |
| Signal | FF5+UMD alpha, bps/month (t): similarity only / +LLM / LLM only / GBM challenger | 107 (2.7) / 64 (2.0) / 96 (4.1) / 0 (0.0) |
| Portfolio | Deflated Sharpe probability across 9 variants | 0.30 |
| Portfolio | Optimized sector- and size-neutral, net of costs | Sharpe −0.13 |
| System | API p50 / p95 at ~360 req/s (one worker, localhost) | 15 ms / 41 ms |
| System | Tests, line coverage, pipeline runtime | 34 passing, 82%, ~30 s |

Mixed results are reported as they came out. On this data the combined model did *not* beat the similarity baseline, the LLM-only features did, the gradient-boosted challenger failed out of sample, and the neutral optimized book lost money after costs. That is the point of having an ablation, a DSR and net-of-cost numbers.

## How the plan's pitfalls are handled

| Pitfall | Where it is handled |
|---|---|
| Lookahead | Every record keyed on EDGAR acceptance time; after-16:00 filings start next trading day (`reference/entity.py`); `merge_asof` backward; SQL check in `examples/data/queries.sql` |
| Survivorship | Delisted firms kept with delisting returns; CIK→PERMNO ranges (`reference/`) |
| Label leakage | Gold set drawn first, excluded by hash; `assert_no_leakage` fails the run (`classify/gold.py`) |
| Overlapping windows | Purged + embargoed walk-forward (`research/walkforward.py`) |
| Data snooping | Frozen taxonomy and prompt versions; nested hyperparameter selection; every variant counted in the Deflated Sharpe |
| Ignoring costs | Size-dependent cost model; gross and net reported side by side |
| Polish before results | Report and ablation are generated by the pipeline itself |

## Repository layout

```
src/redline/
  ingest/        EDGAR client, HTML parser, synthetic universe generator
  reference/     entity map (point in time), CRSP / Ken French loaders
  validation/    pandera schemas + data-quality checks
  diff/          similarity baselines, Hungarian alignment, redlines, MinHash boilerplate
  classify/      teacher (Claude / simulated), student, calibration, routing, gold set, HF/LoRA trainer
  features/      filing features, point-in-time monthly panel
  research/      event study, sorts, factor alpha, Fama-MacBeth, walk-forward, DSR, ablation
  portfolio/     cvxpy optimizer, cost model, append-only paper ledger
  pipeline/      DAG, Prefect flow, tracking + registry, monitoring, report
  api/           FastAPI app, rate limiting, cache
  search/        BM25 + dense hybrid retrieval, reranking, cited answers
  careers/       role and seniority profiles, `redline tailor`
dashboard/       Streamlit app
eval/            labeling guidelines, gold-set workflow
examples/        data / ml / swe worked examples, role packs, sample run
infra/           Dockerfile, SQL warehouse schema, Terraform (AWS)
tests/           unit + integration (tiny synthetic universe), Locust load test
docs/            architecture, real data, role guides, setup checklist
```

## Commands

| Command | What it does |
|---|---|
| `redline run [--firms N] [--steps ...] [--force]` | Run the DAG; unchanged steps are skipped by fingerprint |
| `redline sql "<query>"` or `redline sql @file.sql` | SQL over the lake |
| `redline tailor --role R --level L` / `--list` / `--all DIR` | Role packs |
| `redline serve` / `redline bench-api` | API, and a latency benchmark against it |
| `redline gold export` / `redline gold import` | Hand-labeling workflow for the real gold set |
| `redline ingest-edgar --start 2015 --end 2024` | Real EDGAR download (needs `SEC_USER_AGENT`) |
| `redline promote` | Staging → production for the student if it is at least as good on gold |
| `make test-report` | Tests with coverage → `reports/tests.json`, which feeds the test count into role packs |

## Setup checklist

See [docs/setup-checklist.md](docs/setup-checklist.md): local setup, optional extras, real data, and publishing the repo.

## License and disclaimer

MIT. Research and educational use. Nothing here is investment advice, and the paper portfolio never places real trades.
