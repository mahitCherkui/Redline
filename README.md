# Redline

[![ci](https://github.com/mahitCherkui/Redline/actions/workflows/ci.yml/badge.svg)](https://github.com/mahitCherkui/Redline/actions/workflows/ci.yml)

Redline finds what changed in a company's annual report (SEC 10-K) since last year, uses an LLM to classify each change (a new risk, a lawsuit, a weaker outlook, a going-concern warning…), and tests whether those changes predict the stock's returns.

**The question it answers:** *Lazy Prices* (Cohen, Malloy & Nguyen, 2020) showed that firms whose filings change a lot tend to underperform. Redline asks whether the **type** of change carries information beyond **how much** changed.

> **Status.** Everything runs end to end today. Out of the box it runs on a synthetic universe (300 generated companies, 2012–2023, with a planted effect) so you can try it in seconds without any accounts. To run it on real SEC filings and stock returns, follow [docs/real-data.md](docs/real-data.md).
>
> Research and paper trading only. Nothing here is investment advice, and it never places real trades.

## How it works

```mermaid
flowchart LR
  A[SEC EDGAR filings] --> B[Parse sections<br/>Items 1A, 3, 7]
  R[Daily returns + factors] --> L
  B --> L[(Parquet lake<br/>DuckDB SQL)]
  L --> D[Diff vs last year<br/>paragraph alignment + redlines]
  D --> C{Fast classifier}
  C -- unsure --> T[Claude<br/>structured labels, cached]
  C --> F[Features per filing]
  T --> F
  F --> Q[Backtest: factor alpha,<br/>costs, overfitting checks]
  F --> S[Daily scores +<br/>paper portfolio]
  L --> API[REST API + search]
  S --> API
  API --> UI[Dashboard]
```

1. **Collect.** Download 10-K filings from EDGAR (rate-limited, resumable), plus daily stock returns and Fama-French factors.
2. **Find the changes.** Split each filing into Risk Factors, Legal Proceedings and MD&A, match every paragraph to its counterpart from last year, and mark it as added, deleted or edited, with a word-level redline:
   > We [-expect continued growth-] {+no longer expect growth+} in bookings…
3. **Label them.** Classify each changed paragraph into one of 8 types with a 1–5 severity. Claude labels a training set with structured outputs; a small, fast classifier learns from those labels and handles everything, sending only the cases it's unsure about back to Claude (about 10% of the cost of labeling everything with the LLM).
4. **Test whether it matters.** Turn the labels into a score per company and backtest it without lookahead or survivorship bias, after trading costs, against the text-similarity baseline.
5. **Serve it.** A daily pipeline scores companies, records a paper portfolio that can't be rewritten, and monitors itself; results are available through an API, a dashboard and SQL.

## Features

**Data**
- Async EDGAR client: 10 requests/second limit, retries with backoff, resumable downloads
- `load-real` turns EDGAR submissions, CRSP (or free prices) and Ken French factors into clean tables
- Point-in-time design: every record is keyed on the SEC acceptance timestamp; filings accepted after 4 pm count from the next trading day
- Delisted companies and their final returns are kept (no survivorship bias)
- Parquet data lake with DuckDB views, so every table can be queried with SQL
- Schema validation and data-quality checks before every write

**Change detection**
- Paragraph alignment with the Hungarian algorithm on text embeddings
- Word-level redlines for edited paragraphs
- Cross-company boilerplate detection (MinHash LSH), so changes every filer made at once are ignored

**Classification**
- 8-class taxonomy with severity, frozen and versioned
- Claude teacher with structured outputs, a versioned prompt, prompt caching and a label cache keyed by paragraph hash
- Distilled classifier (about 7,000 paragraphs/second on a CPU) with calibration and confidence routing
- Hand-labeled evaluation set held out by hash, inter-annotator agreement, and a comparison ladder from keyword rules up to the LLM
- Optional transformer / LoRA training path for GPUs

**Research**
- Purged, embargoed walk-forward validation
- Three-way comparison: similarity only, similarity + labels, labels only
- Fama-French 5-factor + momentum alpha with Newey-West errors, Fama-MacBeth regressions, event studies by change type
- Size-dependent transaction costs, robustness splits, and a Deflated Sharpe Ratio for the number of variants tried
- Dollar-, sector- and size-neutral portfolio optimizer (cvxpy)

**Running it**
- One-command pipeline that skips steps whose inputs and code haven't changed
- Append-only paper-trading ledger that refuses backdated writes
- Monitoring: classifier drift, confidence drops, missing filings, data-quality alerts (optional webhook)
- Run tracking and a model registry that promotes a new model only if it's at least as good
- FastAPI service: API keys, rate limiting, caching, pagination, hybrid keyword + semantic search, and question answering with citations
- Streamlit dashboard with side-by-side redlines
- Docker images, docker compose stack, Terraform for AWS, GitHub Actions CI

## Setup

**Requirements:** Python 3.11+ and `make`. Docker is optional.

```bash
git clone https://github.com/mahitCherkui/Redline.git
```

```bash
cd Redline && make setup
```

`make setup` creates `.venv` and installs the package with its dev, research and LLM extras. On macOS, also run `brew install libomp` to enable LightGBM (without it, a scikit-learn model is used instead).

### Run the demo (no accounts needed)

```bash
make demo
```

This runs the whole pipeline on the synthetic universe in about 30 seconds and writes `reports/report.md` and `reports/metrics.json`.

### Start the API

```bash
make serve
```

Interactive docs at http://127.0.0.1:8000/docs. Send the header `X-API-Key: dev-key`. For example:

```bash
curl -s -H "X-API-Key: dev-key" "http://127.0.0.1:8000/search?q=going%20concern&k=3"
```

### Open the dashboard

```bash
.venv/bin/pip install -e ".[dashboard]" && make dashboard
```

### Query the data with SQL

```bash
.venv/bin/redline sql @examples/data/queries.sql
```

### Run with Docker

```bash
docker compose run --rm pipeline run
```

```bash
docker compose up api dashboard
```

### Run on real data

1. `cp .env.example .env` and set `SEC_USER_AGENT="Your Name you@example.com"`.
2. Sign in to Claude with `ant auth login` (or set `ANTHROPIC_API_KEY` in `.env`).
3. Download filings, load returns and factors, label a test set, and run. [docs/real-data.md](docs/real-data.md) walks through each step, including a free-data mode for use before you have CRSP access.

## Commands

| Command | What it does |
|---|---|
| `redline run [--source synthetic\|edgar] [--steps …] [--force]` | Run the pipeline; unchanged steps are skipped |
| `redline ingest-edgar --start Y --end Y [--ciks …]` | Download 10-K filings from EDGAR |
| `redline load-real --ff5 … --mom … (--crsp-dsf … --crsp-link … \| --prices … --tickers …)` | Load real filings, returns and factors |
| `redline gold export` / `redline gold import` | Export paragraphs to hand-label; import the labels as the test set |
| `redline sql "<query>"` or `redline sql @file.sql` | Query any table with SQL |
| `redline serve` / `redline bench-api` | Start the API / benchmark its latency |
| `redline promote` | Promote the latest classifier if it's at least as good as production |

Make shortcuts: `make setup`, `make demo`, `make test`, `make lint`, `make serve`, `make dashboard`.

## Example output (synthetic demo)

From `reports/report.md` after `make demo`. These numbers prove the pipeline works on generated data; they are not findings about real markets.

| | |
|---|---|
| Scale | 3,510 filings, 300 firms, 4,637 changed paragraphs |
| Classifier accuracy (macro-F1, held-out set) | keyword rules 0.66 → fast classifier 0.95 → with routing 0.97 |
| Cost | 9.5% of paragraphs sent to Claude; about $0.0008 per filing |
| Event study | filings dominated by "weaker outlook" changes: −4.1% over the next 60 trading days |
| API latency | p50 15 ms, p95 41 ms on one worker |

The full sample report is in [examples/sample-run/report.md](examples/sample-run/report.md).

## Project layout

```
src/redline/
  ingest/       EDGAR client, real-data loaders, filing parser, synthetic data generator
  reference/    company identity over time, returns and factor loaders
  validation/   table schemas and data-quality checks
  diff/         paragraph alignment, redlines, boilerplate detection
  classify/     Claude teacher, fast classifier, calibration, routing, evaluation
  features/     per-filing features and the monthly research panel
  research/     backtests, factor models, event studies, overfitting checks
  portfolio/    optimizer, transaction costs, paper-trading ledger
  pipeline/     pipeline steps, tracking, model registry, monitoring, report
  api/          REST API, rate limiting, caching
  search/       hybrid search and cited answers
dashboard/      Streamlit app
eval/           labeling guidelines for the hand-labeled test set
examples/       sample queries, write-ups and a full sample report
infra/          Dockerfile, Postgres schema, Terraform
tests/          unit, integration and load tests
docs/           architecture, real-data guide, setup checklist
```

## Testing

```bash
make test
```

```bash
make lint
```

The integration tests run the entire pipeline on a small generated universe, including the real-data loaders on EDGAR-, WRDS- and Ken French-formatted files, and check the API end to end. CI runs linting, type checks, tests and Docker builds on every push.

## Documentation

- [docs/architecture.md](docs/architecture.md): components, data contracts, design decisions and known gaps
- [docs/real-data.md](docs/real-data.md): running on EDGAR, CRSP and Ken French data
- [docs/setup-checklist.md](docs/setup-checklist.md): step-by-step setup
- [eval/labeling_guidelines.md](eval/labeling_guidelines.md): how to label the test set

## License

MIT.
