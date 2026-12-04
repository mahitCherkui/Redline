# Design doc: Redline filing-change service

**Status:** implemented (v0.1) · **Scope:** the pipeline, the lake, the API and the dashboard · **Non-goals:** real-money trading, sub-minute latency on new filings

## 1. Problem

Analysts and a research process need the year-over-year language changes in every 10-K and 10-Q, labeled by type and severity, queryable by firm, filing and topic, plus a daily score per firm. Inputs come from the SEC (rate-limited at 10 requests/s, filings arrive throughout the day, mostly after market close) and a licensed returns vendor (daily file).

## 2. Requirements

| | Requirement | Target |
|---|---|---|
| F1 | Diff each new filing against the same firm's prior-year filing at paragraph level | all 10-K/10-Q, Items 1A/3/7 |
| F2 | Label each changed paragraph (8 types, severity) with a citation-ready rationale | |
| F3 | Serve filings, changes, scores, portfolio, search and cited Q&A over HTTP | |
| F4 | Record each day's paper portfolio immutably | no edits, no backfill |
| N1 | Freshness: a filing accepted by 20:00 ET is visible by 06:00 ET | daily batch |
| N2 | Read latency | p95 < 100 ms at 100 req/s per instance |
| N3 | Availability of reads | 99.5% monthly |
| N4 | Cost | < $1/day in LLM calls at steady state |
| N5 | Reproducibility | any result traceable to code commit, config and data snapshot |

## 3. Architecture

```
            daily (EventBridge / Prefect / cron)
                          │
 EDGAR ──► ingest ─► parse ─► diff ─► classify ─► features ─► research/score ─► monitor ─► report
 vendor ─┘    │                          │  ▲                       │
              ▼                          ▼  │ low confidence         ▼
         Parquet lake (S3) ◄──────── label cache (SQLite → Postgres)   paper ledger (append-only)
              │                                                       │
              ├──────────────► API (FastAPI, N replicas) ◄────────────┤
              │                    │   ▲                              │
              │                Redis (response cache)                 │
              └──────────────► dashboard (Streamlit, read-only) ◄─────┘
```

**Boundary:** the batch writes, the API reads. The API never writes to the lake; the only shared mutable thing is the ledger, and only the batch appends to it.

## 4. Key decisions

| Decision | Chosen | Alternatives | Why |
|---|---|---|---|
| Processing model | Daily batch DAG with per-step fingerprints | Streaming per filing (queue + workers) | N1 allows hours. Batch makes reprocessing and backtests the same code path. Streaming is the v2 path (§8). |
| Storage | Parquet + DuckDB views; Postgres for the warehouse | Postgres only; a vector DB | Columnar scans for research; zero-ops locally. Postgres + pgvector when concurrent writers or 100× corpus arrive. |
| Idempotency | Content hashes (`text_hash`), accession keys, a skip-if-done manifest | Timestamps | Re-running any day is safe; a crash mid-step leaves the previous outputs intact (writes go to a temp file, then rename). |
| LLM usage | Distilled student on everything, LLM on the ~10% the student is unsure of, cache by (hash, model version) | LLM on everything | 10× cheaper (N4), faster, and the student scores higher on gold. |
| API state | Read-only, in-process snapshot of the lake loaded once per process | Query the lake per request | p95 41 ms locally. The trade-off: new data needs a restart or rolling deploy (§7). |
| Auth / limits | API key header, token bucket per key, 429 with `Retry-After` | OAuth | Machine clients; OAuth is a gateway concern if this becomes multi-tenant. |
| Ledger integrity | App refuses backdated writes and records the git commit; DB role has INSERT but no UPDATE/DELETE | Trust the code | Defense in depth: a bug or a person can't rewrite history. |

## 5. API

| Endpoint | Purpose | Notes |
|---|---|---|
| `GET /health` | liveness + data readiness | unauthenticated |
| `GET /filings/{cik}` | a firm's filings with change summary | paginated |
| `GET /changes/{accession}` | redlined changed paragraphs with labels | 404 = unknown filing; 200 with an empty page = no changes |
| `GET /scores` | latest cross-section of scores and weights | paginated |
| `GET /portfolio` | latest paper rebalance and history | |
| `GET /search?q=` | hybrid BM25 + dense with RRF and reranking | filters: label, fiscal year |
| `GET /ask?q=` | cited answer from retrieved paragraphs | falls back to extractive when the LLM is unavailable; `mode` says which |

Errors are JSON `{"detail": ...}`. Pagination: `limit` (capped per endpoint: 200 for filings, 500 for changes, 1,000 for scores) and `offset`, plus `total`.

## 6. Failure modes

| Failure | Effect | Handling |
|---|---|---|
| EDGAR 429/5xx | ingest slows | token bucket at 10 req/s, exponential backoff with cap, resume (downloads are idempotent) |
| Malformed filing HTML | missing sections | the filing parses to zero paragraphs instead of failing the run; the data-quality check flags filings with no paragraphs, and they are listed in the report |
| Teacher API outage | uncertain paragraphs keep the student's label | server-side model fallback first; a failed call is logged, the student label stays (`source=student`), and nothing is cached, so the next run retries it |
| Pipeline crash mid-step | stale but consistent data | the manifest isn't updated for the failed step; the next run redoes it; the API keeps serving the previous snapshot |
| Bad model promoted | label quality drops | registry promotes only if gold macro-F1 ≥ production; PSI and confidence alerts; rollback = repoint production |
| Redis down | shared cache unavailable | the cache logs a warning and falls back to an in-process cache for that request; rate limits are per process today (in memory), so they are unaffected. Moving limits to Redis is the multi-replica step (§8) |
| Accidental ledger rewrite | history lost | refused in code and by DB grants |

## 7. Operations

- **SLOs:** N2 and N3 above; freshness N1 measured as (report time − latest acceptance time).
- **Alerts:** data quality, missing filings, PSI > 0.25, confidence drop > 0.05, pipeline failure (CI scheduled run or ECS task exit code).
- **Deploy:** CI builds three images from one Dockerfile (pipeline, api, dashboard). The API reloads data on start, so a pipeline run is followed by a rolling restart of API tasks.
- **Runbook:** [runbook.md](runbook.md).

## 8. Scaling: what breaks at 100×, and what changes first

| Pressure | First thing to break | Change |
|---|---|---|
| 100× read traffic | one process's CPU on `/search` | more replicas behind the load balancer (stateless), Redis cache shared, precomputed search index loaded from S3 |
| 100× corpus (all filers, all sections, 20 years) | in-process search memory; the diff step's runtime | pgvector or OpenSearch for search; diff partitioned by year and firm across workers (the step is already per filing pair) |
| Intraday freshness | the daily batch | event-driven: a queue of new accessions from the EDGAR RSS feed → workers that run parse → diff → classify for one filing; features recomputed per firm |
| Multi-tenant | API keys in env vars | keys in a database with scopes and quotas; gateway handles auth |

## 9. Testing

- Unit tests per module (diff alignment, parser, calibration, the optimizer's constraints, the ledger's backfill refusal, the API contract).
- An integration test runs the full DAG on a 70-firm synthetic universe in about 15 seconds, then hits every endpoint (200, 401, 404, 429, pagination) and checks that a rerun skips every step.
- Load test: `redline bench-api` and a Locust file. Latest: p50 15 ms, p95 41 ms, p99 183 ms at 360 req/s, one worker, 1,000 requests, 0 errors.
- CI: ruff, mypy, pytest with coverage (82%), Docker builds.
