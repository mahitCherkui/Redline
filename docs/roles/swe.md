# Redline for software engineering roles

SWE roles get hired on **system design, implementation, testing, reliability and ownership**. Present Redline as a production system: a typed API over a daily batch pipeline, with clear contracts, tests at every layer, an append-only ledger that cannot be rewritten, and runbooks. The ML is "the service's business logic"; describe its contract, not its math.

Generate your pack: `redline tailor --role <id> --level <junior|mid|senior|staff>`.

## Which role, which emphasis

| Role (`--role`) | Lead with | Prove it with | Cut or shorten |
|---|---|---|---|
| Backend (`backend-engineer`) | FastAPI service: auth, rate limiting, caching, pagination, OpenAPI; tests; load test | `api/`, `tests/test_pipeline_integration.py`, `reports/loadtest.json` | Fama-MacBeth, LoRA |
| Platform / SRE (`platform-engineer`) | Containers, Terraform, CI/CD, scheduled jobs, alerts, SLOs, runbooks | `infra/`, `.github/workflows/`, [runbook.md](../../examples/swe/runbook.md) | Factor models |
| Full-stack (`full-stack-engineer`) | The redline view (side-by-side diff, labels, score history) and the API endpoints that serve the same views | `dashboard/app.py`, `api/app.py` | Factor models |

## How seniority changes the story

| Level | What the reader is checking | How to frame Redline |
|---|---|---|
| Junior | Can you implement and test a feature well? | One endpoint or one pipeline step, its tests, and a bug the tests caught (the student's class-index mapping broke when a class was missing from training; a 2-class unit test found it). |
| Mid | Can you own a service? | The API end to end: contract, auth, limits, caching, the benchmark, the 404-vs-empty-page decision for filings with no changes. |
| Senior | Do you design for failure and for other engineers? | [design_doc.md](../../examples/swe/design_doc.md): boundaries, idempotency, failure modes, SLOs, what breaks at 100× and how you'd change it. |
| Staff | Can you set technical direction across systems? | The contracts between teams (schemas, API models), build-vs-buy (pgvector vs a vector DB), the migration path from batch to streaming, risks retired. |

## System design, implementation, testing, reliability, ownership

**System design.** Batch DAG writes a Parquet lake (source of truth) → the API and the dashboard read it, read-only. Moving the dashboard onto the API (one read path, one auth story) is the next step if it gets outside users. The write path and the read path share no mutable state except the append-only ledger. See [design_doc.md](../../examples/swe/design_doc.md).

**Implementation.** Typed throughout (mypy clean), Pydantic response models, dependency-injected auth, a token-bucket limiter per key (Redis-ready), TTL cache with a Redis backend, sparse-matrix BM25 so search stays in the tens of milliseconds.

**Testing.** 34 tests: unit tests per module, plus an integration suite that runs the entire DAG on a tiny deterministic synthetic universe and then exercises the API contract (401, 404, 429 with Retry-After, pagination), the rerun-skips behavior and the no-backfill ledger. CI runs ruff, mypy, pytest with coverage, and builds all three images.

**Reliability.** Idempotent steps, fingerprinted on config, inputs and code; validation gates before writes; retries with capped backoff on EDGAR; alerts on drift, freshness and validation; health check; the ledger refuses backdated or lookahead writes in code and the SQL role can't UPDATE/DELETE it.

**Ownership.** Runbooks, SLOs, the benchmark you reran after finding the limiter was throttling it, and the bug list you closed.

## Measured, not claimed

`redline bench-api` against one uvicorn worker on a laptop, with the limiter lifted: p50 15 ms, p95 41 ms, about 360 req/s over 1,000 mixed requests. The first run reported p95 710 ms; two causes, both fixed: the limiter was throttling the benchmark, and BM25 scored documents in a Python loop (now a sparse-matrix column sum).

## Questions you should be able to answer

1. Walk me through a request to `/changes/{accession}`: auth, limit, cache, data access.
2. What happens if the pipeline crashes halfway through `classify`?
3. How do you guarantee the paper ledger is never rewritten?
4. Where does this break at 100× traffic, and what changes first?
5. How do you test a system whose real inputs come from the SEC and a paid data vendor?
