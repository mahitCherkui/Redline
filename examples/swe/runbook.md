# Runbook

For whoever is on call for Redline. Each entry: how you notice, how to confirm, what to do, how to verify the fix.

## Daily pipeline run failed

- **Notice:** the scheduled GitHub Actions run or ECS task exits non-zero; no new `reports/report.md`.
- **Confirm:** the last log lines name the step: `step <name> running` with no matching `done`.
- **Act:**
  1. Read the traceback. Most failures are inputs: a vendor file missing, EDGAR throttling, a schema violation (pandera names the column and the failing rows).
  2. Fix the input, then rerun. Completed steps are skipped by fingerprint, so only the failed step and its dependents run:
     ```bash
     redline run
     ```
  3. If a step must be recomputed even though its inputs look unchanged: `redline run --steps <step> --force`.
- **Verify:** `reports/metrics.json` → `pipeline.data_quality_issues` is empty and `pipeline.skipped_steps` lists the steps that were already done.
- The API keeps serving the previous snapshot throughout. Nothing is half-written: single-table writes are atomic renames.

## Data-quality alert

- **Notice:** `monitoring.alerts` contains `data_quality`; the report's "Data-quality issues" count is above 0.
- **Confirm:** run the checks directly:
  ```bash
  redline sql @examples/data/queries.sql
  ```
  Query 5 lists duplicates, empty filings and outlier paragraphs; query 3 lists point-in-time violations.
- **Act:** a duplicate accession or a lookahead violation is a **stop-the-line** bug. Don't publish scores. Find the writer (each table has one; see `docs/architecture.md`), fix it, and rerun from that step with `--force`.

## Missing filings

- **Notice:** alert `missing_filings > 0`: firms whose last 10-K was accepted more than 395 days ago (a year plus 30 days' grace) and that are not delisted.
- **Act:** check EDGAR directly for those CIKs. A real late filing (NT 10-K) is information, not an error; leave it. A download gap: `redline ingest-edgar --start <year> --end <year> --ciks <cik ...>` (downloads are idempotent).

## Classifier drift

- **Notice:** `class_mix_psi` above 0.10 (warn) or 0.25 (page), or mean confidence on recent filings more than 0.05 below training.
- **Confirm:** compare the recent class mix with training in `reports/metrics.json` → `classifier.inference.class_mix`. Read 20 recent low-confidence paragraphs:
  ```bash
  redline sql "SELECT DISTINCT l.label, l.confidence, LEFT(c.text, 120) AS text FROM labels l JOIN changes c USING (text_hash) WHERE l.source = 'student' ORDER BY l.confidence LIMIT 20"
  ```
- **Act:** new vocabulary (a new regulation everyone discloses) → lower the routing threshold temporarily so more goes to the teacher, then retrain the student on the new teacher labels. A real label-quality drop → roll back (below).

## Roll back the student

1. In `data/models/registry.json`, point `production` at the previous version.
2. `redline run --steps classify features research score monitor report --force`.
3. Verify: the ladder in the new report shows the previous version's gold macro-F1.

## API: elevated latency or errors

- **Confirm:** `curl -s localhost:8000/health` should return `{"status":"ok", ..., "data_ready":true}`. Then:
  ```bash
  redline bench-api --n 300
  ```
  Baseline on one worker: p50 15 ms, p95 41 ms.
- **429s from a legitimate client:** the limit is per key (`REDLINE_RATE_LIMIT_RPS`, `REDLINE_RATE_LIMIT_BURST`). Responses carry `Retry-After`; tell the client to honor it, or raise their limit.
- **Slow `/search`:** search runs in-process. Add replicas; check that `REDIS_URL` is set so the response cache is shared.
- **New data not showing:** the API loads the lake once per process. After a pipeline run, restart (or roll) the API tasks.

## Paper ledger refused a write

- **Notice:** `live.written: false` with reason `refusing to backfill`.
- **This is expected** when the pipeline is rerun for a month that already has an entry. Never delete or edit `paper_ledger.jsonl` to "fix" it. If an entry is genuinely wrong, append a correcting entry for the next date and note why in the PR.

## Rotate an API key

1. Add the new key: `REDLINE_API_KEYS=old,new`; deploy.
2. Move the client to the new key.
3. Remove the old key; deploy. Each step is a config change only.
