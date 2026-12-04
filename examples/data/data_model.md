# Data model

The lake is Parquet files with DuckDB views on top (`redline sql`). `infra/sql/schema.sql` has the same model as Postgres DDL for the warehouse. Each table has one stated grain, one key, and one step that writes it.

## Entity-relationship sketch

```mermaid
erDiagram
  FIRMS ||--o{ ENTITY_MAP : "cik, validity ranges"
  FIRMS ||--o{ FILINGS : files
  FILINGS ||--o{ PARAGRAPHS : contains
  FILINGS ||--o{ CHANGES : "vs prior-year filing"
  CHANGES }o--|| LABELS : "text_hash"
  FILINGS ||--|| FEATURES : "one row per filing"
  ENTITY_MAP ||--o{ DAILY_RETURNS : permno
  FEATURES ||--o{ SCORES : "as of month"
  SCORES ||--o{ PAPER_LEDGER : "rebalance"
```

## Tables

| Table | Grain | Key | Notable columns | Notes |
|---|---|---|---|---|
| `firms` | firm | `cik` | `permno`, `sector`, `fye_month`, `delisted_on` | Dimension. Delisted firms stay. |
| `entity_map` | (cik, link range) | `cik, valid_from` | `permno`, `ticker`, `valid_to` | Slowly changing dimension (type 2). Ticker changes and re-links get new rows, never updates. |
| `filings` | filing | `accession` | `accepted_at`, `effective_date`, `prev_accession` | `effective_date` is the first trading day the market could act: the acceptance date, or the next trading day if accepted after 16:00 ET. |
| `paragraphs` | (filing, section, position) | `accession, section, position` | `text`, `text_hash` | Partitioned by `fiscal_year`. Tables in the HTML are dropped at parse time. |
| `changes` | (filing, changed paragraph) | `accession, section, position, change_type` | `text`, `prev_text`, `similarity`, `redline`, `is_boilerplate` | Unchanged paragraphs are not stored. Deletions keep the prior text in `prev_text` (and `text`), so a deleted risk can still be labeled. |
| `labels` | paragraph content × model version | `text_hash` (active version) | `label`, `severity`, `confidence`, `source` | Keyed on content hash, so identical paragraphs across firms and years are labeled once. `source` is `student` or `teacher`. |
| `features` | filing | `accession` | `sim_*`, `sev_*`, `llm_score`, `d_llm_score`, `effective_date` | Only computable from information available at `effective_date`. |
| `daily_returns` | (permno, date) | both | `ret`, `mcap`, `dlret` | `dlret` is set on the delisting date and compounded into that day's return. |
| `scores` | (month, permno) | both | `score`, `weight`, `accession` | The live cross-section; `accession` traces each score to the filing behind it. |
| `paper_ledger` | rebalance | `asof` | weights, model version, git commit | Append-only. The code raises `BackfillError` on writes dated at or before the last entry, and the warehouse role has no UPDATE or DELETE. |

## Design decisions

- **Keys are natural where the source has one** (SEC accession, CRSP PERMNO) and content hashes where it doesn't (`text_hash`). Hash keys make labeling idempotent and let the label cache survive re-parsing.
- **Point in time is a column, not a convention.** Every fact that feeds a signal carries `effective_date`, and joins to returns use `merge_asof(direction="backward")` (or `r.date > effective_date` in SQL). Query 3 in [queries.sql](queries.sql) checks it: 0 violations on 3,510 filings.
- **Identity is resolved as of a date.** `resolve_point_in_time(filings, entity_map)` picks, for each filing, the `entity_map` row whose range covers its acceptance time (filings with no valid link keep a null PERMNO and are reported), so a firm that changed tickers in 2019 joins to the right PERMNO before and after.
- **No survivorship filter anywhere.** Query 4: all 300 firms appear in returns; 18 have a delisting return (average −30% on the synthetic run).
- **Validation before every write.** Pandera schemas (`validation/schemas.py`) check types, ranges and uniqueness, and `quality_checks` adds rules such as "no filing without paragraphs". Failures are recorded in `metrics.json` under `pipeline.data_quality_issues` and raise monitoring alerts.

## Sample output (synthetic run)

```
== Point-in-time check
   filings  lookahead_violations  after_close_same_day
0     3510                     0                     0

== Data quality
                   check_name  failures
0        duplicate accessions         0
1  filings with no paragraphs         0
2     paragraphs > 5000 chars         0
```
