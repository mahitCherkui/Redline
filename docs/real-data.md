# Running Redline on real data

The default run is synthetic. To get numbers you can put on a resume you need three inputs: filings from EDGAR (free), daily returns with delisting returns (CRSP via WRDS, usually through a university), and factor returns (Ken French's library, free). The teacher LLM is optional but recommended.

Until you've done this, every number `redline tailor` prints is marked `[synthetic: x]`.

## 1. Credentials and identification

```bash
cp .env.example .env
```

- `SEC_USER_AGENT`: your name and a contact email, e.g. `Jane Doe jane@example.com`. The SEC requires it and blocks clients that omit it. Redline refuses to start an EDGAR download without it. Stay at or under 10 requests per second (`SEC_MAX_RPS`).
- Teacher LLM: sign in with `ant auth login` (a browser sign-in to your Claude Console account, no key stored in files), or set `ANTHROPIC_API_KEY` in `.env`. If Claude Code warns that its own `/login` is expiring, run `/login` there first, so the session doesn't switch to the Console sign-in and bill your Console organization for the conversation.

## 2. Filings from EDGAR

```bash
.venv/bin/redline ingest-edgar --start 2015 --end 2024 --forms 10-K 10-Q
```

This downloads the quarterly master indexes and then each filing, idempotently (a rerun skips files already on disk), into `data/raw/`, and writes `data/lake/edgar_downloads.parquet`. Pass `--ciks` to start with a few hundred firms; the full universe is around 200k filings and takes many hours at 10 requests per second.

Then build `filings_index` with the **acceptance timestamp**, not the filing date. It's in each filing's header (`<ACCEPTANCE-DATETIME>`); `ingest/edgar.py::parse_acceptance_datetime` extracts it. Required columns:

| column | type | note |
|---|---|---|
| `cik` | int | |
| `accession` | str | unique |
| `form` | str | `10-K` or `10-Q` (amendments are excluded by default) |
| `fiscal_year` | int | from the period of report |
| `period_end` | datetime | |
| `accepted_at` | datetime | Eastern time; after 16:00 means the filing is effective the next trading day |
| `path` | str | the local HTML file |

Write it with `Lake(settings.lake).write("filings_index", df)`.

## 3. Returns and identity (CRSP via WRDS)

Export from WRDS:
- `crsp.dsf`: `permno, date, ret, prc, shrout`
- `crsp.dsedelist`: `permno, dlstdt, dlret`
- `crsp.ccmxpf_lnkhist`, or the CIK link in `crsp.stocknames`: `cik, permno, linkdt, linkenddt`, plus ticker and name

Map them to the lake:

| lake table | columns | how |
|---|---|---|
| `market/daily_returns` | `permno, date, ret, mcap, dlret` | `reference/market.py::load_crsp_daily` expects `PERMNO, date, RET, DLRET, PRC, SHROUT` and computes `mcap = abs(PRC) * SHROUT / 1000`; merge `dsedelist` onto `dsf` by permno and date first so `DLRET` lands on the delisting date |
| `reference/entity_map` | `cik, permno, ticker, name, valid_from, valid_to` | one row per link range; open-ended ranges get a far-future `valid_to` |
| `reference/firms` | `cik, permno, ticker, name, sector, fye_month, book_to_market, delisted_on` | sector from SIC; B/M from Compustat (`ceq`) if you have it, otherwise leave it NaN and drop it from `CONTROLS` |

Do **not** drop delisted firms. Survivorship bias is one of the plan's named pitfalls, and `examples/data/queries.sql` query 4 checks for it.

No WRDS access? A free proxy (for example a vendor's adjusted closes) lets the pipeline run, but you lose delisting returns. Say so wherever you report results.

## 4. Factors (Ken French data library)

Download the daily *Fama/French 5 Factors (2x3)* and *Momentum Factor* CSVs. `reference/market.py::parse_french_csv` reads them (the values are in percent). Join on date and write `market/factors_daily` with `date, mkt_rf, smb, hml, rmw, cma, umd, rf`.

## 5. Gold set (hand labels)

The classifier is only as credible as its evaluation set.

```bash
.venv/bin/redline run --source edgar --teacher claude --steps parse diff classify
```

The export stratifies by the model's predicted class, so it needs one classify pass first. Those teacher labels are cached and reused by the full run; the classifier evaluation is skipped (with a warning) until the gold set exists.

```bash
.venv/bin/redline gold export --n 500
```

Label `eval/gold/to_label.csv` by following [eval/labeling_guidelines.md](../eval/labeling_guidelines.md), save it as `eval/gold/labeled.csv`, then:

```bash
.venv/bin/redline gold import
```

That validates and freezes `eval/gold/gold.parquet`. Have a second person (or yourself a week later, blind) label 150 of the rows to report Cohen's kappa. Never edit the gold set after you have looked at model results; if it must change, version it and say so.

## 6. Run

```bash
.venv/bin/redline run --source edgar --teacher claude --steps parse diff classify features research score monitor report
```

`ingest` is skipped for the EDGAR source because steps 2–4 fill the lake. Expect the classify step to cost roughly $6 per 1,000 paragraphs sent to the teacher at list price; with routing that is about 10% of changed paragraphs. The label cache means you pay for each paragraph once.

## 7. What to expect, and how to report it

- Real filings are noisier than the synthetic ones: expect lower macro-F1, lower kappa, and a weaker (possibly absent) signal. *Lazy Prices* reports its effect mostly in small and illiquid stocks, so costs matter.
- Report the ablation as it comes out. "Change type adds nothing beyond similarity once costs are included" is a legitimate, interview-worthy finding.
- Rerun `redline tailor` afterwards: once `reports/metrics.json` says `"source": "edgar"`, the `[synthetic: …]` markers disappear.

## Known gaps

- There is no one-command EDGAR → `filings_index` builder yet; step 2's table is a short script you write against `parse_master_index` and `parse_acceptance_datetime`.
- The S3 sync for cloud runs is not implemented (see [architecture.md](architecture.md#known-gaps)).
