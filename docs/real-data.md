# Running Redline on real data

The default run is synthetic. A real run needs four inputs:

| Input | Source | Cost |
|---|---|---|
| 10-K filings | SEC EDGAR | free |
| Daily stock returns and identity | **CRSP via WRDS** (best), or **free prices** (a documented proxy) | WRDS through a university; free otherwise |
| Factor returns | Ken French data library | free |
| Labels for training | Claude (the teacher LLM) | roughly $5–30 for a few hundred firms |

Then `redline load-real` turns them into the tables the pipeline reads, and `redline run --source edgar` does the rest.

## 1. Credentials

```bash
cp .env.example .env
```

- `SEC_USER_AGENT`: your name and a contact email, e.g. `Jane Doe jane@example.com`. The SEC requires it; Redline refuses to download without it and stays at or under 10 requests per second.
- Claude: sign in with `ant auth login` (browser sign-in, no key in files), or set `ANTHROPIC_API_KEY` in `.env`. If Claude Code warns that its own `/login` is expiring, run `/login` there first, so the session doesn't switch to the Console sign-in and bill your Console organization for the conversation.

## 2. Filings from EDGAR

```bash
.venv/bin/redline ingest-edgar --start 2013 --end 2024 --forms 10-K --ciks 320193 789019 1018724
```

This downloads the quarterly indexes, then each filing's full `.txt` submission into `data/lake/raw/`, and records them in `data/lake/edgar_downloads.parquet`. Reruns skip files already on disk and add to the list, so you can grow the sample in batches. Start with a few hundred firms (look up CIKs at https://www.sec.gov/cgi-bin/browse-edgar); the whole of EDGAR is far too many for a first run.

## 3a. Returns: CRSP via WRDS (preferred)

Export three CSVs from WRDS:

| File | WRDS table | Columns |
|---|---|---|
| `dsf.csv` | `crsp.dsf` | `PERMNO, date, RET, PRC, SHROUT` |
| `dsedelist.csv` | `crsp.dsedelist` | `PERMNO, DLSTDT, DLRET` |
| `link.csv` | CIK–PERMNO link | `cik, permno, linkdt, linkenddt` (+ optional `ticker`, `comnam`) |

For the link, join `crsp.ccmxpf_lnkhist` (gvkey→permno, with `linkdt`/`linkenddt`) to `comp.company` (gvkey→cik). An open-ended `linkenddt` (`E` or blank) means still valid. Restrict all three exports to your firms and date range to keep them small.

Delisted firms stay in, with their delisting return placed on their last trading day. That is how survivorship bias is avoided.

## 3b. Returns: free prices (until WRDS comes through)

You need two files:

- **SEC's ticker list:** download https://www.sec.gov/files/company_tickers.json (same User-Agent rule as EDGAR).
- **Daily prices:** a CSV with `date, ticker, adj_close` and one of `volume`, `shares_outstanding` or `mcap`. One way, with the `yfinance` package:

  ```python
  import yfinance as yf
  tickers = ["AAPL", "MSFT", "AMZN"]  # the firms you downloaded filings for
  df = yf.download(tickers, start="2013-01-01", auto_adjust=False, group_by="column")
  long = df[["Adj Close", "Volume"]].stack(level=1).reset_index()
  long.columns = ["date", "ticker", "adj_close", "volume"]
  long.to_csv("prices.csv", index=False)
  ```

**What you give up in free mode, stated in every report and role pack it produces:**
- **No delisting returns.** Bankruptcies and buyouts lose their final return.
- **Current tickers only.** Firms that were delisted or renamed have no price series and drop out, which is survivorship bias that likely flatters the results.
- **Size may be a dollar-volume proxy.** That happens unless you supply shares or market cap.
- **The PERMNO column holds the CIK.** There's no CRSP identifier in this mode.

Treat these results as a dry run of the real thing, and switch to CRSP before quoting numbers.

## 4. Factors (Ken French data library)

From https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html download the **daily** versions of:
- *Fama/French 5 Factors (2x3)*
- *Momentum Factor (Mom)*

The `.zip` files work as downloaded.

## 5. Load everything

With CRSP:

```bash
.venv/bin/redline load-real --ff5 F-F_Research_Data_5_Factors_2x3_daily_CSV.zip --mom F-F_Momentum_Factor_daily_CSV.zip --crsp-dsf dsf.csv --crsp-delist dsedelist.csv --crsp-link link.csv
```

With free prices:

```bash
.venv/bin/redline load-real --ff5 F-F_Research_Data_5_Factors_2x3_daily_CSV.zip --mom F-F_Momentum_Factor_daily_CSV.zip --prices prices.csv --tickers company_tickers.json
```

The command:
- Reads each submission's SEC header for the **acceptance timestamp** (the point-in-time key), form, period, company name, SIC code and fiscal-year end.
- Saves the main 10-K document (not the exhibits) as HTML.
- Assigns fiscal years. Years ending in January–May count as the prior year (the Compustat convention).
- Drops amendments, and keeps the first filing per firm and fiscal year.
- Writes `filings_index`, `entity_map`, `firms` (sector from SIC), `daily_returns` and `factors_daily`.
- Prints coverage: how many filings link to a return series. Under 50% usually means the link table or ticker file doesn't match your firms.

Book-to-market needs Compustat, so it is left out. Research drops that control and the report says so.

## 6. First classify pass, then the gold set

```bash
.venv/bin/redline run --source edgar --teacher claude --steps ingest parse diff classify
```

The classifier evaluation is skipped (with a warning) until a gold set exists. Teacher labels are cached, so this pass is not wasted.

```bash
.venv/bin/redline gold export --n 500
```

Label `eval/gold/to_label.csv` following [eval/labeling_guidelines.md](../eval/labeling_guidelines.md), save it as `eval/gold/labeled.csv`, then:

```bash
.venv/bin/redline gold import
```

Have a second person (or yourself a week later, blind) label 150 of the rows for Cohen's kappa. Never edit the gold set after you've seen model results.

## 7. Full run

```bash
.venv/bin/redline run --source edgar --teacher claude --force
```

Results land in `reports/report.md` and `reports/metrics.json`. Teacher cost is roughly $6 per 1,000 paragraphs sent to Claude at list price. With routing that is about 10% of changed paragraphs, and each paragraph is paid for once.

## 8. What to expect

- Real filings are noisier than the synthetic ones: expect lower classifier scores and a weaker, possibly absent, signal. *Lazy Prices* finds its effect mostly in small, illiquid stocks, so costs matter.
- Report the ablation as it comes out. "Change type adds nothing beyond similarity after costs" is a legitimate finding.
- Real-HTML parsing varies by filer. After `load-real` and the parse step, check `pipeline.data_quality_issues` in `reports/metrics.json` for filings that produced no sections, and spot-check a few with `redline sql "SELECT section, COUNT(*) FROM paragraphs GROUP BY 1"`.

## Known gaps

- Pre-2001 filings are plain text; they are converted to paragraphs, but section detection is less reliable on them.
- The S3 sync for cloud runs is not implemented (see [architecture.md](architecture.md#known-gaps)).
