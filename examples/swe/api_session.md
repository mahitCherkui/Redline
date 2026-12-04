# API session (recorded)

Real requests against `redline serve` on the synthetic run, captured with curl. Long responses are trimmed where marked `…`. For this capture the server ran with a deliberately tight limit (`REDLINE_RATE_LIMIT_RPS=2 REDLINE_RATE_LIMIT_BURST=5`) so the 429 behavior shows up.

```bash
REDLINE_RATE_LIMIT_RPS=2 REDLINE_RATE_LIMIT_BURST=5 redline serve --port 8765
```

```bash
B=http://127.0.0.1:8765; K="X-API-Key: dev-key"
```

## Health (no key needed)

```console
$ curl -s $B/health
{"status":"ok","version":"0.1.0","data_ready":true}
```

## Authentication

```console
$ curl -s -w " %{http_code}\n" $B/scores
{"detail":"missing or invalid X-API-Key"} 401
```

## Latest scores (paginated)

```console
$ curl -s -H "$K" "$B/scores?limit=2"
{
  "total": 129, "limit": 2, "offset": 0,
  "items": [
    {"month": "2024-05", "permno": 10224, "cik": 1008288, "accession": "0001008288-24-000012",
     "effective_date": "2024-03-04T00:00:00.000", "score": 0.0113335383, "weight": 0.0499991698,
     "ticker": "OSA", "name": "Iron Dynamics Inc."},
    {"month": "2024-05", "permno": 10133, "cik": 1004921, "accession": "0001004921-24-000012",
     "effective_date": "2024-03-19T00:00:00.000", "score": 0.0112792645, "weight": 0.0499989321,
     "ticker": "ZCGD", "name": "Northway Labs Inc."}
  ]
}
```

Every score carries the `accession` of the filing behind it, so a number on a dashboard can be traced to the paragraphs that produced it.

## A firm's filings, newest first

```console
$ curl -s -H "$K" "$B/filings/1000074?limit=2"
{
  "total": 11, "limit": 2, "offset": 0,
  "items": [
    {"accession": "0001000074-24-000012", "cik": 1000074, "ticker": "USQI", "name": "Cedar Technologies Inc.",
     "form": "10-K", "fiscal_year": 2023, "effective_date": "2023-08-31T00:00:00.000",
     "sim_cosine": 0.9861275262, "llm_score": -8.5, "d_llm_score": 8.5,
     "n_added": 0.0, "n_deleted": 1.0, "n_edited": 1.0},
    {"accession": "0001000074-23-000011", …, "fiscal_year": 2022, "sim_cosine": 0.9779328678,
     "llm_score": -17.0, "d_llm_score": -4.4, "n_added": 4.0, "n_deleted": 0.0, "n_edited": 0.0}
  ]
}
```

## Redlined changes in one filing

```console
$ curl -s -H "$K" "$B/changes/0001000074-16-000004?limit=2"
{
  "total": 2, "limit": 2, "offset": 0,
  "items": [
    {"section": "1A", "change_type": "edited", "label": "boilerplate_update", "severity": 2,
     "confidence": 0.9360021013, "source": "student", "similarity": 0.7481223852,
     "redline": "This [-report-] {+Annual Report on Form 10-K+} contains forward-looking statements within the meaning of the Private Securities Litigation Reform Act of [-1995, which involve-] {+1995 that are subject to+} risks and uncertainties.",
     "text_hash": "5489dcc9e9e92a3ebef25baf2a13e486deea999a"},
    {"section": "1A", "change_type": "added", "label": "concentration", "severity": 2,
     "confidence": 0.8503771771, "source": "student", "similarity": 0.0,
     "redline": "{+As previously disclosed, our largest customer accounted for approximately 43% of our net revenue, and the loss of this customer would materially harm our results.+}",
     "text_hash": "a83cf2cef53cb6737ef8135fc1fd553e912bf351"}
  ]
}
```

`[-deleted-]` and `{+inserted+}` are word-level marks. `source` says whether the student or the teacher produced the label.

## Unknown filing vs a filing with no changes

```console
$ curl -s -w " %{http_code}\n" -H "$K" $B/changes/0000000000-00-000000
{"detail":"unknown filing 0000000000-00-000000"} 404
```

A filing that exists but changed nothing returns `200` with `"total": 0, "items": []`. "Nothing changed" is an answer, not an error. The integration suite tests both cases.

## Hybrid search with a label filter

```console
$ curl -s -G -H "$K" $B/search --data-urlencode "q=covenant acceleration of indebtedness" -d label=liquidity -d k=2
{
  "total": 2, "limit": 2, "offset": 0,
  "items": [
    {"accession": "0001006734-18-000006", "ticker": "HIXE", "fiscal_year": 2017, "section": "7",
     "label": "liquidity", "severity": 2,
     "text": "We may be unable to comply with the financial covenants under our credit facility, which could result in acceleration of $162 million of indebtedness.",
     "rerank_score": 0.6666666667},
    {"accession": "0001010249-15-000003", "ticker": "QIBG", "fiscal_year": 2014, "section": "1A",
     "label": "liquidity", "severity": 4,
     "text": "Furthermore, we may be unable to comply with the financial covenants under our credit facility, which could result in acceleration of $172 million of indebtedness. This could materially and adversely affect our financial condition and results of operations.",
     "rerank_score": 0.6666666667}
  ]
}
```

## Cited Q&A (extractive mode)

`llm=false` forces the extractive path; with credentials and `llm=true` (the default), Claude writes the answer from the same retrieved paragraphs, with citations. `mode` says which path answered.

```console
$ curl -s -G -H "$K" $B/ask --data-urlencode "q=Which firms disclosed going concern doubt?" -d llm=false -d fiscal_year=2023
{
  "question": "Which firms disclosed going concern doubt?",
  "mode": "extractive",
  "answer": "Top changed paragraphs for: Which firms disclosed going concern doubt?\n[1] WXV 10-K FY2023 Item 7 (liquidity, accession 0001002997-24-000012): In addition, because of recurring losses in our electric drivetrains business, there is substantial doubt about our ability to continue as a going concern within one year. …\n[2] BNY 10-K FY2023 Item 7 (liquidity, …): … substantial doubt about our ability to continue as a going concern …\n…",
  "citations": [
    {"n": 1, "accession": "0001002997-24-000012", "text_hash": "6f75460394c708fa2fdc93c47d439ff092dca281",
     "title": "WXV 10-K FY2023 Item 7 (liquidity, accession 0001002997-24-000012)"},
    …
  ]
}
```

## Paper portfolio

```console
$ curl -s -H "$K" $B/portfolio
{
  "asof": "2024-05-31",
  "decided_at_utc": "2026-12-04T20:38:30+00:00",
  "model_version": "ridge+student-tfidf-lr:C8.0:f53f8b66",
  "git_commit": "93501e8",
  "n_long": 76, "n_short": 53,
  "top_long":  [{"permno": 10168, "ticker": "MSG", "weight": 0.050001}, {"permno": 10020, "ticker": "DYT", "weight": 0.05}, …],
  "top_short": [{"permno": 10003, "ticker": "ZMVX", "weight": -0.049999}, {"permno": 10095, "ticker": "SCV", "weight": -0.049999}, …],
  "history": [{"asof": "2024-05-31", "n_long": 76, "n_short": 53}],
  "disclaimer": "Research and paper trading only. Not investment advice."
}
```

Each rebalance records the model version and git commit that produced it. The ledger refuses writes dated at or before its last entry.

## Rate limiting

```console
$ for i in $(seq 1 6); do curl -s -o /dev/null -w "%{http_code} " -H "$K" "$B/scores?limit=1"; done
200 200 200 200 429 429
$ curl -s -i -H "$K" "$B/scores?limit=1"
HTTP/1.1 429 Too Many Requests
retry-after: 1
…
{"detail":"rate limit exceeded"}
```

## Benchmark (limiter lifted)

```console
$ REDLINE_RATE_LIMIT_RPS=100000 redline serve &
$ redline bench-api --n 1000 --concurrency 10
{"requests": 1000, "ok": 1000, "concurrency": 10, "p50_ms": 14.9, "p95_ms": 41.4, "p99_ms": 182.6,
 "rps": 359.4, "status_counts": {"200": 1000}, …}
```
