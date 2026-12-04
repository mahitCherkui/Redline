# Redline for data roles

Data roles get hired on whether their numbers can be trusted and whether they turn numbers into decisions. Lead with **SQL, data modeling, pipelines, experimentation and decision-making**. The LLM is a source of labels you analyze, not the headline.

Generate your pack: `redline tailor --role <id> --level <junior|mid|senior|staff>`.

## Which role, which emphasis

| Role (`--role`) | Lead with | Prove it with | Cut or shorten |
|---|---|---|---|
| Data analyst (`data-analyst`) | SQL over the lake; event study; the decision memo | [queries.sql](../../examples/data/queries.sql), event-study table, [decision_memo.md](../../examples/data/decision_memo.md) | LoRA, optimizer math, Kubernetes |
| Data scientist (`data-scientist`) | The ablation as a controlled experiment; leakage and multiple-testing controls | Ablation table, purged walk-forward, Deflated Sharpe | Docker, Redis, rate limiting |
| Analytics engineer (`analytics-engineer`) | Grain, keys and contracts; tests on every table; idempotent loads | [data_model.md](../../examples/data/data_model.md), `infra/sql/schema.sql`, pandera schemas | Model training internals |
| Data engineer (`data-engineer`) | Async ingestion under rate limits; parsing; partitioned lake; incremental DAG | `ingest/edgar.py`, `storage.py`, `pipeline/flows.py` fingerprints | Factor regressions |
| Quant researcher (`quant-researcher`) | Factor attribution, Fama-MacBeth, costs, robustness, DSR | `research/`, `portfolio/optimizer.py` | API plumbing |

## How seniority changes the story

| Level | What the reader is checking | How to frame Redline | Example bullet shape |
|---|---|---|---|
| Junior | Can you write correct SQL and code, and explain it? | One component, end to end, with tests. Show a query you can defend line by line. | "Wrote SQL analyses over a 3,510-filing lake to measure…" |
| Mid | Can you own an analysis or pipeline from question to answer? | Ownership + one deliberate trade-off with the number that decided it. | "Built data-quality gates on every stage; 0 open issues on the latest run" |
| Senior | Do your conclusions survive scrutiny, and do people act on them? | Lead with rigor and decisions: leakage controls, the negative result you reported, the recommendation. | "Reported every arm as measured and based the ship decision on net-of-cost results" |
| Staff | Can you set how a team measures and decides? | The project as a measurement standard: data contracts, the ablation template, the DSR policy, what you would not let ship. | "Defined the data contracts and evaluation protocol other analyses build on" |

## Discipline-specific talking points

**SQL.** Every lake table is a DuckDB view (`redline sql`). The queries in [examples/data/queries.sql](../../examples/data/queries.sql) cover: change mix by year (grouping and joins at the right grain), the latest-filing pattern with a CTE, a point-in-time violation check, survivorship coverage, data-quality checks as SQL, and a descriptive quintile readout with window functions.

**Data modeling.** Grain is explicit: one row per filing, one row per (filing, changed paragraph), one row per (paragraph, model version) for labels, one row per (month, firm) for scores. Identity is a slowly changing dimension (CIK→PERMNO with validity ranges). See [data_model.md](../../examples/data/data_model.md).

**Pipelines.** Each step is idempotent and fingerprinted on its config, its inputs and the code version, so reruns skip completed work and a code change re-runs exactly what it affects. Validation runs before every write.

**Experimentation.** The ablation is a three-arm experiment with a fixed protocol: similarity only vs similarity + LLM vs LLM only, same walk-forward splits, same cost model, same evaluation. The Deflated Sharpe counts every arm and robustness cut as a trial. Treat it like an A/B readout: hypothesis first, pre-registered metric (net alpha), then guardrails (turnover, drawdown, subperiod stability).

**Decision-making.** [decision_memo.md](../../examples/data/decision_memo.md) is the deliverable a stakeholder reads: what we tested, what we found (including what didn't work), what we recommend, what would change our mind.

## Questions you should be able to answer

1. What is the grain of `changes`, and why do deletions keep the prior text?
2. Show me the query that proves there is no lookahead.
3. The combined model underperformed the simpler one. What did you recommend and why?
4. How many variants did you try, and how did that change your confidence?
5. If the result only holds in the second half of the sample, what do you do?
