# Data examples

For data analyst, data scientist, analytics engineer, data engineer and quant researcher roles. Guide: [docs/roles/data.md](../../docs/roles/data.md).

| File | Shows | Use it in an interview to… |
|---|---|---|
| [queries.sql](queries.sql) | Six analyses over the lake: change mix, latest-filing pattern, point-in-time check, survivorship, data-quality checks, quintile readout | walk through a query line by line and defend its grain and joins |
| [data_model.md](data_model.md) | Tables, grain, keys, slowly changing identity, point-in-time design | answer "how did you model this?" and "how do you know there's no lookahead?" |
| [decision_memo.md](decision_memo.md) | An experiment readout written for a decision-maker, including the negative result | show you can turn an analysis into a recommendation, and say no |

Run the SQL yourself after `redline run`:

```bash
.venv/bin/redline sql @examples/data/queries.sql
```
