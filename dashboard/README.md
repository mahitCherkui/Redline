# Dashboard

Streamlit app over the lake (read-only).

```bash
.venv/bin/pip install -e ".[dashboard]"
```

```bash
.venv/bin/streamlit run dashboard/app.py
```

Run `redline run` first. Tabs:

- **Company:** pick a ticker to see its change score by filing, its change mix, the out-of-sample model score, and each changed paragraph as a side-by-side redline colored by change type and severity.
- **Paper portfolio:** the latest rebalance from the append-only ledger, long and short books, and sector exposure (close to zero by construction).

In Docker: `docker compose up dashboard` (port 8501), sharing the pipeline's data volume.
