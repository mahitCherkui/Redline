# Sample run

`report.md` and `metrics.json` from a full default run (`redline run --force`: 300 synthetic firms, FY2012–2023, simulated teacher, about 25 seconds on a laptop). They let a reader see the output without installing anything, and they are what `redline tailor` reads.

**Synthetic universe with a planted effect.** These numbers show that the pipeline works; they are not findings about markets.

Regenerate them:

```bash
.venv/bin/redline run --force && cp reports/report.md reports/metrics.json examples/sample-run/
```
