# AI / ML examples

For ML engineer, applied scientist, LLM engineer and MLOps roles. Guide: [docs/roles/ai-ml.md](../../docs/roles/ai-ml.md).

| File | Shows | Use it in an interview to… |
|---|---|---|
| [eval_readout.md](eval_readout.md) | The model ladder, error analysis, a calibration result that went the wrong way, the routing curve, the ship decision | show evaluation judgment, not just a metric |
| [model_card.md](model_card.md) | Intended use, data, metrics, limitations, monitoring thresholds, rollback | show you own a model after it ships |

The numbers come from `reports/metrics.json` (classifier section) and the `eval_*` tables in the lake:

```bash
.venv/bin/redline sql "SELECT * FROM read_parquet('data/lake/eval_routing_curve.parquet') WHERE share_to_teacher BETWEEN 0.05 AND 0.2"
```
