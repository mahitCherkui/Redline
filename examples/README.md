# Examples

Worked material for each discipline, built from a real (synthetic-data) run of the pipeline. Every number in these files can be traced to `examples/sample-run/metrics.json` or reproduced with the commands shown.

| Folder | For | Contents |
|---|---|---|
| [data/](data/) | data analyst, data scientist, analytics engineer, data engineer, quant researcher | SQL queries, data model, decision memo |
| [ml/](ml/) | ML engineer, applied scientist, LLM engineer, MLOps | evaluation readout, model card |
| [swe/](swe/) | backend, platform/SRE, full-stack | design doc, runbook, recorded API session |
| [role-packs/](role-packs/) | all 12 roles | 14 curated role × level packs (resume bullets, demo script, interview prep) |
| [sample-run/](sample-run/) | everyone | the full `report.md` and `metrics.json` from the default run |

## The same project, three stories

| | Data | AI / ML | Software |
|---|---|---|---|
| The headline | "Does the type of disclosure change predict returns beyond text similarity?" | "A distilled classifier that beats its LLM teacher at a tenth of the cost" | "A typed, tested, rate-limited service over a daily batch pipeline" |
| The proof | ablation table, event study, decision memo | model ladder on a hash-excluded gold set, routing curve | integration tests, latency benchmark, design doc |
| The hard question | "Your combined model lost to the baseline. What did you recommend?" | "Temperature scaling made calibration worse. Why?" | "What happens if the pipeline dies halfway through?" |
| Junior → staff | correct SQL → owns the analysis → decides with rigor → sets the measurement standard | trains correctly → owns a model → knows when not to ship → designs the eval harness | ships a tested feature → owns the service → designs for failure → sets direction across systems |
