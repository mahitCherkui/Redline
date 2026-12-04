# Model card: Redline change-type student

| | |
|---|---|
| Model | `student-tfidf-lr:C8.0:f53f8b66` (TF-IDF word + char n-grams → multinomial logistic regression; Ridge severity head; temperature T = 1.11) |
| Version source | `data/models/registry.json`, stage `production` |
| Owner | you |
| Taxonomy / prompt | v1 / p1 (frozen) |
| Code | `src/redline/classify/student.py`; GPU alternative in `classify/hf_student.py` |

## Intended use

Label paragraphs that changed year over year in SEC 10-K and 10-Q filings (Items 1A, 3, 7) into one of eight change types with a 1–5 severity, as input to (a) research features and (b) an analyst search tool. Paragraphs below 0.70 confidence are routed to the LLM teacher.

**Out of scope:** other filing types (8-K, proxy), other sections, non-English filings, and any use as a sole basis for trading or credit decisions.

## Training data

2,697 changed paragraphs labeled by the teacher (simulated in the demo; Claude `claude-opus-5-5` with structured outputs on real data). The 500-paragraph gold set is excluded by content hash, which the pipeline asserts.

## Evaluation (gold set, n = 500; synthetic run)

| Metric | Value |
|---|---|
| Macro-F1 / accuracy | 0.946 / 0.962 |
| Routed system macro-F1 | 0.967 (11.2% to teacher) |
| Severity MAE | 0.12 |
| ECE (after T) | 0.093 (worse than before scaling; see the [eval readout](eval_readout.md)) |
| Weakest classes | `removed_risk` F1 0.79, `boilerplate_update` F1 0.84 |
| Throughput | ~7,400 paragraphs/s, one CPU process |

## Limitations and risks

- **Synthetic numbers.** Real filings have longer, more varied language; expect lower scores. Re-evaluate on a hand-labeled gold set before relying on it.
- **Bag-of-n-grams.** Negation and scope are captured only through n-grams ("no longer expect"); a transformer student handles them better.
- **Drift.** Disclosure language shifts (new regulation, new risk vocabulary such as generative AI). Monitoring tracks class-mix PSI and mean confidence each run.
- **Teacher bias** propagates. If the teacher systematically mislabels a class, the student learns it; only gold-set evaluation catches it.

## Monitoring and rollback

| Signal | Current | Alert at |
|---|---|---|
| Class-mix PSI (recent year vs earlier) | 0.055 | warn > 0.10, page > 0.25 |
| Mean confidence, recent vs training | 0.91 vs 0.88 | drop > 0.05 |
| Missing filings | 0 | > 0 |
| Data-quality issues | 0 | > 0 |

Rollback: set production in the registry to the previous version and rerun from `classify`. Teacher labels are cached by (paragraph hash, model version), so a rollback reruns only the student pass, which takes seconds, and costs nothing in LLM calls.
