# Redline for AI and ML roles

ML roles get hired on whether models are **developed, evaluated, deployed and monitored** with discipline. Lead with the classifier: the model ladder on a held-out gold set, distillation from an LLM teacher, calibration and routing, the registry and drift monitoring. The backtest is the downstream business metric that proves the labels matter.

Generate your pack: `redline tailor --role <id> --level <junior|mid|senior|staff>`.

## Which role, which emphasis

| Role (`--role`) | Lead with | Prove it with | Cut or shorten |
|---|---|---|---|
| ML engineer (`ml-engineer`) | Distillation + confidence routing; registry; drift monitoring; serving latency | Ladder table, routing curve, `pipeline/tracking.py`, `pipeline/monitoring.py`, `bench-api` | Fama-MacBeth details |
| Applied scientist (`applied-scientist`) | Gold-set design, agreement, error analysis, calibration; downstream validity | [eval_readout.md](../../examples/ml/eval_readout.md), labeling guidelines, per-class tables | Terraform, rate limiting |
| AI / LLM engineer (`llm-engineer`) | Structured outputs, prompt versioning, caching, cost routing, cited RAG | `classify/teacher.py`, `classify/cache.py`, `search/`, `/ask` | Factor math |
| MLOps (`mlops-engineer`) | Orchestration, tracking, registry, CI/CD, containers, monitoring | `.github/workflows/`, `infra/`, `pipeline/` | Model internals |

## How seniority changes the story

| Level | What the reader is checking | How to frame Redline |
|---|---|---|
| Junior | Can you train and evaluate a model correctly? | The student classifier and its evaluation: train/val split, leakage guard, macro-F1 vs accuracy, why the confusion matrix matters. |
| Mid | Can you own a model in production? | Distill → calibrate → route → register → monitor, with the threshold you chose and the curve that justifies it. |
| Senior | Do you make the right modeling calls and know when not to ship? | Decisions with evidence: linear over GBM after the challenger failed out of sample; temperature scaling made gold-set ECE *worse* (fit on noisy teacher labels) so routing thresholds are chosen on the gold curve, not on raw confidence. |
| Staff | Can you design how a team builds and evaluates models? | The evaluation harness as a standard (frozen gold, ladder, leakage assert, every variant logged), the cost model for LLM vs student, and the roadmap (self-hosted student, streaming). |

## Model development, evaluation, deployment, monitoring

**Development.** Teacher: Claude with a Pydantic schema for structured output, a versioned few-shot prompt and a one-sentence rationale (`classify/teacher.py`). Student: TF-IDF word + char n-grams into multinomial logistic regression with a severity head (`classify/student.py`); the transformer path (DeBERTa-v3, or a 7–8B model with LoRA/QLoRA via PEFT) is `classify/hf_student.py` with the same interface.

**Evaluation.** A 500-paragraph gold set held out by hash before any training; a second labeling pass for Cohen's kappa; a ladder from keyword rules to the teacher; per-class precision/recall, confusion matrix, severity MAE, ECE. On the synthetic run the student (0.95 macro-F1) beats its noisy teacher (0.91). That is expected when the student averages over independent teacher errors, and worth explaining in an interview rather than hiding.

**Deployment.** Confidence routing sends the uncertain tail (about 10%) to the teacher; every result is cached by (paragraph hash, model version). The student is versioned in a registry and promoted only if it matches or beats production on gold. The API serves labels and redlines with p95 around 40 ms locally.

**Monitoring.** Population stability index on the predicted class mix (recent year vs earlier), mean-confidence drop, missing filings and data-validation failures, each a logged alert and optionally a webhook page (`pipeline/monitoring.py`).

## Questions you should be able to answer

1. Why distill rather than call the LLM for everything? Show the routing curve.
2. Your student beats the teacher on gold. Bug or expected?
3. Temperature scaling made ECE worse on gold. Why, and what did you do about it?
4. How do you know no gold paragraph leaked into training?
5. What would trigger a rollback of the student, and how fast?
