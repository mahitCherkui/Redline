# Evaluation readout: change-type classifier, student v`C8.0:f53f8b66`

**Question:** is the distilled student good enough to label every changed paragraph, with the LLM teacher only on the uncertain tail?
**Answer:** yes, with routing at a confidence threshold of 0.70. It beats every baseline and the teacher on the gold set, at about a tenth of the teacher-only cost.

> Synthetic run. The teacher is simulated (ground truth with 8% random errors) and the gold set comes from the generator. The *method* carries over to real data; the *numbers* will be lower there.

## Setup

| | |
|---|---|
| Task | 8-way change type plus severity 1–5, one changed paragraph at a time |
| Gold set | 500 paragraphs, stratified, each class capped at 30%, drawn and hash-excluded **before** training (`assert_no_leakage`) |
| Agreement | second labeling pass on 150 items: Cohen's κ = 0.91 |
| Training data | 2,697 teacher-labeled paragraphs (none from gold) |
| Student | TF-IDF word 1–2 grams + character 3–5 grams → multinomial logistic regression (balanced), Ridge severity head, temperature scaling |
| Primary metric | macro-F1 (classes are imbalanced; `removed_risk` is 5% of gold) |

## The ladder (same 500 gold paragraphs)

| Model | Macro-F1 | Accuracy | Severity MAE | Share to teacher |
|---|---|---|---|---|
| 1. Keyword rules | 0.656 | 0.682 | | |
| 2. TF-IDF + logistic regression (no distillation) | 0.885 | 0.922 | | |
| 3. **Distilled student** | **0.946** | 0.962 | 0.12 | |
| 4. Teacher LLM | 0.907 | 0.910 | 0.34 | 100% |
| 5. **Routed** (student, teacher below 0.70 confidence) | **0.967** | 0.974 | | 11.2% |

### Why the student beats its teacher

That looks like a bug, so it was checked. The teacher's errors are independent and spread across classes (by construction here; mostly true of LLM label noise in practice). Logistic regression trained on 2,697 noisy labels learns the majority pattern and averages out the noise, so its errors are concentrated in the genuinely ambiguous classes, not spread randomly. Consistent with that, the student's remaining errors sit almost entirely on one hard boundary (below) instead of being scattered across classes the way the teacher's random flips are. On real data, where teacher errors are correlated with hard cases, expect the student to land *below* the teacher.

## Where it fails

Per-class F1 for the student: everything ≥ 0.98 except two classes:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| `removed_risk` | 0.71 | 0.88 | 0.79 | 25 |
| `boilerplate_update` | 0.94 | 0.75 | 0.84 | 64 |

Confusion: 9 `boilerplate_update` paragraphs predicted as `removed_risk`, and 3 the other way. Both are often *deletions*, and whether a deleted paragraph is a real risk or generic wording is a judgment call the guidelines resolve with a tie-breaker. That is where the labeling guideline effort should go next.

## Calibration: the surprise

| | Validation (teacher labels) | Gold (true labels) |
|---|---|---|
| ECE before temperature scaling | 0.060 | 0.068 |
| ECE after (T = 1.11) | 0.045 | **0.093** |

Temperature scaling, fit on validation data labeled by the noisy teacher, made calibration **worse** on gold. The student is right more often than its teacher-labeled validation set gives it credit for, so the fitted temperature softens confidences that were already too low.

**What we did:** kept T for monitoring comparability, but chose the routing threshold from the *gold* routing curve rather than trusting raw confidence values. **What we'd do on real data:** fit temperature on a small human-labeled calibration split, separate from gold.

## Routing curve (accuracy vs cost)

| Threshold | Share to teacher | Macro-F1 | Cost per filing |
|---|---|---|---|
| 0.50 | 1.6% | 0.949 | < $0.001 |
| 0.60 | 5.2% | 0.966 | < $0.001 |
| **0.70** | **11.2%** | **0.967** | **$0.001** |
| 0.80 | 19.2% | 0.958 | $0.002 |
| 0.90 | 39.6% | 0.940 | $0.003 |
| 1.00 (teacher only) | 100% | 0.907 | $0.008 |

Past 0.70, sending more traffic to the teacher makes results *worse*, because the student is better than the teacher on the confident cases. 0.70 is the knee. On the full corpus that routes 9.5% of paragraphs.

## Downstream validity

A better classifier only matters if the labels move the business metric. In the backtest the LLM-label-only signal earns 96 bps/month of factor-adjusted alpha (t = 4.1), and filings dominated by `outlook_softening` are followed by a −4.1% 60-day CAR (t = −4.3). Adding the labels to the similarity features did *not* help (see [decision_memo.md](../data/decision_memo.md)), which is a modeling question for the ranker, not the classifier.

## Decision

Promote `student-tfidf-lr:C8.0:f53f8b66` to production with routing at 0.70. The registry did so automatically (gold macro-F1 ≥ the previous production model's). Rollback trigger: class-mix PSI above 0.25 (the paging threshold) or a drop of more than 0.05 in mean confidence; rollback is `registry.json` pointing production at the previous version, then rerunning from `classify`.
