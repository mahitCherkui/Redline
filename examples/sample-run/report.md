# Redline results report

> **Synthetic universe.** These numbers come from generated filings with a *planted* effect. They show the machinery works end to end; they are not evidence about real markets and must not go on a resume as results. Re-run on EDGAR + CRSP for real numbers.

## Scale

- Filings: 3510 across 300 firms, fiscal years 2012-2023
- Filing pairs diffed: 3210; changed paragraphs: 4637 (263 flagged as cross-firm boilerplate)
- Paragraphs classified: 3197

## Classifier (held-out gold set)

| model | macro_f1 | accuracy | severity_mae | share_to_teacher |
|---|---|---|---|---|
| 1_keyword_rules | 0.656 | 0.682 |  |  |
| 2_embeddings_logreg | 0.885 | 0.922 |  |  |
| 3_student_distilled | 0.946 | 0.962 | 0.118 |  |
| 4_teacher_llm | 0.907 | 0.910 | 0.338 |  |
| 5_routed@0.7 | 0.967 | 0.974 |  | 0.112 |

- Gold set: 500 paragraphs; Cohen's kappa (second pass, n=150): 0.908
- Student ECE on gold: 0.068 before temperature scaling, 0.093 after (T=1.11)
- Student throughput: 7383.1 paragraphs/s on CPU; 9.5% routed to the teacher
- Estimated teacher cost per filing: $0.0008 routed vs $0.0082 teacher-only (claude-opus-5-5 list price, ~6.00 USD per 1k paragraphs)

### Per-class (student)

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| new_risk | 0.974 | 1.000 | 0.987 | 74 |
| removed_risk | 0.710 | 0.880 | 0.786 | 25 |
| litigation | 0.986 | 1.000 | 0.993 | 70 |
| outlook_softening | 0.957 | 1.000 | 0.978 | 66 |
| concentration | 0.986 | 1.000 | 0.993 | 73 |
| liquidity | 1.000 | 1.000 | 1.000 | 65 |
| accounting | 1.000 | 1.000 | 1.000 | 63 |
| boilerplate_update | 0.941 | 0.750 | 0.835 | 64 |

### Routing curve (accuracy vs cost)

| threshold | share_to_teacher | macro_f1 | accuracy | cost_per_filing_usd |
|---|---|---|---|---|
| 0.000 | 0.000 | 0.946 | 0.962 | 0.000 |
| 0.050 | 0.000 | 0.946 | 0.962 | 0.000 |
| 0.100 | 0.000 | 0.946 | 0.962 | 0.000 |
| 0.150 | 0.000 | 0.946 | 0.962 | 0.000 |
| 0.200 | 0.000 | 0.946 | 0.962 | 0.000 |
| 0.250 | 0.000 | 0.946 | 0.962 | 0.000 |
| 0.300 | 0.000 | 0.946 | 0.962 | 0.000 |
| 0.350 | 0.000 | 0.946 | 0.962 | 0.000 |
| 0.400 | 0.000 | 0.946 | 0.962 | 0.000 |
| 0.450 | 0.008 | 0.946 | 0.962 | 0.000 |
| 0.500 | 0.016 | 0.949 | 0.964 | 0.000 |
| 0.550 | 0.030 | 0.962 | 0.974 | 0.000 |
| 0.600 | 0.052 | 0.966 | 0.976 | 0.000 |
| 0.650 | 0.070 | 0.965 | 0.974 | 0.001 |
| 0.700 | 0.112 | 0.967 | 0.974 | 0.001 |
| 0.750 | 0.150 | 0.963 | 0.970 | 0.001 |
| 0.800 | 0.192 | 0.958 | 0.966 | 0.002 |
| 0.850 | 0.272 | 0.951 | 0.958 | 0.002 |
| 0.900 | 0.396 | 0.940 | 0.950 | 0.003 |
| 0.950 | 0.636 | 0.920 | 0.928 | 0.005 |
| 1.000 | 1.000 | 0.907 | 0.910 | 0.008 |

## Signal and portfolio

### Ablation (headline)

| variant | months | ls_mean_bps | alpha_bps | alpha_t | alpha_net_bps | alpha_net_t | sharpe_gross | sharpe_net | vw_sharpe_gross | max_drawdown_net | turnover | mean_ic | ic_t |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| similarity_only | 101 | 100.739 | 106.994 | 2.688 | 69.725 | 1.757 | 0.741 | 0.475 | 0.172 | -0.332 | 0.760 | 0.041 | 2.698 |
| similarity_plus_llm | 101 | 67.335 | 64.216 | 1.973 | 24.934 | 0.762 | 0.599 | 0.257 | 0.339 | -0.226 | 0.805 | 0.029 | 2.694 |
| llm_only | 101 | 93.500 | 96.339 | 4.086 | 57.873 | 2.448 | 0.890 | 0.530 | 0.721 | -0.221 | 0.792 | 0.032 | 3.585 |
| similarity_plus_llm_gbm | 101 | -9.204 | -0.002 | -0.000 | -42.095 | -1.102 | -0.077 | -0.416 | -0.109 | -0.584 | 0.883 | -0.008 | -0.569 |

- **Alpha added by LLM features over the similarity baseline:** -42.8 bps/month (FF5+UMD); spanning-test increment -2.0 bps/month, t = -0.09

### Pre-specified single signals (no fitting)

| variant | months | ls_mean_bps | alpha_bps | alpha_t | alpha_net_bps | alpha_net_t | sharpe_gross | sharpe_net | vw_sharpe_gross | max_drawdown_net | turnover | mean_ic | ic_t |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| simple_sim_cosine | 133 | 95.492 | 106.682 | 2.892 | 70.322 | 1.906 | 0.738 | 0.454 | 0.230 | -0.336 | 0.760 | 0.038 | 3.071 |
| simple_llm_score | 133 | 79.617 | 82.656 | 3.105 | 46.830 | 1.754 | 0.647 | 0.352 | 0.295 | -0.198 | 0.756 | 0.039 | 3.876 |

### Factor- and sector-neutral optimized portfolio (net of costs)

Sharpe -0.13, max drawdown -10.2%, turnover 0.42/month, gross alpha 6.5 bps (t = 0.66)

- Deflated Sharpe Ratio: 0.299 probability of skill after 9 variants

### IC decay

| horizon_months | mean_ic | t_nw |
|---|---|---|
| 1 | 0.029 | 2.592 |
| 2 | 0.047 | 3.116 |
| 3 | 0.061 | 4.004 |
| 6 | 0.034 | 2.655 |
| 12 | 0.042 | 2.145 |

### Fama-MacBeth (rank-normalized regressors)

| regressor | coef | t_nw | months |
|---|---|---|---|
| const | 0.0040 | 0.8979 | 132 |
| sim_cosine | 0.0073 | 1.1778 | 132 |
| llm_score | 0.0078 | 1.1652 | 132 |
| d_llm_score | 0.0006 | 0.1186 | 132 |
| size | 0.0007 | 0.1728 | 132 |
| book_to_market | -0.0076 | -2.0972 | 132 |
| momentum | -0.0070 | -1.3975 | 132 |
| reversal | 0.0062 | 1.4506 | 132 |

### Robustness

| cut | ls_mean_bps | sharpe | alpha_t |
|---|---|---|---|
| size=large | 61.725 | 0.510 | 2.149 |
| size=small | 61.240 | 0.344 | 0.850 |
| period=first_half | 36.083 | 0.354 | 0.519 |
| period=second_half | 97.973 | 0.803 | 2.670 |
| holding=3m (overlapping) | 90.117 |  |  |
| holding=6m (overlapping) | 49.393 |  |  |
| form=10-K | 67.335 | 0.599 | 1.973 |

### Event study: CAR by dominant change type

| dominant_change | mean_car_0_5 | mean_car_0_20 | mean_car_0_60 | t_car_0_5 | t_car_0_20 | t_car_0_60 | n |
|---|---|---|---|---|---|---|---|
| accounting | 0.0044 | 0.0006 | -0.0190 | 1.2435 | 0.0714 | -1.4303 | 177 |
| boilerplate_update | 0.0008 | 0.0007 | 0.0114 | 0.3049 | 0.1402 | 1.1933 | 292 |
| concentration | -0.0031 | 0.0040 | -0.0064 | -0.9863 | 0.6253 | -0.5607 | 230 |
| liquidity | -0.0067 | -0.0169 | -0.0296 | -1.6449 | -2.1778 | -1.9319 | 140 |
| litigation | 0.0013 | 0.0003 | -0.0039 | 0.5194 | 0.0585 | -0.4289 | 405 |
| new_risk | -0.0028 | -0.0018 | -0.0089 | -1.5931 | -0.5670 | -1.4472 | 702 |
| no_change | 0.0013 | 0.0026 | 0.0068 | 0.8038 | 0.8258 | 1.1736 | 858 |
| outlook_softening | -0.0052 | -0.0124 | -0.0413 | -2.0799 | -2.5298 | -4.3457 | 341 |
| removed_risk | -0.0082 | -0.0076 | -0.0042 | -1.5186 | -0.8035 | -0.2134 | 65 |

### Feature importance (headline model)

| feature | importance | coef | method |
|---|---|---|---|
| llm_score | 0.0023 | 0.0023 | ridge_coef |
| sim_cosine | 0.0017 | 0.0017 | ridge_coef |
| sim_edit | 0.0017 | 0.0017 | ridge_coef |
| sim_jaccard | 0.0017 | 0.0017 | ridge_coef |
| changed_share | 0.0016 | -0.0016 | ridge_coef |
| d_llm_score | 0.0014 | 0.0014 | ridge_coef |
| sev_outlook_softening | 0.0013 | -0.0013 | ridge_coef |
| sev_accounting | 0.0011 | -0.0011 | ridge_coef |
| sev_litigation | 0.0009 | -0.0009 | ridge_coef |
| sev_liquidity | 0.0007 | -0.0007 | ridge_coef |
| sev_new_risk | 0.0004 | 0.0004 | ridge_coef |
| sev_concentration | 0.0004 | -0.0004 | ridge_coef |
| sev_boilerplate_update | 0.0004 | 0.0004 | ridge_coef |
| sev_removed_risk | 0.0002 | 0.0002 | ridge_coef |

## Live and operations

- Paper ledger: 1 rebalance(s); latest as of 2024-05-31
- Class-mix drift PSI: 0.055; alerts: 0
- Pipeline runtime this run: 25.3 s before the report step ({"ingest": 1.09, "parse": 0.07, "diff": 13.94, "classify": 3.07, "features": 0.62, "research": 6.33, "score": 0.17, "monitor": 0.03}); skipped as up to date: none
- Data-quality issues: 0
