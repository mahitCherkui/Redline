# Decision memo: should change-type labels go into the filing-language signal?

**To:** research lead · **From:** Redline · **Data:** synthetic universe, 300 firms, FY2012–2023 (see caveat)
**Decision needed:** whether to replace the similarity-only signal with the combined similarity + LLM-label model.

> Caveat: this memo is written against the synthetic demo run so the format can be reviewed. The universe has a planted effect, so the numbers show how the decision would be made, not what the market does. Rerun on EDGAR + CRSP before acting.

## Recommendation

**Do not ship the combined model.** Keep the similarity baseline as the production signal, and run the LLM-only signal as a paper-traded challenger for two quarters. Revisit if the challenger's net alpha holds up and the spanning test turns positive.

## What we tested

A three-arm experiment, everything identical except the features:

| Arm | Features | FF5+UMD alpha, bps/month (t) | Net of costs (t) | Net Sharpe |
|---|---|---|---|---|
| A: similarity only (baseline) | cosine, Jaccard, edit ratio, changed share | 107 (2.7) | 70 (1.8) | 0.47 |
| B: similarity + LLM labels | A + severity by change type + composite score | 64 (2.0) | 25 (0.8) | 0.26 |
| C: LLM labels only | severity by change type + composite score | 96 (4.1) | 58 (2.4) | 0.53 |

Same purged, embargoed walk-forward (test years 2016–2024, 101 months), same Ridge model with the penalty chosen inside each training window, same cost model.

## What we found

1. **Adding the labels made the model worse**, by 43 bps/month gross. The spanning test confirms it: B's returns add −2 bps/month (t = −0.1) beyond A and the factors. With 14 features and roughly 75 firms a month, the combined model overfits.
2. **The labels carry real information on their own.** C has the highest t-statistic and the best net Sharpe, and the event study points the same way: filings dominated by `outlook_softening` changes are followed by −4.1% over 60 days (t = −4.3), and `liquidity` changes by −3.0% (t = −1.9).
3. **The optimized, sector- and size-neutral book loses money** after costs (Sharpe −0.13). Most of the raw spread comes from exposures the neutral book removes.
4. **The evidence is not strong enough to trade.** Across the 9 variants tried, the Deflated Sharpe Ratio puts the probability of real skill at 0.30. Robustness is uneven: the effect is significant in the second half of the sample (t = 2.7) and not in the first (t = 0.5), and it is significant in large caps but not in small caps.

## Why this recommendation

- The pre-registered success metric was *net* alpha of the combined model over the baseline. It failed, so it doesn't ship, even though another arm looks better. Picking C after seeing the results is exactly the multiple-testing problem the DSR warns about.
- C is worth a forward test because it is cheap to run (routing sends 9.5% of paragraphs to the LLM, about $0.0008 per filing), and a paper ledger gives out-of-sample evidence that can't be snooped.

## What would change our mind

- Two quarters of paper-traded C with net alpha above zero and a spanning-test t above 2 against A.
- The real-data rerun showing the same direction: change-type features significant in Fama-MacBeth after controlling for size, book-to-market and momentum.
- Conversely: if real-data C is insignificant after costs, retire the label features from the signal and keep them for the analyst-facing search product, where they are already useful.

## Appendix: guardrails checked

| Guardrail | Result |
|---|---|
| Lookahead (acceptance time, after-close rule) | 0 violations (`queries.sql` #3) |
| Survivorship | 18 delisted firms retained, with delisting returns |
| Gold-set leakage | asserted absent by hash before training |
| Turnover | 0.76–0.80 per month for the quintile books; costs charged by size bucket |
| Data quality | 0 issues on the run |
