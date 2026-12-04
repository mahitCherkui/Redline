-- Redline: SQL over the Parquet lake (DuckDB views created by `Lake.duck()`).
-- Run all:   redline sql @examples/data/queries.sql
-- Tables: filings, changes, labels, features, firms, entity_map, daily_returns, paragraphs, scores

-- 1. Change mix by fiscal year: how much of each kind of disclosure change, and how severe
SELECT f.fiscal_year,
       l.label,
       COUNT(*)                       AS paragraphs,
       ROUND(AVG(l.severity), 2)      AS avg_severity
FROM changes c
JOIN labels  l USING (text_hash)
JOIN filings f USING (accession)
WHERE NOT c.is_boilerplate
GROUP BY ALL
ORDER BY f.fiscal_year, paragraphs DESC
LIMIT 24;

-- 2. Which firms added liquidity or going-concern language in their latest filing?
WITH latest AS (
  SELECT cik, MAX(accepted_at) AS accepted_at FROM filings GROUP BY cik
)
SELECT fi.ticker, fi.name, f.fiscal_year, l.severity, LEFT(c.text, 110) AS excerpt
FROM latest
JOIN filings f USING (cik, accepted_at)
JOIN changes c USING (accession)
JOIN labels  l USING (text_hash)
JOIN firms  fi ON fi.cik = f.cik
WHERE l.label = 'liquidity' AND c.change_type = 'added'
ORDER BY l.severity DESC
LIMIT 10;

-- 3. Point-in-time check: no feature may be dated before the market could see the filing.
--    effective_date must be on/after the acceptance date (next day if accepted after 16:00).
SELECT COUNT(*)                                                       AS filings,
       SUM(CASE WHEN effective_date <  CAST(accepted_at AS DATE) THEN 1 ELSE 0 END) AS lookahead_violations,
       SUM(CASE WHEN HOUR(accepted_at) >= 16
                 AND effective_date = CAST(accepted_at AS DATE) THEN 1 ELSE 0 END)  AS after_close_same_day
FROM filings;

-- 4. Survivorship: delisted firms stay in the sample, with their delisting return
SELECT COUNT(DISTINCT permno)                                          AS firms_in_returns,
       COUNT(DISTINCT CASE WHEN dlret IS NOT NULL THEN permno END)     AS firms_with_delisting_return,
       ROUND(AVG(dlret), 3)                                            AS avg_delisting_return
FROM daily_returns;

-- 5. Data quality: duplicate filings, empty sections, paragraph length outliers
SELECT 'duplicate accessions' AS check_name, COUNT(*) - COUNT(DISTINCT accession) AS failures FROM filings
UNION ALL
SELECT 'filings with no paragraphs', COUNT(*) FROM filings f
  WHERE NOT EXISTS (SELECT 1 FROM paragraphs p WHERE p.accession = f.accession)
UNION ALL
SELECT 'paragraphs > 5000 chars', COUNT(*) FROM paragraphs WHERE LENGTH(text) > 5000;

-- 6. Decision support: average next-quarter return by change-score quintile (descriptive, not a backtest)
WITH q AS (
  SELECT f.accession, f.permno, f.effective_date, f.llm_score,
         NTILE(5) OVER (ORDER BY f.llm_score) AS score_quintile
  FROM features f WHERE f.permno IS NOT NULL
),
fwd AS (
  SELECT q.score_quintile, EXP(SUM(LN(1 + r.ret))) - 1 AS ret_60d
  FROM q
  JOIN daily_returns r
    ON r.permno = q.permno
   AND r.date >  q.effective_date
   AND r.date <= q.effective_date + INTERVAL 90 DAY
  GROUP BY q.accession, q.score_quintile
)
SELECT score_quintile, COUNT(*) AS filings, ROUND(AVG(ret_60d) * 100, 2) AS avg_ret_next_90d_pct
FROM fwd GROUP BY 1 ORDER BY 1;
