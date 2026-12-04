-- Redline warehouse (Postgres 16 + pgvector). The Parquet lake is the system of record; these
-- tables serve the live API and semantic search. Grain is stated on every table.

CREATE EXTENSION IF NOT EXISTS vector;

-- One row per company identity over a validity window (renames, ticker changes, mergers).
CREATE TABLE IF NOT EXISTS dim_entity (
  cik          BIGINT      NOT NULL,
  permno       INTEGER,
  ticker       TEXT,
  name         TEXT,
  sector       TEXT,
  valid_from   DATE        NOT NULL,
  valid_to     DATE        NOT NULL,
  PRIMARY KEY (cik, valid_from),
  CHECK (valid_to >= valid_from)
);

-- One row per filing. accepted_at is the point-in-time key for every downstream feature.
CREATE TABLE IF NOT EXISTS fact_filing (
  accession       TEXT        PRIMARY KEY,
  cik             BIGINT      NOT NULL,
  form            TEXT        NOT NULL CHECK (form IN ('10-K', '10-Q', '10-K405', '10-KT')),
  fiscal_year     SMALLINT    NOT NULL,
  period_end      DATE        NOT NULL,
  accepted_at     TIMESTAMPTZ NOT NULL,
  effective_date  DATE        NOT NULL,
  prev_accession  TEXT        REFERENCES fact_filing (accession),
  CHECK (accepted_at::date > period_end)
);
CREATE INDEX IF NOT EXISTS fact_filing_cik_idx ON fact_filing (cik, accepted_at DESC);

-- One row per (filing, changed paragraph). Deleted paragraphs keep the prior-year text.
CREATE TABLE IF NOT EXISTS fact_change (
  accession      TEXT     NOT NULL REFERENCES fact_filing (accession),
  text_hash      CHAR(40) NOT NULL,
  section        TEXT     NOT NULL CHECK (section IN ('1A', '3', '7')),
  change_type    TEXT     NOT NULL CHECK (change_type IN ('added', 'deleted', 'edited')),
  similarity     REAL,
  is_boilerplate BOOLEAN  NOT NULL DEFAULT FALSE,
  text           TEXT     NOT NULL,
  redline        TEXT,
  embedding      vector(384),            -- bge-small; NULL when using the TF-IDF embedder
  PRIMARY KEY (accession, text_hash)
);
CREATE INDEX IF NOT EXISTS fact_change_embedding_idx ON fact_change USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS fact_change_fts_idx ON fact_change USING gin (to_tsvector('english', text));

-- One row per (paragraph, model version): the label cache, shared by batch and API.
CREATE TABLE IF NOT EXISTS fact_label (
  text_hash      CHAR(40) NOT NULL,
  model_version  TEXT     NOT NULL,
  label          TEXT     NOT NULL CHECK (label IN ('new_risk', 'removed_risk', 'litigation', 'outlook_softening',
                                                    'concentration', 'liquidity', 'accounting', 'boilerplate_update')),
  severity       SMALLINT NOT NULL CHECK (severity BETWEEN 1 AND 5),
  confidence     REAL     NOT NULL CHECK (confidence BETWEEN 0 AND 1),
  source         TEXT     NOT NULL CHECK (source IN ('student', 'teacher', 'rule')),
  rationale      TEXT,
  created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
  PRIMARY KEY (text_hash, model_version)
);

-- One row per (month, firm): the model score known at month end.
CREATE TABLE IF NOT EXISTS fact_score (
  month          DATE     NOT NULL,
  permno         INTEGER  NOT NULL,
  accession      TEXT     NOT NULL REFERENCES fact_filing (accession),
  score          REAL     NOT NULL,
  model_version  TEXT     NOT NULL,
  PRIMARY KEY (month, permno, model_version)
);

-- Append-only paper ledger. No UPDATE or DELETE is granted to the application role.
CREATE TABLE IF NOT EXISTS paper_ledger (
  asof           DATE        PRIMARY KEY,
  decided_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
  git_commit     TEXT        NOT NULL,
  model_version  TEXT        NOT NULL,
  weights        JSONB       NOT NULL
);
DO $$ BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'redline_app') THEN
    CREATE ROLE redline_app;
  END IF;
END $$;
GRANT SELECT, INSERT ON paper_ledger TO redline_app;
REVOKE UPDATE, DELETE ON paper_ledger FROM redline_app;
