-- Aesthezy v0.1 schema — no raw/verbatim text is ever stored.
-- sources holds metadata only (hash/ts/actor/session/trust); summaries + facts are LLM-derived.

CREATE TABLE IF NOT EXISTS settings (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS banks (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL UNIQUE,
  config TEXT NOT NULL DEFAULT '{}',
  created_at INTEGER NOT NULL
);

-- Source metadata: NO content column (raw/verbatim never enters the DB).
CREATE TABLE IF NOT EXISTS sources (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  bank_id TEXT NOT NULL REFERENCES banks(id) ON DELETE CASCADE,
  ts INTEGER NOT NULL,
  actor TEXT,
  kind TEXT NOT NULL CHECK (kind IN ('message','doc','tool','note')),
  session_id TEXT,
  trust TEXT NOT NULL DEFAULT 'trusted' CHECK (trust IN ('trusted','untrusted','quarantined')),
  content_hash TEXT NOT NULL,
  meta TEXT NOT NULL DEFAULT '{}',
  created_at INTEGER NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_sources_bank_hash ON sources(bank_id, content_hash, COALESCE(session_id,''), COALESCE(actor,''));
CREATE INDEX IF NOT EXISTS idx_sources_bank_ts ON sources(bank_id, ts);
CREATE INDEX IF NOT EXISTS idx_sources_session ON sources(bank_id, session_id);

CREATE TABLE IF NOT EXISTS facts (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  bank_id TEXT NOT NULL REFERENCES banks(id) ON DELETE CASCADE,
  network TEXT NOT NULL CHECK (network IN ('world','experience','opinion','observation')),
  category TEXT NOT NULL DEFAULT 'other',
  text TEXT NOT NULL,
  subject TEXT,
  predicate TEXT,
  object TEXT,
  valid_from INTEGER,
  valid_to INTEGER,
  invalidated_at INTEGER,
  superseded_by INTEGER REFERENCES facts(id),
  mentioned_at INTEGER,
  confidence REAL NOT NULL DEFAULT 0.5,
  importance INTEGER NOT NULL DEFAULT 0,
  pinned INTEGER NOT NULL DEFAULT 0,
  trust TEXT NOT NULL DEFAULT 'trusted' CHECK (trust IN ('trusted','untrusted','quarantined')),
  status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active','superseded','retracted','quarantined')),
  source_ids TEXT NOT NULL DEFAULT '[]',
  parent_fact_ids TEXT NOT NULL DEFAULT '[]',
  extractor TEXT NOT NULL DEFAULT 'llm' CHECK (extractor IN ('llm')),
  model TEXT,
  content_hash TEXT NOT NULL,
  outcome_score REAL,
  last_accessed_at INTEGER,
  access_count INTEGER NOT NULL DEFAULT 0,
  created_at INTEGER NOT NULL,
  updated_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_facts_bank_status ON facts(bank_id, status);
CREATE INDEX IF NOT EXISTS idx_facts_hash ON facts(bank_id, content_hash);
CREATE INDEX IF NOT EXISTS idx_facts_slot ON facts(bank_id, subject, predicate);
CREATE INDEX IF NOT EXISTS idx_facts_pinned ON facts(bank_id, pinned);

CREATE TABLE IF NOT EXISTS summaries (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  bank_id TEXT NOT NULL REFERENCES banks(id) ON DELETE CASCADE,
  scope TEXT NOT NULL CHECK (scope IN ('session','window')),
  session_id TEXT,
  category TEXT NOT NULL DEFAULT 'other',
  text TEXT NOT NULL,
  source_ids TEXT NOT NULL DEFAULT '[]',
  model TEXT,
  trust TEXT NOT NULL DEFAULT 'trusted' CHECK (trust IN ('trusted','untrusted','quarantined')),
  status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active','superseded','retracted','quarantined')),
  superseded_by INTEGER REFERENCES summaries(id),
  valid_from INTEGER,
  valid_to INTEGER,
  content_hash TEXT NOT NULL,
  created_at INTEGER NOT NULL,
  updated_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_summaries_bank_status ON summaries(bank_id, status);
CREATE INDEX IF NOT EXISTS idx_summaries_session ON summaries(bank_id, session_id);

CREATE TABLE IF NOT EXISTS entities (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  bank_id TEXT NOT NULL REFERENCES banks(id) ON DELETE CASCADE,
  name TEXT NOT NULL,
  canonical_name TEXT NOT NULL,
  aliases TEXT NOT NULL DEFAULT '[]',
  summary TEXT,
  created_at INTEGER NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_entities_bank_canonical ON entities(bank_id, canonical_name);

CREATE TABLE IF NOT EXISTS fact_entities (
  fact_id INTEGER NOT NULL REFERENCES facts(id) ON DELETE CASCADE,
  entity_id INTEGER NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
  PRIMARY KEY (fact_id, entity_id)
);

CREATE TABLE IF NOT EXISTS edges (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  bank_id TEXT NOT NULL REFERENCES banks(id) ON DELETE CASCADE,
  src_fact_id INTEGER NOT NULL REFERENCES facts(id) ON DELETE CASCADE,
  dst_fact_id INTEGER NOT NULL REFERENCES facts(id) ON DELETE CASCADE,
  kind TEXT NOT NULL CHECK (kind IN ('temporal','semantic','entity','causal','contradicts','supersedes')),
  weight REAL NOT NULL DEFAULT 1.0,
  meta TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_edges_src ON edges(src_fact_id);
CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst_fact_id);

CREATE TABLE IF NOT EXISTS embeddings (
  owner_type TEXT NOT NULL CHECK (owner_type IN ('fact','summary','entity')),
  owner_id INTEGER NOT NULL,
  model TEXT NOT NULL,
  dim INTEGER NOT NULL,
  vector BLOB NOT NULL,
  created_at INTEGER NOT NULL,
  PRIMARY KEY (owner_type, owner_id, model)
);
CREATE INDEX IF NOT EXISTS idx_embeddings_model ON embeddings(model);

CREATE VIRTUAL TABLE IF NOT EXISTS fts_facts USING fts5(
  text, content='facts', content_rowid='id', tokenize='unicode61 remove_diacritics 1'
);
CREATE VIRTUAL TABLE IF NOT EXISTS fts_summaries USING fts5(
  text, content='summaries', content_rowid='id', tokenize='unicode61 remove_diacritics 1'
);

CREATE TRIGGER IF NOT EXISTS facts_ai AFTER INSERT ON facts BEGIN
  INSERT INTO fts_facts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS facts_ad AFTER DELETE ON facts BEGIN
  INSERT INTO fts_facts(fts_facts, rowid, text) VALUES ('delete', old.id, old.text);
END;
CREATE TRIGGER IF NOT EXISTS facts_au AFTER UPDATE OF text ON facts BEGIN
  INSERT INTO fts_facts(fts_facts, rowid, text) VALUES ('delete', old.id, old.text);
  INSERT INTO fts_facts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS summaries_ai AFTER INSERT ON summaries BEGIN
  INSERT INTO fts_summaries(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS summaries_ad AFTER DELETE ON summaries BEGIN
  INSERT INTO fts_summaries(fts_summaries, rowid, text) VALUES ('delete', old.id, old.text);
END;
CREATE TRIGGER IF NOT EXISTS summaries_au AFTER UPDATE OF text ON summaries BEGIN
  INSERT INTO fts_summaries(fts_summaries, rowid, text) VALUES ('delete', old.id, old.text);
  INSERT INTO fts_summaries(rowid, text) VALUES (new.id, new.text);
END;

-- Vector store: sqlite-vec vec0 (derived from embeddings; rebuildable).
CREATE VIRTUAL TABLE IF NOT EXISTS vec_facts_fast USING vec0(
  fact_id INTEGER PRIMARY KEY,
  embedding float[256] distance_metric=cosine,
  bank_id TEXT
);
CREATE VIRTUAL TABLE IF NOT EXISTS vec_summaries_fast USING vec0(
  summary_id INTEGER PRIMARY KEY,
  embedding float[256] distance_metric=cosine,
  bank_id TEXT
);

CREATE TABLE IF NOT EXISTS mental_models (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  bank_id TEXT NOT NULL REFERENCES banks(id) ON DELETE CASCADE,
  question TEXT NOT NULL,
  answer TEXT,
  updated_at INTEGER,
  source_fact_ids TEXT NOT NULL DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS outcomes (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  bank_id TEXT NOT NULL,
  task TEXT,
  result TEXT CHECK (result IN ('success','failure')),
  evidence TEXT,
  ts INTEGER NOT NULL,
  memory_ids TEXT NOT NULL DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS redactions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
  kind TEXT NOT NULL,
  span_start INTEGER NOT NULL,
  span_end INTEGER NOT NULL,
  created_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts INTEGER NOT NULL,
  action TEXT NOT NULL,
  actor TEXT,
  target_type TEXT,
  target_id TEXT,
  detail TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_audit_ts ON audit_log(ts);
CREATE INDEX IF NOT EXISTS idx_audit_action ON audit_log(action);

CREATE TABLE IF NOT EXISTS tombstones (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  target_type TEXT NOT NULL,
  target_id TEXT NOT NULL,
  content_hash TEXT,
  forgotten_at INTEGER NOT NULL,
  reason TEXT
);

CREATE TABLE IF NOT EXISTS llm_cache (
  key TEXT PRIMARY KEY,
  model TEXT NOT NULL,
  prompt_hash TEXT NOT NULL,
  input_hash TEXT NOT NULL,
  output TEXT NOT NULL,
  created_at INTEGER NOT NULL
);

-- Undo journal: one row per retain call, plus old text for rewritten (merged) facts.
CREATE TABLE IF NOT EXISTS retain_ops (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  bank_id TEXT NOT NULL,
  ts INTEGER NOT NULL,
  undone INTEGER NOT NULL DEFAULT 0,
  detail TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_retain_ops_bank_ts ON retain_ops(bank_id, ts);

CREATE TABLE IF NOT EXISTS fact_revisions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  fact_id INTEGER NOT NULL REFERENCES facts(id) ON DELETE CASCADE,
  op_id INTEGER,
  text TEXT NOT NULL,
  content_hash TEXT NOT NULL,
  mentioned_at INTEGER,
  confidence REAL,
  source_ids TEXT NOT NULL DEFAULT '[]',
  trust TEXT,
  model TEXT,
  replaced_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_fact_revisions_fact ON fact_revisions(fact_id);

-- Pending review queue for trusted update/merge ops (opt-in via retain.review_updates or low confidence).
CREATE TABLE IF NOT EXISTS pending_reviews (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  bank_id TEXT NOT NULL,
  fact_id INTEGER NOT NULL REFERENCES facts(id) ON DELETE CASCADE,
  summary_id INTEGER REFERENCES summaries(id) ON DELETE CASCADE,
  old_fact_id INTEGER REFERENCES facts(id) ON DELETE SET NULL,
  fact_trust TEXT NOT NULL DEFAULT 'trusted',
  summary_trust TEXT NOT NULL DEFAULT 'trusted',
  reason TEXT NOT NULL DEFAULT 'review_updates',
  created_at INTEGER NOT NULL,
  resolved_at INTEGER,
  status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending','approved','rejected'))
);
CREATE INDEX IF NOT EXISTS idx_pending_reviews_fact ON pending_reviews(fact_id);
CREATE INDEX IF NOT EXISTS idx_pending_reviews_summary ON pending_reviews(summary_id);
CREATE INDEX IF NOT EXISTS idx_pending_reviews_status ON pending_reviews(bank_id, status);

-- Only used when vector.backend = usearch (optional extra).
CREATE TABLE IF NOT EXISTS vector_indexes (
  name TEXT PRIMARY KEY,
  model TEXT NOT NULL,
  dim INTEGER NOT NULL,
  count INTEGER NOT NULL,
  blob BLOB NOT NULL,
  updated_at INTEGER NOT NULL
);
