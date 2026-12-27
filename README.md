# Aesthezy

Local-first, single-file agent memory. LLM-summarized, categorized, provenance-tracked, and truly forgettable.

> Status: v0.1.0 — core memory (retain / recall / trust / forget / undo) in one SQLite file, plus a guided TUI. R19: decision model restored as an LLM yes/no judge (supports Respan TypeSafe `noul` models). LLM calls support SSE streaming with a TUI toggle; schema v4 migrates existing DBs automatically.

## What it does

- **Retain** — messages are redacted (secrets/PII masked), then an OpenAI-compatible LLM sees the relevant existing memories and **compresses by deletion, not rewriting**: it returns verbatim `quotes` spans from the conversation (filler/greetings/process chatter deleted; names, numbers, dates, deadlines, commitments, negations, exceptions, and identifiers kept character-for-character), a category, structured facts (each with a verbatim `quote`), entities, and an op per fact (`add` / `update` / `merge` / `skip`). Quotes are validated **in memory** against the redacted source: the summary is the kept spans joined with `" … "` (≤200 words), a fact whose quote is not found in the source is dropped, and an invalid quote span is dropped; if no valid quote remains, retain falls back to the legacy `summary` field. Retain applies the ops: duplicates are merged, outdated facts are superseded bi-temporally (old summaries that still state them are superseded too), and new facts go through dedup + contradiction safety nets (embedding similarity never merges/skips across a negation flip). Before calling the LLM, `retain`/`ingest` send a small **preflight ping** to verify the model actually responds; if it fails, nothing is written (disable with `llm.preflight=false` or `--no-preflight`). **Raw/verbatim messages are never stored in the DB**; only the validated summary, facts, and source metadata (hash/time/actor/session/trust). Audit `summarize` records `summary_source` and `quote_stats`.
- **Recall** — hybrid search over summaries + facts (BM25 + local blink embeddings + time/entity hints + graph 1-hop) → RRF → bounded trust occupancy → core memory (pinned trusted facts) → category boost → mMARCO reranker → **decision model** (LLM yes/no judge over the top candidates; keeps only `relevant=true`, overrides the score threshold when it answers) → abstention gate (fallback calibrated thresholds: `tau_rerank=0.53`, `tau_dense=0.31`) → 6k token budget → cited evidence packet (`instruction_authority: none`).
- **Trust** — trusted / untrusted / quarantined levels, provenance non-amplification (`trust = min(sources)`), injection scanner + quarantine + review queue, bi-temporal supersede (never delete on contradiction), audit log. Optional **review-before-update** (`retain.review_updates=true`) or low-confidence review (`retain.update_min_confidence`) quarantines trusted `update`/`merge` results as a pending review instead of replacing the old memory; approving the pending fact/summary applies the supersede, rejecting retracts the new rows and keeps the old memory.
- **Forget** — hard-delete cascade + FTS rebuild + `secure_delete` + `wal_checkpoint(TRUNCATE)` + `VACUUM` + tombstones + byte-level verify.

## Requirements

- Python 3.10+ (tested on 3.12, Windows 10)
- An OpenAI-compatible LLM endpoint for `retain` (local Ollama / llama.cpp = $0, or any free-tier API)

## Install

```bash
uv venv .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"
# or: pip install aesthezy
```

## Guided TUI (no commands needed)

Run `aesthezy` with no arguments (or `aesthezy tui`) to open a guided terminal UI. The first run asks for the database path and LLM endpoint, tests the connection, then opens the workspace:

```bash
aesthezy                 # guided setup on first run, then the TUI
aesthezy tui --setup     # re-open the setup wizard
aesthezy tui --offline   # recall existing memories without an LLM
```

![Aesthezy TUI home](docs/tui-home.png)

The TUI has six tabs — **Tổng quan** (overview), **Ghi nhớ** (retain or ingest JSONL file), **Nhớ lại** (recall), **Ký ức** (browse / filter pending review / pin / review / forget selected or by query), **Lịch sử** (audit log + undo last retain), and **Cài đặt** (LLM settings, streaming toggle, max output tokens, reindex, doctor). Every action is a button or a form; no command memorization required. Setup saves the LLM config to `~/.aesthezy/config.json` and creates the SQLite file if missing.

![Aesthezy TUI setup](docs/tui-setup.png)

![Aesthezy TUI memories](docs/tui-memories.png)

## Quickstart (30 seconds)

```bash
# 1. Create the database and configure the LLM endpoint (interactive)
aesthezy init

# 2. Store a memory (LLM summarizes + categorizes; raw text is not saved)
aesthezy retain "I'm building Aesthezy in Python 3.12; the bug was ERR_42 in retain.py on 2026-12-24."

# 3. Recall with citations
aesthezy recall "What error did I hit in retain.py?"

# 4. Forget for real, then verify byte-level
aesthezy forget --id fact:1 --verify
```

Non-interactive config (env vars take precedence over `~/.aesthezy/config.json`):

```bash
export AESTHEZY_LLM_BASE_URL="http://localhost:11434/v1"
export AESTHEZY_LLM_MODEL="qwen3:1.7b"
export AESTHEZY_LLM_API_KEY=""          # local endpoints need no key
```

Or edit `~/.aesthezy/config.json`:

```json
{
  "llm": {
    "base_url": "https://api.openai.com/v1",
    "api_key": "sk-...",
    "model": "gpt-4o-mini",
    "stream": true,
    "thinking": "auto"
  },
  "decision": {
    "enabled": "auto",
    "api_key": "sk-..."
  }
}
```

`llm.stream` enables SSE streaming for LLM calls (default `true`; toggle in TUI **Cài đặt → Streaming (SSE)** or `AESTHEZY_LLM_STREAM=0`). The fixed decision model stays non-streaming. `llm.thinking` (`auto` / `enabled` / `disabled`) sends the `thinking` request field only for z.ai/GLM endpoints when explicitly enabled or disabled; use `disabled` for GLM reasoning models when doing structured JSON extraction.

`timezone` (DB setting, default `UTC`; env `AESTHEZY_TIMEZONE` overrides) controls how naive timestamps are interpreted for retain, `recall --as-of`, and `forget --before/--after`. Set an IANA zone such as `Asia/Ho_Chi_Minh` with `aesthezy config set timezone Asia/Ho_Chi_Minh`. Windows installs pull `tzdata` automatically.

`retain.review_updates=true` routes trusted LLM `update`/`merge` ops through the review queue instead of applying them immediately (the new fact + summary are quarantined with a `pending_reviews` row; the old memory stays active). `retain.update_min_confidence` (default `0.0` = off) sends trusted updates/merges below that confidence to the same queue. Approve with `aesthezy review approve fact:<id>` (or `summary:<id>`) to promote and supersede the old memory; reject to retract the new rows.

## Models

```bash
aesthezy models list
aesthezy models pull blink      # 64 MB, 256-d, MIT (required)
aesthezy models pull mmarco     # 118 MB, Apache-2.0 (optional reranker)
aesthezy models verify
```

Models live in `~/.aesthezy/models/` (override with `AESTHEZY_HOME`). `blink` is required; `mmarco` reranker is optional (recall still works without it). `granite` is an optional `deep_tier` (off by default, not wired into v0.1); `gte` is reserved and not active.

Model roles in v0.1 (deliberately narrow):
- **Embedding provider** — two choices, selectable in TUI **Cài đặt → Embedding model** or via `embedding.provider`:
  - **Local** (default): `minishlab/blink-multilingual-64M-int8`, 256 dims, offline, no API key.
  - **API**: `cohere/embed-v4.0` via Pollinations (`https://gen.pollinations.ai/v1/embeddings`), 256 dims (`dimensions: 256`), `input_type=query` for recall queries and `document` for stored memories; only the API key is configurable (`embedding.api_key` in `~/.aesthezy/config.json`, `embedding.remote.api_key` in DB, or `AESTHEZY_EMBEDDING_API_KEY`). Switching providers re-embeds existing facts/summaries in the TUI; CLI users run `aesthezy reindex --reembed`.
  - Embeddings are for candidate retrieval only. Cosine similarity is not treated as a semantic-equivalence or contradiction oracle: dedup/merge/skip refuse to merge across a negation flip, and the contradiction loop treats same-object negation flips deterministically.
- **mMARCO (reranker)** — ranks candidates only. Its top score is a calibrated threshold feature for abstention, not an answerability probability.
- **LLM** — extractive compression + quote grounding + `add/update/merge/skip` decisions; never the sole authority (quotes are verified against the source, trust/negation/multi-valued guards apply).
- **Decision model (R19)** — separate LLM yes/no judge used by recall after embedding + rerank. It receives the query and top candidates and returns `relevant` true/false per candidate; recall keeps only `true` and skips the score threshold when the judge answers. The decision model is **fixed** to Pollinations `respan/span-01-lite` (`https://gen.pollinations.ai/v1`); only its API key is configurable (`decision.api_key` / `AESTHEZY_DECISION_API_KEY`, or the TUI **Decision model** section). Changing the main LLM model/base URL/key does not affect it. Disable with `decision.enabled=false` / `AESTHEZY_DECISION_ENABLED=0` / `aesthezy recall --no-decision`. Respan TypeSafe `noul` format is used automatically (`{state, questions:{id:{type:"noul",instructions}}}`). If the judge is unavailable or errors, recall falls back to the calibrated thresholds (`tau_rerank=0.53`, `tau_dense=0.31`).

## CLI

All commands print JSON by default (agent-friendly); add `--human` for readable text.

| Command | Purpose |
|---|---|
| `aesthezy` / `aesthezy tui` | Guided terminal UI (setup wizard + memory workspace) |
| `aesthezy init` | Create DB + config (asks for LLM base_url/model/key) |
| `aesthezy retain "text"` | Redact → LLM extractive compression (quotes) + categorize + extract grounded facts → store |
| `aesthezy ingest file.jsonl` | Batch retain sessions/messages (resumable; `--continue-on-error` keeps going after a failed session) |
| `aesthezy recall "query"` | Hybrid recall → decision model yes/no judge → cited evidence packet (`--no-decision` skips the judge; `--no-abstain` returns top evidence below threshold) |
| `aesthezy forget --id fact:1 --verify` | Hard delete + byte-level verification (`--dry-run` lists targets without deleting) |
| `aesthezy verify --forget fact:1` | Re-check a tombstone |
| `aesthezy review list/approve/reject` | Quarantine + pending update/merge review queue (approve applies the supersede; reject keeps the old memory) |
| `aesthezy pin 12` / `unpin 12` | Core memory (pinned trusted facts) |
| `aesthezy audit` | Audit log |
| `aesthezy config list/get/set` | Read or update DB settings (e.g. `llm.max_output_tokens`, `llm.stream`) |
| `aesthezy reindex` | Rebuild the vector index from the `embeddings` table (`--reembed` re-encodes all facts/summaries with the active embedding model) |
| `aesthezy cleanup` | Prune old audit/cache/tombstones/revisions/resolved reviews (`--audit-days`, `--cache-days`, `--tombstone-days`, `--revision-days`, `--pending-days`, `--vacuum`) |
| `aesthezy undo` | Undo the last retain operation (delete newly created facts/summaries, restore superseded rows and rewritten merge text) |
| `aesthezy models list/pull/verify` | Model management |
| `aesthezy doctor [--ping]` | Environment / model / LLM checks (`--ping` sends a test request to the LLM) |

## Python library

```python
from aesthezy import Memory

m = Memory("aesthezy.db")
m.retain("I prefer dark mode and Python 3.12.", session_id="s1")
packet = m.recall("What editor theme do I prefer?")
print(packet["text"])
m.forget(fact_id=1, verify=True)
```

`m.undo()` reverses the most recent `retain` call (same journal as `aesthezy undo`).

## What is NOT stored

- Raw/verbatim messages — never. `sources` keeps only `content_hash`, timestamp, actor, kind, session, trust, and metadata.
- Secrets/PII — redacted before the LLM call (`[REDACTED:kind]`).
- No raw-only mode: without an LLM provider, `retain` errors and writes nothing.

## Schema v4

- **Pending review queue (v4):** `pending_reviews` links a quarantined new fact/summary to the old fact it would replace, with desired trust and reason (`review_updates` or `low_confidence`). Approving promotes the new fact/summary and supersedes the old fact + matching summaries; rejecting retracts the new rows and leaves the old memory active.
- **Undo journal (v3):** `retain_ops` stores one compact diff per retain call; `fact_revisions` keeps the previous text only when a merge rewrites an existing fact. `aesthezy undo` deletes facts/summaries created by the last retain, restores superseded facts/summaries (including pinned state and `valid_to`), restores rewritten merge text + embedding, and removes now-unreferenced sources/entities. `forget` cascades `fact_revisions`; undo never stores raw messages.
- `sources` uniqueness is per `(bank_id, content_hash, session_id, actor)`, so the same message in different sessions/actors is kept as separate provenance while duplicate messages inside one payload are deduped before the LLM call.
- FTS triggers fire only on `UPDATE OF text` (recall access counters and pin/trust updates no longer rewrite FTS).
- Superseded facts and summaries set `valid_to` to the new event time, so `recall --as-of` returns the old memory before the change and excludes it after.
- Existing databases migrate automatically on connect (`PRAGMA user_version = 4`).

## Dev set (P4 calibration)

`scripts/eval_devset.py` builds a deterministic 213-query dev set over 98 facts (EN, VI, VI without diacritics, cross-lingual, negation, multi-hop, near-duplicate, unanswerable) and measures recall with the real blink + mMARCO models:

| Mode | Recall@5 | MRR | Abstention acc. | False abstain | p50 | p95 |
|---|---|---|---|---|---|---|
| blink + mMARCO reranker | 0.995 | 0.872 | 1.000 | 0.000 | 116 ms | 155 ms |
| blink only (no reranker) | 0.899 | 0.774 | 0.800 | 0.005 | 7 ms | 8 ms |

Notes:
- Unaccented Vietnamese queries ("du an ... su dung cong nghe gi?") are detected and routed to BM25-heavy fusion without reranking (blink + mMARCO are weak on unaccented Vietnamese; BM25 `remove_diacritics 1` is strong).
- Negation queries skip the reranker (mMARCO has a small negation regression).
- `scripts/calibrate_abstention.py` sweeps `tau_rerank` / `tau_dense` on the dev set (answerable vs unanswerable) under a false-abstain budget (default ≤2%), then picks the max-margin threshold. Current calibrated values: `tau_rerank=0.53`, `tau_dense=0.31`. These are thresholds calibrated on this dev set, not probabilities; recalibrate on your own data.
- `granite` deep tier is reserved (not active in v0.1; default is single-tier blink + reranker); `gte` is downloaded/reserved but not wired.

## Benchmark (LongMemEval oracle)

`scripts/bench_longmemeval.py` runs LongMemEval oracle/S with a fresh Aesthezy DB per question: retain haystack sessions → recall evidence → reader LLM answers → LLM judge.

- **Full 500-question oracle benchmark — current LLM** (`deepseek/deepseek-v4.1-flash-1214-free` via TokenRouter; 4 deterministic shards merged, 500 unique IDs): **333/500 correct (66.6%)**; **478/500 completed (95.6%)**; 22 errors (14 HTTP 429 rate limits, 8 empty-content responses). Accuracy among completed: **69.7%**. Abstention: **26/30 (86.7%)**; non-abstention: **307/470 (65.3%)**. By type: knowledge-update 91.0%, single-session-user 97.1%, single-session-assistant 53.6%, single-session-preference 40.0%, multi-session 58.7%, temporal-reasoning 55.6%. This is the full oracle set, not LongMemEval-S.
- **20-question oracle subset — current LLM** (same seed, before the v0.1 improvements): **16/20 correct (80%)**, 20/20 completed, 0 errors; abstention 8/8 (100%), non-abstention 8/12 (66.7%).
- **10-question oracle subset** (seed 20261225, free Pollinations Granite 8B): **6/10 correct (60%)**, 8/10 completed, 2 LLM JSON parse errors; abstention 2/4, non-abstention 4/6.
- **z.ai GLM-4.7-Flash streaming smoke**: 1/1 correct; the 10-question attempt was blocked by z.ai HTTP 429 code `1113 Insufficient balance or no resource package` (no money spent).

Detailed tables, failure breakdown, and latency: [docs/benchmark-report.md](docs/benchmark-report.md).

Run it yourself (env `AESTHEZY_LLM_*` selects the model; the judge/reader use the same configured LLM):

```bash
python scripts/bench_longmemeval.py --data longmemeval_oracle.json --limit 10 --out results/oracle_10.jsonl --report results/oracle_10.report.json
```

## Optional USearch backend

`sqlite-vec` is the default. To switch to USearch 2.26.6 (extra `[usearch]`):

```python
from aesthezy import Memory, config
m = Memory("aesthezy.db")
config.set_setting(m.conn, "vector.backend", "usearch")
m.conn.commit()
# rebuild the index from the embeddings table
from aesthezy import index
index.rebuild(m.conn)
```

## Troubleshooting

- **Reasoning models return empty content**: increase `llm.max_output_tokens` (default 16384; override with `AESTHEZY_LLM_MAX_OUTPUT_TOKENS`). On `finish_reason=length` the client retries up to twice with doubled `max_tokens` (capped at 65536), then errors with a clear message.
- **`retain` says LLM provider is required**: configure `llm.base_url` + `llm.model` (+ `llm.api_key`) in `~/.aesthezy/config.json` or via `AESTHEZY_LLM_*` env vars. Local Ollama/llama.cpp need no key.
- **Decision model**: R19 uses the fixed Pollinations `respan/span-01-lite` judge; only its API key is needed (TUI **Cài đặt → Decision model**). If it is disabled/unavailable, recall falls back to thresholds; `--offline` disables both retain and the decision model (recall of existing data still works).
- **Embedding model**: choose Local or API in TUI **Cài đặt → Embedding model**; the API option only asks for an API key. If you switch providers from the CLI, run `aesthezy reindex --reembed`; `aesthezy doctor` warns when the vector index was built with a different model. Offline mode requires the local provider.
- **Timestamps are off by 7 hours**: set `timezone` to `Asia/Ho_Chi_Minh` (`aesthezy config set timezone Asia/Ho_Chi_Minh`); naive timestamps in retain, `recall --as-of`, and `forget --before/--after` use that zone. `AESTHEZY_TIMEZONE` overrides it.
- **An update/merge replaced a trusted memory unexpectedly**: enable `retain.review_updates=true` (or set `retain.update_min_confidence`) so trusted updates/merges wait in `aesthezy review list`; approve to apply, reject to keep the old memory. If it already applied, run `aesthezy undo`.
- **A retain/update/merge went wrong**: run `aesthezy undo` (or TUI **Lịch sử → Hoàn tác lần ghi cuối**) to reverse the most recent retain call. Undo restores superseded facts/summaries and rewritten merge text; it does not undo `forget` (which is intentionally irreversible).
- **Free LLM gateway returns HTTP 429**: some free pools are temporarily rate-limited upstream (`fleet_capacity_exhausted`); the client retries 429/5xx with backoff (2s → 5s → 10s → 20s → 40s), then fails without writing. Streaming keeps connections open longer and can make provider rate limits more likely; toggle **Streaming (SSE)** off or set `llm.stream=false` if needed. A failed LLM call writes nothing.
- **`retain` fails with `LLM preflight check failed`**: the model did not answer the test request (bad key, wrong model id, 429/5xx, or unreachable endpoint). Fix the endpoint/model, or set `llm.preflight=false` / pass `--no-preflight` to skip the check.

## License

MIT
