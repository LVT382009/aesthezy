# Aesthezy

Local-first, single-file agent memory. LLM-summarized, categorized, provenance-tracked, and truly forgettable.

> Status: v0.1.0 — core memory (retain / recall / trust / forget) in one SQLite file, plus a guided TUI. R16: decision model removed.

## What it does

- **Retain** — messages are redacted (secrets/PII masked), then an OpenAI-compatible LLM sees the relevant existing memories and **compresses by deletion, not rewriting**: it returns verbatim `quotes` spans from the conversation (filler/greetings/process chatter deleted; names, numbers, dates, deadlines, commitments, negations, exceptions, and identifiers kept character-for-character), a category, structured facts (each with a verbatim `quote`), entities, and an op per fact (`add` / `update` / `merge` / `skip`). Quotes are validated **in memory** against the redacted source: the summary is the kept spans joined with `" … "` (≤200 words), a fact whose quote is not found in the source is dropped, and an invalid quote span is dropped; if no valid quote remains, retain falls back to the legacy `summary` field. Retain applies the ops: duplicates are merged, outdated facts are superseded bi-temporally (old summaries that still state them are superseded too), and new facts go through dedup + contradiction safety nets (embedding similarity never merges/skips across a negation flip). Before calling the LLM, `retain`/`ingest` send a small **preflight ping** to verify the model actually responds; if it fails, nothing is written (disable with `llm.preflight=false` or `--no-preflight`). **Raw/verbatim messages are never stored in the DB**; only the validated summary, facts, and source metadata (hash/time/actor/session/trust). Audit `summarize` records `summary_source` and `quote_stats`.
- **Recall** — hybrid search over summaries + facts (BM25 + local blink embeddings + time/entity hints + graph 1-hop) → RRF → bounded trust occupancy → core memory (pinned trusted facts) → category boost → mMARCO reranker → abstention gate (calibrated thresholds: `tau_rerank=0.53`, `tau_dense=0.31`; these are calibrated score thresholds, not answerability probabilities) → 6k token budget → cited evidence packet (`instruction_authority: none`).
- **Trust** — trusted / untrusted / quarantined levels, provenance non-amplification (`trust = min(sources)`), injection scanner + quarantine + review queue, bi-temporal supersede (never delete on contradiction), audit log.
- **Forget** — hard-delete cascade + FTS rebuild + `secure_delete` + `wal_checkpoint(TRUNCATE)` + `VACUUM` + tombstones + byte-level verify.

## Requirements

- Python 3.10+ (tested on 3.12, Windows 10)
- An LLM endpoint for `retain`: an OpenAI-compatible endpoint (local Ollama / llama.cpp = $0, or any free-tier API) **or** a Capy API key + project ID (Capy Threads API adapter)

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

The TUI has five tabs — **Tổng quan** (overview), **Ghi nhớ** (retain), **Nhớ lại** (recall), **Ký ức** (browse / pin / review / forget), and **Cài đặt** (settings + doctor). Every action is a button or a form; no command memorization required. Setup saves the LLM config to `~/.aesthezy/config.json` and creates the SQLite file if missing.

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
    "model": "gpt-4o-mini"
  }
}
```

## LLM providers

`llm.provider` is `openai` by default (any OpenAI-compatible `/chat/completions` endpoint). Set it to `capy` to use **Capy's Threads API** instead — Capy has no `/chat/completions` route.

```json
{
  "llm": {
    "provider": "capy",
    "base_url": "https://api.capy.ai/api/v1",
    "model": "particle/particle-1",
    "api_key": "capy_...",
    "capy_project_id": "proj_...",
    "capy_reasoning_mode": "none"
  }
}
```

- The TUI auto-detects Capy when the Base URL contains `api.capy.ai` and shows a **Project ID** field. `aesthezy doctor` reports provider, base URL, whether the project ID is set, and whether the model is present/free.
- Env overrides: `AESTHEZY_LLM_PROVIDER=capy`, `CAPY_PROJECT_ID`, `AESTHEZY_LLM_API_KEY`, `AESTHEZY_CAPY_REASONING_MODE`. CLI: `aesthezy init --llm-provider capy --llm-base-url https://api.capy.ai/api/v1 --llm-model particle/particle-1 --capy-project-id proj_...`.
- **How it works:** each `retain` creates one Capy thread (`POST /threads` with an idempotent `requestId`), polls `GET /threads/{id}` with backoff until `idle`, pages `GET /threads/{id}/messages`, takes the last assistant message, and extracts the JSON object through the same validation path as OpenAI mode. `ping()` only checks `GET /models` (no thread/cost); set `llm.capy_ping_thread=true` to test a real thread.
- **Limits:** Capy mode is slower than a direct chat endpoint, each retain is an agent run on Capy servers, and non-free models spend Capy credits — `particle/particle-1` is the free model. Capy may log prompts, so redaction still runs before the call. `capy_project_id` is required; `capy_timeout_s` defaults to 180s. A failed Capy call writes nothing to the DB.
- `provider: "openai"` (NVIDIA / Kilo / OpenRouter / Ollama) is unchanged.

## Models

```bash
aesthezy models list
aesthezy models pull blink      # 64 MB, 256-d, MIT (required)
aesthezy models pull mmarco     # 118 MB, Apache-2.0 (optional reranker)
aesthezy models verify
```

Models live in `~/.aesthezy/models/` (override with `AESTHEZY_HOME`). `blink` is required; `mmarco` reranker is optional (recall still works without it). `granite` is an optional `deep_tier` (off by default, not wired into v0.1); `gte` is reserved and not active.

Model roles in v0.1 (deliberately narrow):
- **blink (embedding)** — candidate retrieval only. Cosine similarity is not treated as a semantic-equivalence or contradiction oracle: dedup/merge/skip refuse to merge across a negation flip, and the contradiction loop treats same-object negation flips deterministically.
- **mMARCO (reranker)** — ranks candidates only. Its top score is a calibrated threshold feature for abstention, not an answerability probability.
- **LLM** — extractive compression + quote grounding + `add/update/merge/skip` decisions; never the sole authority (quotes are verified against the source, trust/negation/multi-valued guards apply).
- **Decision model** — removed in R16 (Gemini Decision 1, heuristic provider, `decision_cache`, `GEMINI_API_KEY`, `decision.*`). Facts without an explicit `op` (legacy models) pass a small deterministic rule in retain; contradiction checks are deterministic (negation + slot conflict); recall abstention is the calibrated threshold only. The `importance` column is reserved for v1.5 outcome learning.

## CLI

All commands print JSON by default (agent-friendly); add `--human` for readable text.

| Command | Purpose |
|---|---|
| `aesthezy` / `aesthezy tui` | Guided terminal UI (setup wizard + memory workspace) |
| `aesthezy init` | Create DB + config (asks for LLM base_url/model/key) |
| `aesthezy retain "text"` | Redact → LLM extractive compression (quotes) + categorize + extract grounded facts → store |
| `aesthezy ingest file.jsonl` | Batch retain sessions/messages (resumable) |
| `aesthezy recall "query"` | Hybrid recall → cited evidence packet |
| `aesthezy forget --id fact:1 --verify` | Hard delete + byte-level verification |
| `aesthezy verify --forget fact:1` | Re-check a tombstone |
| `aesthezy review list/approve/reject` | Quarantine review queue |
| `aesthezy pin 12` / `unpin 12` | Core memory (pinned trusted facts) |
| `aesthezy audit` | Audit log |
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

## What is NOT stored

- Raw/verbatim messages — never. `sources` keeps only `content_hash`, timestamp, actor, kind, session, trust, and metadata.
- Secrets/PII — redacted before the LLM call (`[REDACTED:kind]`).
- No raw-only mode: without an LLM provider, `retain` errors and writes nothing.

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

- **Reasoning models return empty content**: increase `llm.max_output_tokens` (default 4096). The client auto-doubles once when `finish_reason=length`, then errors with a clear message.
- **`retain` says LLM provider is required**: configure `llm.base_url` + `llm.model` (+ `llm.api_key`) in `~/.aesthezy/config.json` or via `AESTHEZY_LLM_*` env vars. Local Ollama/llama.cpp need no key.
- **Capy mode errors**: `Capy projectId is required` → set `llm.capy_project_id` or `CAPY_PROJECT_ID` (create/select a project at capy.ai); `Capy HTTP 401` → check the `capy_...` key; `Capy HTTP 404` → check base URL is `https://api.capy.ai/api/v1`; `Capy model ... not found in /models` → use an available model such as `particle/particle-1`.
- **Decision model**: removed in R16. There is no `GEMINI_API_KEY`, `decision_cache`, or `--gemini-key`; `--offline` disables the LLM (retain errors, recall of existing data still works).
- **Free LLM gateway returns HTTP 429**: some free pools are temporarily rate-limited upstream (`fleet_capacity_exhausted`); retry later or switch `llm.model` (e.g. `kilo-auto/free`). A failed LLM call writes nothing.
- **`retain` fails with `LLM preflight check failed`**: the model did not answer the test request (bad key, wrong model id, 429/5xx, or unreachable endpoint). Fix the endpoint/model, or set `llm.preflight=false` / pass `--no-preflight` to skip the check.

## License

MIT
