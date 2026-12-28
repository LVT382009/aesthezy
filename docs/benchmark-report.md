# Aesthezy LongMemEval benchmark report

## 1) 10-question stratified oracle subset (free Pollinations Granite)

- Dataset: `longmemeval_oracle.json` (500 questions total; this run is a 10-question stratified subset, not full LongMemEval-S).
- Model: `community/Brybod123/bryllm-granite-4.2` via Pollinations (non-reasoning 8B).
- Harness: `scripts/bench_longmemeval.py` (fresh DB per question, retain sessions, recall with decision model, reader LLM, judge LLM).
- Overall: **6/10 correct (60.0%)**; 8/10 completed (75.0% among completed); 2 errors.
- Abstention: 2/4 correct (50.0%); non-abstention: 4/6 correct (66.7%).

| Question | Type | Correct | Abstain | Facts | Summaries | Error |
|---|---|---|---|---|---|---|
| 0f05491a | knowledge-update | True | False | 19 | 2 | |
| 6aeb4375_abs | knowledge-update | True | True | 20 | 2 | |
| a346bb18 | multi-session | False | False | 21 | 2 | |
| eeda8a6d_abs | multi-session | True | True | 14 | 2 | |
| 7e00a6cb | single-session-assistant | True | False | 4 | 1 | |
| 09d032c9 | single-session-preference | False | None | 0 | 0 | RetainError: LLM call failed: Expecting ',' delimiter: line 217 column 6 (char 15977) |
| c8c3f81d | single-session-user | True | False | 3 | 1 | |
| bc8a6e93_abs | single-session-user | False | True | 9 | 1 | LLMError: LLM call failed: Extra data: line 1 column 29 (char 28) |
| gpt4_65aabe59 | temporal-reasoning | True | False | 14 | 1 | |
| gpt4_93159ced_abs | temporal-reasoning | False | False | 10 | 2 | |

Latency (ms): retain p50=55091.69 p95=169043.43; recall p50=6479.76 p95=16822.33; reader p50=7450.44; judge p50=6083.68.

## 2) 20-question stratified oracle subset (same model, current code)

- Dataset: `longmemeval_oracle.json`, deterministic stratified selection seed 20261225 (20 questions; still a subset, not full LongMemEval-S).
- Model: `community/Brybod123/bryllm-granite-4.2` via Pollinations, streaming SSE, max output tokens 16384.
- Overall: **12/20 correct (60.0%)**; 18/20 completed (66.7% among completed); 2 errors.
- Abstention: **8/8 correct (100.0%)**; non-abstention: **4/12 correct (33.3%)**.
- By type: knowledge-update 4/4; single-session-user 4/4; multi-session 2/4; temporal-reasoning 2/4; single-session-assistant 0/2; single-session-preference 0/2.
- Latency (ms): retain p50=69996.32 p95=143110.10; recall p50=6496.00 p95=8928.70; reader p50=4021.73 p95=12296.01; judge p50=3121.54 p95=3682.75.
- Totals: 32 sessions, 378 messages, 241 active facts, 30 active summaries.

| Question | Type | Correct | Abstain | Facts | Summaries | Error |
|---|---|---|---|---|---|---|
| 0f05491a | knowledge-update | True | False | 6 | 2 | |
| 6aeb4375_abs | knowledge-update | True | True | 21 | 2 | |
| a346bb18 | multi-session | False | False | 12 | 2 | |
| eeda8a6d_abs | multi-session | True | True | 15 | 2 | |
| 7e00a6cb | single-session-assistant | False | False | 3 | 1 | |
| 09d032c9 | single-session-preference | False | None | 0 | 0 | RetainError: LLM call failed: Expecting property name enclosed in double quotes: line 140 column 97 (char 9426) |
| c8c3f81d | single-session-user | True | False | 4 | 1 | |
| bc8a6e93_abs | single-session-user | True | True | 11 | 1 | |
| gpt4_65aabe59 | temporal-reasoning | False | True | 18 | 2 | |
| gpt4_93159ced_abs | temporal-reasoning | True | True | 9 | 2 | |
| 852ce960 | knowledge-update | True | False | 18 | 2 | |
| 2133c1b5_abs | knowledge-update | True | True | 20 | 2 | |
| 4adc0475 | multi-session | False | False | 40 | 2 | |
| e5ba910e_abs | multi-session | True | True | 15 | 2 | |
| 71a3fd6b | single-session-assistant | False | None | 0 | 0 | RetainError: LLM call failed: Invalid control character at: line 7 column 89 (char 1017) |
| 57f827a0 | single-session-preference | False | True | 6 | 1 | |
| f8c5f88b | single-session-user | True | False | 9 | 1 | |
| 19b5f2b3_abs | single-session-user | True | True | 7 | 1 | |
| cc6d1ec1 | temporal-reasoning | False | False | 19 | 2 | |
| gpt4_70e84552_abs | temporal-reasoning | True | True | 8 | 2 | |

Notes: the two errors are LLM-output JSON failures from the small 8B model (both during retain). The 20-question run used the current code (streaming SSE, max output tokens 16384, schema v4). The reader/judge is the same small 8B model, so non-abstention accuracy is weak; this is not a claim about a stronger reader.

## 3) 20-question stratified oracle subset — current LLM (TokenRouter DeepSeek)

- Dataset: `longmemeval_oracle.json`, deterministic stratified selection seed 20261225 (20 questions; still a subset, not full LongMemEval-S).
- Model: `deepseek/deepseek-v4.1-flash-1214-free` via `https://api.tokenrouter.com/v1` (current `~/.aesthezy/config.json` LLM; streaming SSE, thinking disabled). Decision model remains the fixed Pollinations `respan/span-01-lite`.
- Overall: **16/20 correct (80.0%)**; **20/20 completed**; 0 errors.
- Abstention: **8/8 correct (100.0%)**; non-abstention: **8/12 correct (66.7%)**.
- By type: knowledge-update 4/4; multi-session 4/4; single-session-user 4/4; temporal-reasoning 3/4; single-session-assistant 1/2; single-session-preference 0/2.
- Latency (ms): retain p50=54083.66 p95=103924.82; recall p50=6385.39 p95=8317.57; reader p50=5274.80 p95=15370.49; judge p50=6305.43 p95=20695.29.
- Totals: 32 sessions, 378 messages, 236 active facts, 29 active summaries.

| Question | Type | Correct | Abstain | Facts | Summaries | Error |
|---|---|---|---|---|---|---|
| 0f05491a | knowledge-update | True | False | 17 | 1 | |
| 6aeb4375_abs | knowledge-update | True | True | 13 | 2 | |
| a346bb18 | multi-session | True | False | 22 | 2 | |
| eeda8a6d_abs | multi-session | True | True | 10 | 2 | |
| 7e00a6cb | single-session-assistant | False | True | 1 | 1 | |
| 09d032c9 | single-session-preference | False | True | 7 | 1 | |
| c8c3f81d | single-session-user | True | False | 6 | 1 | |
| bc8a6e93_abs | single-session-user | True | True | 9 | 1 | |
| gpt4_65aabe59 | temporal-reasoning | True | False | 17 | 2 | |
| gpt4_93159ced_abs | temporal-reasoning | True | False | 15 | 2 | |
| 852ce960 | knowledge-update | True | False | 16 | 1 | |
| 2133c1b5_abs | knowledge-update | True | True | 18 | 1 | |
| 4adc0475 | multi-session | True | False | 15 | 2 | |
| e5ba910e_abs | multi-session | True | False | 14 | 2 | |
| 71a3fd6b | single-session-assistant | True | False | 7 | 1 | |
| 57f827a0 | single-session-preference | False | True | 5 | 1 | |
| f8c5f88b | single-session-user | True | False | 8 | 1 | |
| 19b5f2b3_abs | single-session-user | True | True | 6 | 1 | |
| cc6d1ec1 | temporal-reasoning | False | True | 17 | 2 | |
| gpt4_70e84552_abs | temporal-reasoning | True | True | 13 | 2 | |

Notes: this run used the current LLM config end-to-end (retain + reader + judge) with no env overrides; the 8B Granite run above is kept for comparison. Still a 20-question subset, not the full 500-question benchmark.

## 4) z.ai GLM streaming smoke test

- Model: `glm-4.7-flash` via `https://api.z.ai/api/paas/v4`, streaming SSE, thinking disabled.
- 1-question oracle smoke: **1/1 correct**; retain p50=25412.01 ms; recall=13866.25 ms; reader=1075.7 ms; judge=10003.35 ms.
- 10-question attempt was blocked by z.ai HTTP 429 code 1113: `Insufficient balance or no resource package. Please recharge.` (also observed code 1302 rate limit during rapid tests). No money was spent.

## 5) Full 500-question oracle benchmark — current LLM (baseline)

- Dataset: `longmemeval_oracle.json` (all 500 questions; 4 deterministic shards merged into `oracle_500_current_llm.jsonl`, verified 500 unique IDs, no missing/extra rows).
- Model: `deepseek/deepseek-v4.1-flash-1214-free` via `https://api.tokenrouter.com/v1` (current `~/.aesthezy/config.json` LLM; streaming SSE, thinking disabled). Decision model: fixed Pollinations `respan/span-01-lite`.
- Overall: **333/500 correct (66.6%)**; **478/500 completed (95.6%)**; **22 errors** (14 HTTP 429 rate-limit errors, 8 empty-content errors with `finish_reason=None`).
- Accuracy among completed: **333/478 = 69.7%**.
- Abstention: **26/30 correct (86.7%)**; non-abstention: **307/470 correct (65.3%)**.
- By type:
  - knowledge-update: 71/78 (91.0%)
  - single-session-user: 68/70 (97.1%)
  - single-session-assistant: 30/56 (53.6%)
  - single-session-preference: 12/30 (40.0%)
  - multi-session: 78/133 (58.7%)
  - temporal-reasoning: 74/133 (55.6%)
- Failure breakdown: 22 errors; **51 decision-model "rejected all candidates" failures** (49 non-abstention + 2 abstention); 82 wrong answers; 12 threshold abstentions.
- Latency (ms): retain p50=49462.6 p95=122994.1; recall p50=6390.5 p95=9091.1; reader p50=11081.9 p95=38034.0; judge p50=13934.5 p95=41994.6.
- Totals: 948 sessions, 10960 messages, 6885 active facts, 836 active summaries.
- Raw artifacts: `oracle_500_current_llm.jsonl`, `oracle_500_current_llm.report.json` (in the benchmark work directory; not committed).

The dominant failure mode was the decision model rejecting relevant candidates (49 non-abstention questions), followed by retrieval/extraction misses in multi-session, temporal, assistant, and preference questions.

## 6) Embedding providers added

Aesthezy now supports two embedding providers, selectable in TUI Settings or via `embedding.provider`:

- **Local** (default): `minishlab/blink-multilingual-64M-int8`, 256 dimensions, offline, no API key.
- **API**: `cohere/embed-v4.0` via `https://gen.pollinations.ai/v1/embeddings`, 256 dimensions (Matryoshka `dimensions: 256`), `input_type=query` for recall queries and `document` for stored facts/summaries; only the API key is configurable (`embedding.api_key` in `~/.aesthezy/config.json`, `embedding.remote.api_key` in DB, or `AESTHEZY_EMBEDDING_API_KEY`).

Switching providers triggers re-embedding in the TUI; CLI users can run `aesthezy reindex --reembed`. `doctor` reports the active provider and warns when the vector index was built with a different model. Live API smoke test: 1536-dim default, 256/512/1024/1536-dim `dimensions` supported, `input_type` accepts `query`/`document`; 256-dim cosine separation was stronger than local blink on the sanity pairs tested.

## 7) Code changes in this pass (R20–R23)

- **Decision model calibration (R23):** the fixed Respan `span-01-lite` judge now uses a relevance-grader prompt instead of the overly strict "directly answers" prompt; default `decision.noul_threshold` is 0.65, with a 0.15 threshold for recommendation/advice/tips queries. This targets the 49 non-abstention false abstentions in the full-500 baseline while keeping the tested abstention cases rejected.
- **LLM resilience (R23):** `chat_json` retries empty content with `finish_reason=None` (first retry switches to non-streaming), and 429/5xx retries now use jittered exponential backoff up to 6 retries; `chat_json_raw` (decision model) also retries 429/5xx/empty content.
- **Temporal recall (R23):** `recall(..., now=...)` and the benchmark pass the LongMemEval `question_date`; `parse_time_hint` now handles "N days/weeks/months/years ago", "past/last N units", "last Saturday", and related relative phrases.
- **Adaptive retrieval breadth (R23):** counting/ordering/temporal/multi-session questions retrieve up to 10 evidence items (rerank pool 30) instead of 5.
- **Extraction (R23):** retain prompt explicitly asks for concrete assistant recommendations/answers and implicit user preferences/constraints as attributed facts.
- **Embedding providers (R23):** local blink and hosted Cohere Embed v4 (`cohere/embed-v4.0`, 256 dims) selectable in TUI/CLI; `index.reembed`, `aesthezy reindex --reembed`, doctor checks, and model-mismatch guard.
- `LLMClient` SSE streaming (`stream: true`), parses `delta.content`/`reasoning_content`, fallback JSON responses; retry/backoff 429/5xx (2s → 5s → 10s → 20s → 40s); `llm.thinking` for z.ai/GLM; `max_output_tokens` default 16384 with auto-double up to 2 times capped 65536.
- TUI Settings: Streaming (SSE), Max tokens, Timezone, Review updates, Min confidence, Rebuild index, doctor; Audit tab undo; pending review filter/count; detail shows pending review.
- Schema v4 automatic migration: sources unique per session/actor, FTS triggers `AFTER UPDATE OF text`, `retain_ops` + `fact_revisions` undo journal, `pending_reviews` queue.
- Timezone config (`timezone`, `AESTHEZY_TIMEZONE`, IANA validation, `tzdata` on Windows) threaded through retain timestamps, LLM `valid_from`, `recall --as-of`, `forget --before/--after`.
- `aesthezy undo` / `Memory.undo()` reverses the last retain (deletes created facts/summaries, restores superseded rows + pinned/valid_to, restores merge text + embedding, cleans unreferenced sources/entities).
- `retain.review_updates` and `retain.update_min_confidence` route trusted update/merge to `pending_reviews`; approve applies supersede, reject keeps old memory.
- `aesthezy config`, `reindex`, `cleanup` (audit/cache/tombstones/revisions/resolved pending), `forget --dry-run`, `ingest --continue-on-error`, `recall --no-abstain`, merge identifier guard, doctor schema/timezone/pending checks.
- Tests: **174 passed** locally; CI GitHub Actions green on pushed commits.


## 8) Batch 0-5 reliability/semantics fixes (2026-12-27)

Applied the Stage 5d plan plus Stage 3e adjustments:

- **Test isolation:** autouse env fixture preserves real model dirs; FakeLLM accepts kwargs/validator; `test_e2e` PYTHONPATH; TUI tests skip when textual is absent.
- **Data safety:** index coverage/active-model inference/`vector.index_model`; reindex transaction + validation; forget strips shared sources instead of deleting facts; dedup trust matrix and first `mentioned_at`; secret redaction in `config list/get/set`.
- **LLM/embedding reliability:** `LLMTruncatedError`, finish_reason length doubling, provider-param cache keys, cache lookup before daily guard, validator-gated caching, ping audit `llm_ping` not counted; 402 contention-first classification with `EmbeddingContentionError`/`EmbeddingBillingError`; response_format fallback on invalid JSON; decision `temporal_threshold` and explicit-false preservation; summarize validator.
- **Harness/judge:** sorted-strata dev split (100 dev / 400 nondev), clause-aware abstention precheck, judge sample/tie errors, `.partial` resume, shard merge script, metadata (`packet_version`, `code_version`, `source_hash`, `config_hash`), regression gate with McNemar/bootstrap/metadata/dev exclusion.
- **Time semantics:** DST-safe `day_start`/`day_end`, `parse_ts_strict`, month/year parsing, timezone-aware `parse_time_hint`, benchmark UTC + inclusive `day_end` cutoff, owner-DB isolation guard, CLI `--as-of-exact`/`--now`.
- **Recall packet:** speaker/session derivation, `PACKET_VERSION="2"`, `item_token_cost` including `[core] `, header-aware token budget/truncation, zero-floor config preservation, read-only `access_count` guard.

Verification: full test suite **217 passed** (79s). Clean20 after fixes (2 judge samples, packet_version=2): **15/20 correct, 19 completed, 1 error (4adc0475 retain non-JSON), 0 judge errors**; after the response_format fallback fix 4adc0475 completes but is wrong (recall returned only 2 facts). Clean20 baseline before fixes was 16/20. Remaining failures: 09d032c9, 852ce960, 57f827a0, gpt4_70e84552_abs, 4adc0475. Owner DB unchanged (sha256 da11e9a62dcab535).


## 9) Final clean20 attempts and provider quota blocker (2026-12-27)

- After extraction prompt update (numbers, facts inside questions, knowledge-update amounts): clean20 run `clean20_after_fixes2` = 13/20, 17 completed, 3 errors; `852ce960` and `gpt4_70e84552_abs` fixed, but `7e00a6cb`/`gpt4_65aabe59` regressed and `4adc0475` still missed two assists.
- Final clean20 attempt `clean20_final` = 10/20, 15 completed, 5 retain errors + 1 judge error. All errors were the provider quota/abuse message: "Sorry, to prevent abuse of free resources, accounts that have not been recharged can only try 10 times... https://console.aihubmix.com/topup". The harness now detects this message and retries with backoff, but the free quota remains exhausted.
- Commits pushed: `ff8595f` (Batch 0-5 fixes, tests, docs) and `949f142` (extraction prompt + provider quota handling). Full 500 fresh paired baseline is blocked until quota resets, another free model/provider is chosen, or the owner approves spend.


## 10) Localhost provider clean20 result (2026-12-28)

- Provider: `http://127.0.0.1:8787/v1`, model `deepseek/deepseek-v4.1-flash-1214-ads` (no API key; owner asked to use it).
- Clean20 with 2 judge samples, `packet_version="2"`: **20/20 correct (100%)**, 20 completed, 0 errors, 0 judge errors; abstention 8/8, non-abstention 12/12; all question types 100%; judge agreement 1.0.
- Artifacts: `clean20_local.jsonl`, `clean20_local.report.json`.
- Latency: retain p50 190s / p95 459s; recall p50 9.2s; reader p50 14.3s; judge p50 10.3s. Facts total 1097 (vs 250 with Pollinations), so the localhost model extracts much more aggressively. Full 500 at this speed is ~60h; needs a faster provider or parallel shards.
