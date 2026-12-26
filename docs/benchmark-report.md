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

## 5) Code changes in this pass (R20–R22)

- `LLMClient` SSE streaming (`stream: true`), parses `delta.content`/`reasoning_content`, fallback JSON responses; retry/backoff 429/5xx (2s → 5s → 10s → 20s → 40s); `llm.thinking` for z.ai/GLM; `max_output_tokens` default 16384 with auto-double up to 2 times capped 65536.
- TUI Settings: Streaming (SSE), Max tokens, Timezone, Review updates, Min confidence, Rebuild index, doctor; Audit tab undo; pending review filter/count; detail shows pending review.
- Schema v4 automatic migration: sources unique per session/actor, FTS triggers `AFTER UPDATE OF text`, `retain_ops` + `fact_revisions` undo journal, `pending_reviews` queue.
- Timezone config (`timezone`, `AESTHEZY_TIMEZONE`, IANA validation, `tzdata` on Windows) threaded through retain timestamps, LLM `valid_from`, `recall --as-of`, `forget --before/--after`.
- `aesthezy undo` / `Memory.undo()` reverses the last retain (deletes created facts/summaries, restores superseded rows + pinned/valid_to, restores merge text + embedding, cleans unreferenced sources/entities).
- `retain.review_updates` and `retain.update_min_confidence` route trusted update/merge to `pending_reviews`; approve applies supersede, reject keeps old memory.
- `aesthezy config`, `reindex`, `cleanup` (audit/cache/tombstones/revisions/resolved pending), `forget --dry-run`, `ingest --continue-on-error`, `recall --no-abstain`, merge identifier guard, doctor schema/timezone/pending checks.
- Tests: **174 passed** locally; CI GitHub Actions green on pushed commits.
