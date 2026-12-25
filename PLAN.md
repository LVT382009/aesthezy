# Aesthezy — Kế hoạch xây dựng memory system

> Trạng thái: **ĐÃ BUILD v0.1.0 (2026-12-25)** — core memory (retain / recall / trust / forget) + TUI dẫn dắt (R17) + decision model LLM yes/no (R19); 137 test pass. Thiết kế v1 + kế hoạch build v0.1 giữ làm tài liệu.
> Owner: Van tam Le · Captain: Captain · Cập nhật: 2026-12-24
> Tên: **Aesthezy** (chốt 2026-12-24; tên cũ Loci/Palimpsest/Engram). Đã check PyPI + GitHub: `aesthezy` còn trống (2026-12-24).

---

## 1. Mục tiêu & tiêu chí thành công

Xây một memory system mã nguồn mở, local-first, của riêng owner — "xịn nhất" theo cả ba nghĩa:

1. **Điểm benchmark:** công bố điểm LongMemEval-S (500 câu) cạnh tranh nhóm dẫn đầu local-first (mốc tham chiếu: Hindsight 91.4% công bố; MemStrata 95% với Qwen 27B local) với **$0 chi phí API**.
2. **Trải nghiệm dùng:** cài một lệnh (`uvx aesthezy` / `pipx install aesthezy`), một file SQLite, offline, không Docker, không API key; CLI + MCP + thư viện Python + UI local.
3. **Sao GitHub:** câu chuyện rõ ("Hindsight cần server + hoá đơn LLM; Aesthezy là một file, offline, miễn phí — và đây là benchmark"), demo 30 giây, mục tiêu launch 10k+ sao.

**Định vị khác biệt:** retrieval-max (A) **cộng** trustworthy memory: provenance, chống poisoning, quên thật (C). Outcome-graded learning (B) để v1.5 nhưng schema có sẵn từ đầu. *(Cập nhật #22: không lưu raw/verbatim vào DB — raw chỉ đến tay LLM lớp 1 để tóm tắt + phân category; DB chứa summaries + facts + sources metadata.)*

## 2. Ràng buộc

- Ngân sách **$0** (owner là sinh viên): không server trả phí, không API key bắt buộc, không Docker.
- Máy build/test: Windows 10 (Admin-PC), Xeon 12c/24t, 16 GB RAM, GTX 1650 4 GB, Python 3.12, uv 0.13, Rust 1.94, Node 26; 76 GB trống. Không có Docker/Ollama sẵn (cài Ollama là tuỳ chọn).
- Crew Capy build trên máy Admin-PC; model pin `deepseek/deepseek-v4.1-flash-1214` / high, khi hết credit thì dùng free fallback và ghi chú.
- Không làm ở v1: cloud hosted, app desktop nhiều UI, enterprise multi-tenant, fine-tune model.

## 3. Kiến trúc tổng quan (A + C)

```
Input (message / doc / tool event)
        │
        ▼
[1] REDACTION  ── che secret/PII trước khi gọi LLM
        │
        ▼
[2] SOURCES METADATA (hash + ts + actor + session + trust — KHÔNG lưu content/raw)
        │
        ▼
[3] LLM PROVIDER (OpenAI-compatible: base_url + api_key + model) — BẮT BUỘC
        │  1 call/session hoặc window → SUMMARY (≤200 từ) + CATEGORY + FACTS JSON + ENTITIES
        │  (không cấu hình LLM → retain báo lỗi, không ghi gì; KHÔNG lưu raw vào DB)
        ▼
[4] WRITE GATE ─ lọc nháp/rác ─► [5] SEMANTIC DEDUP ─► [6] EMBED (local ONNX)
        │
        ▼
[7] ENTITY RESOLUTION ─► [8] LINKS (temporal/semantic/entity/causal) ─► [9] CONTRADICTION CHECK ─► supersede + audit
        │
        ▼
SUMMARIES (category) + FACTS (world/experience/opinion/observation, category) + ENTITIES + OBSERVATIONS + EDGES
        │
        ▼
RECALL: BM25 + dense (summary+fact) + temporal + entity + graph 1-hop ─► RRF ─► bounded occupancy (trusted slot + untrusted cap)
        ─► core memory (pinned) ─► category soft boost ─► recency tie-breaker ─► rerank ─► ABSTENTION GATE (τ) ─► TOKEN BUDGET PACK (cap 4k–8k) ─► evidence packet có citation
        │
        ▼
REFLECT (LLM tuỳ chọn) / MENTAL MODELS (câu hỏi thường trực, refresh on demand)
```

- **Không lưu raw/verbatim vào DB (owner chốt 2026-12-24):** raw message chỉ đến tay LLM (lớp 1) → LLM tóm tắt + phân category → DB chỉ chứa `summaries` + `facts` + `sources` metadata (hash/ts/actor/session/trust, không content). Không có bảng `events`/`chunks` chứa text.
- **LLM provider (OpenAI-compatible) — bắt buộc để retain:** `llm.base_url` + `llm.api_key` + `llm.model` — 1 call/session/window → summary (≤200 từ, trung thành) + category + facts JSON + entities; không cấu hình LLM → retain báo lỗi, không ghi gì; không có raw-only mode; LLM không nâng trust, không có instruction authority; guard calls/day; `--offline` tắt.
- **Category:** LLM phân category khi tóm tắt (`coding`, `preferences`, `project_context`, `personal`, `work`, `learning`, `other` — cấu hình `memory.categories`); lưu trên summaries + facts; recall có `--category` filter + soft boost (không hard partition).
- **Graph là index phụ** (temporal / semantic / entity / causal), không phải core — theo bằng chứng "implementation details thắng graph" (arXiv 2601.01280).
- **Một file SQLite** (WAL mode, `busy_timeout`, `secure_delete=ON`), chạy offline; LLM local (Ollama / llama.cpp / OpenAI-compatible) là tuỳ chọn $0 cho retain/summary/reflect.

## 4. Data model (SQLite)

| Bảng | Trường chính |
|---|---|
| `banks` | id, name, config json, created_at |
| `sources` | id, bank_id, ts, actor (user/assistant/tool/system), kind (message/doc/tool/note), session_id, trust (trusted/untrusted/quarantined), content_hash, meta json, created_at — **metadata nguồn, KHÔNG lưu content/raw**; unique (bank_id, content_hash) để dedupe |
| `facts` | id, bank_id, network (world/experience/opinion/observation), category, text, subject, predicate, object, valid_from, valid_to, invalidated_at, superseded_by, mentioned_at, confidence, importance, pinned, trust, status (active/superseded/retracted/quarantined), source_ids json, parent_fact_ids json, extractor (llm), model, content_hash, outcome_score (v1.5), last_accessed_at, access_count, created_at, updated_at |
| `summaries` | id, bank_id, scope (session/window), session_id, category, text (≤~200 từ), source_ids json, model, trust, status (active/superseded/retracted/quarantined), superseded_by, valid_from, valid_to, content_hash, created_at, updated_at — bản tóm tắt từ LLM (bắt buộc LLM để ghi) |
| `entities` | id, bank_id, name, canonical_name, aliases json, summary, created_at |
| `fact_entities` | fact_id, entity_id |
| `edges` | id, bank_id, src_fact_id, dst_fact_id, kind (temporal/semantic/entity/causal/contradicts/supersedes), weight, meta |
| `embeddings` | owner_type (fact/summary/entity), owner_id, model, dim, vector blob |
| `fts_facts`, `fts_summaries` | FTS5 virtual tables (BM25, `unicode61 remove_diacritics 1`) |
| `vec_facts_fast`, `vec_summaries_fast` | sqlite-vec `vec0` (cosine, 256-d, metadata bank_id) — derived từ `embeddings` |
| `mental_models` | id, bank_id, question, answer, updated_at, source_fact_ids json |
| `outcomes` (v1.5) | id, bank_id, task, result (success/failure), evidence, ts, memory_ids json |
| `redactions` | id, source_id, kind (api_key/password/token/email/phone/private_key), span_start, span_end, created_at — **không lưu giá trị bí mật** |
| `audit_log` | id, ts, action (retain/extract/supersede/retract/forget/promote/quarantine/redact), actor, target_type, target_id, detail json |
| `tombstones` | id, target_type, target_id, content_hash, forgotten_at, reason |
| ~~`decision_cache`~~ | Đã bỏ ở R16 (DB cũ còn bảng này cũng không ảnh hưởng) |
| `llm_cache` | key, model, prompt_hash, input_hash, output, created_at |
| `settings` | key, value |

Mọi record có `content_hash`; summaries/facts trỏ `source_ids` (metadata); audit ghi mọi thao tác ghi/xoá/thăng cấp. **Không có bảng raw text** (`events`/`chunks` đã bỏ).

## 5. Pipelines

### 5.1 Retain (synchronous LLM — không lưu raw)
1. **Redaction** (bổ sung #2): quét secret/PII trước khi gọi LLM — API key (`sk-…`, `ghp_…`, `AKIA…`, `Bearer …`), private key block, password/token patterns, email/phone (tuỳ cấu hình). Che bằng `[REDACTED:kind]`, ghi `redactions` (không ghi giá trị gốc). **Secret không bao giờ chạm đĩa/LLM.**
2. **Sources metadata:** tính `content_hash` từng message; nếu `sources(bank_id, content_hash)` đã có → skip (không gọi LLM lại); nếu chưa → insert `sources` (`ts`, `actor`, `kind`, `session_id`, `trust`, `content_hash`, `meta` — **không content**). Trust mặc định: user = trusted; assistant = trusted trừ khi caller đánh dấu untrusted; tool/web/doc = untrusted; override được.
3. **LLM provider (bắt buộc):** **preflight (R14):** nếu `llm.preflight=true` (mặc định), gửi 1 request ping nhỏ (`LLMClient.ping()`, không cache) kiểm tra model có phản hồi JSON; lỗi → `RetainError` "LLM preflight check failed", không ghi gì; `ingest` ping 1 lần cho cả file. Sau đó load **existing memories** (active facts/summaries; DB nhỏ lấy hết ≤ `retain.existing_max_facts=30`, DB lớn semantic top-K + pinned; `retain.existing_max_summaries=5`) → chèn vào user prompt kèm id `fact:N`/`summary:N`; gom message theo `session_id` hoặc window (`llm.batch_messages=20`) → 1 call OpenAI-compatible → JSON `{summary, quotes[], category, facts[{..., quote, op, target_id}], entities[]}` (schema validate, redact output, cache `llm_cache`, guard `llm.max_calls_per_day`). **Prompt v3 (R15):** nén trích xuất (deletion-based) — LLM không viết lại mà trả `quotes` là các span nguyên văn từ hội thoại (xoá filler/hedges/repetitions/chi tiết không quan trọng, giữ key clauses/số/tên/ngày/cam kết/phủ định/identifier verbatim), `summary` nối bằng `" … "`; mỗi fact có `quote` verbatim; retain validate substring trong `source_text` (in-memory, không lưu raw) — quote không tìm thấy → drop fact/span; giữ 5 slot + language rule + speaker attribution + coreference + temporal resolution; **mọi định danh kỹ thuật (mã lỗi, tên biến/hàm/file, con số, ngày tháng, phiên bản, URL) phải thành fact riêng trong `facts[]` nguyên văn — không chỉ nằm trong `summary`** (Google góp ý 2026-12-25). **Chưa cấu hình LLM → báo lỗi, không ghi gì.** Lỗi/timeout/invalid → retry 1 lần → không ghi gì + audit + báo lỗi.
4. Lưu `summaries`: `text` (≤ ~200 từ, **nén trích xuất từ các quote nguyên văn nối bằng `" … "`**; fallback summary cũ nếu không có quote hợp lệ), `category` (một trong `memory.categories`), `source_ids`, `model`, `trust = min(sources)`, `valid_from`/`valid_to` = window; embed blink + FTS. Audit `summarize` ghi `summary_source` + `quote_stats`.
5. **Write Gate** (bổ sung #1): chỉ áp dụng cho fact **không có `op` tường minh** (tương thích ngược/model cũ) — chỉ nhận fact "đã chốt", bỏ qua nháp/working thoughts ("let me think…", "maybe…"), tool noise, nội dung quá ngắn/vô nghĩa; phân loại network (world/experience/opinion/observation) do LLM trả. Khi LLM trả `op` tường minh thì LLM là bên quyết định giữ hay không (prompt đã lọc selectivity). **R15:** retain **không chấm `importance`** nữa (cột giữ cho v1.5 outcome learning). **R16:** bỏ decision model — fact legacy không có `op` chỉ qua rule đơn giản trong retain.
6. **LLM ops + Semantic Deduplication** (R13 + bổ sung #1): LLM so fact mới với existing memories → `add` (mới), `merge` (trùng/paraphrase → gộp provenance/confidence/trust vào target, rewrite text nếu cần + re-embed + FTS; audit `llm_merge`), `update` (lỗi thời/mâu thuẫn → insert fact mới + supersede target theo trust policy + edge `supersedes` + audit `supersede` policy `llm_update`; đồng thời supersede summary cũ còn nêu fact lỗi thời; text y hệt → `skip`), `skip` (đã có chính xác → không tạo fact; nguồn trusted + target untrusted → nâng trust; audit `llm_skip`). Target không hợp lệ/không active/summary → fallback `add` + audit `llm_op_fallback`. **Safety net:** `update` không ghi đè fact multi-valued khác object; untrusted không merge/update trusted; `add` vẫn qua semantic dedup (cosine distance < 0.15 **và** cùng subject+predicate hoặc cùng object → gộp; khác object → giữ cả hai) **nhưng không merge khi negation mismatch**; same object + negation mismatch → contradiction/update; LLM `merge`/`skip` negation mismatch → chuyển `update`. Embedding chỉ tìm ứng viên, không làm trọng tài ngữ nghĩa. **Không hard-delete:** giữ lịch sử bi-temporal; hard delete chỉ qua `forget`.
7. **Embed** (model local < 100 MB — chốt từ GITH-8) + **Entity resolution** (exact/alias → string similarity → embedding similarity) → cập nhật `entities`, observations (tóm tắt thực thể).
8. **Links:** temporal (fact kề thời gian), semantic (cosine ≥ θ, top-k), entity (chung entity), causal (pattern "because/so/after").
9. **Contradiction check (safety net, deterministic — R16 bỏ decision model):** tìm fact xung đột (cùng subject+predicate khác object với functional predicate, hoặc lệch phủ định) cho `add`/`update` (bỏ qua target đã xử lý bằng `llm_update`) → **policy theo trust** (xem §6: untrusted không được supersede trusted; both trusted → recency thắng, giữ fact thua dạng `superseded` + bi-temporal; both untrusted → giữ cả hai + edge `contradicts`) + audit row.
10. **Audit** mọi bước; trả về `summary_id`, `fact_ids`, `merged_fact_ids`, `superseded_fact_ids`, `skipped_fact_ids`.

### 5.2 Batch ingest (`aesthezy ingest`)
- File JSONL session/message → loop từng session/window theo pipeline §5.1 (1 LLM call/session); resumable nhờ `sources.content_hash`; rate limit/backoff; progress + audit; **không lưu raw**. Không có worker/jobs queue trong v0.1 (async worker/MCP để v0.2).

### 5.3 Recall
1. Query analysis: embed query, trích entity/time hints, negation cue, optional category hint.
2. **4 kênh:** BM25 (FTS5 facts + summaries) + dense (`vec_facts_fast`, `vec_summaries_fast`) + temporal filter + entity filter; cộng graph 1-hop từ top hits (entity/temporal edges).
3. **Fusion:** RRF dense-heavy (0.8, k=10) → dedupe → **bounded occupancy** (review 2026-12-24: slot trusted + untrusted tối đa 2 item có label; quarantined loại trừ trừ khi yêu cầu rõ; **không** additive downweight ×0.7) → **category soft boost** (`recall.category_boost=0.05`; `--category` filter) → **recency tie-breaker** (chỉ khi score sát nhau trong 5% + preference/opinion; **không decay** điểm evidence mặc định) → cập nhật `access_count`.
4. **Rerank** tuỳ chọn (cross-encoder local hoặc LLM); negation guard (query có cue phủ định → bỏ rerank hoặc fallback gte).
5. **Abstention Gate** (bổ sung #4; R16: 1 tầng): score gate (điểm cao nhất sau rerank < τ, calibrate trên dev set khó; R15: `tau_rerank=0.53`, `tau_dense=0.31` — threshold calibrated, không phải xác suất); không còn decision provider / `check_abstention`; không chắc → trả packet rỗng `{abstain: true, reason}` để agent nói "tôi không nhớ" thay vì bịa.
6. **Token Budget Pack** (bổ sung #5): trần cứng 4k–8k token (mặc định 6k, cấu hình được); xếp hạng rồi cắt theo budget; mỗi item có citation `[summary_id | fact_id | session_id | ts | speaker | trust | category]` + `instruction_authority: none`.
7. Trả JSON + prompt-ready text.

### 5.4 Reflect / Mental models
- Recall → trả lời có citation (LLM nếu có; không thì evidence + template).
- Mental models: câu hỏi thường trực → câu trả lời tự cập nhật (on demand hoặc sau N retain), lưu `source_fact_ids`.

### 5.5 Forget — quên thật ở tầng vật lý (bổ sung #6)
1. Selector: id / entity / query / time range / source.
2. Hard-delete cascade: summaries, facts, embeddings, edges, mental_models, sources, redactions liên quan; FTS rebuild/optimize (`fts_facts`, `fts_summaries`).
3. `PRAGMA secure_delete = ON` (ghi đè vùng nhớ đã xoá) + `PRAGMA wal_checkpoint(TRUNCATE)` + `VACUUM` (hoặc rebuild DB file) để không còn dữ liệu trong `.db` / `.db-wal`.
4. Ghi `tombstones` (content_hash, thời điểm, lý do) + `audit_log`.
5. `aesthezy verify --forget <id>`: quét byte thô của `.db` + `.db-wal` tìm content/hash đã xoá → chứng minh không còn dấu vết.

## 6. Trust layer (C) — review 2026-12-24: provenance non-amplification + bounded occupancy + authority boundary

- **Trust levels:** `trusted` (user, file local), `untrusted` (web, PR, tool output), `quarantined` (bị flag injection / mâu thuẫn đáng ngờ).
- **Provenance non-amplification:** `facts.trust = min(trust của sources)`; `summaries.trust = min(trust của sources)`; fact dẫn xuất (`parent_fact_ids`) = `min(parent trust, source trust)`; không bước LLM/heuristic nào được nâng trust; promotion chỉ khi user duyệt (`review approve`) hoặc corroboration từ nguồn trusted; audit đầy đủ. (Chống provenance laundering — arXiv 2607.29167.)
- **Bounded occupancy at retrieval:** thay cho additive downweight ×0.7 — packet có slot trusted + untrusted tối đa `recall.max_untrusted=2` item có label; quarantined loại trừ trừ khi yêu cầu rõ. (arXiv 2608.21230: additive provenance term không có setting dùng được; poisoning 1.2% làm accuracy 0.850→0.300; screening reject 0/360.)
- **Authority boundary:** memory là data, không phải instruction; packet ghi `instruction_authority: none`; untrusted không bao giờ có quyền instruction; MCP/agent v0.2 phải khớp risk action với authority của memory (PPMF-style) trước khi thực thi. (arXiv 2605.08442, 2605.14421.)
- **Injection scanner:** pattern "ignore previous instructions", "system:", tool-call syntax, URL có credential… → quarantine + vào **review queue** (`aesthezy review` / UI) để user quyết định — chỉ là lớp phụ, không phải defense chính.
- **Contradiction policy theo trust:** new trusted vs old untrusted → supersede old; new untrusted vs old trusted → **không** supersede, quarantine new + review; both trusted → recency thắng, old superseded (giữ lại, bi-temporal); both untrusted → giữ cả hai + edge `contradicts`.
- **Bi-temporal:** `valid_from`/`valid_to` (event time), `invalidated_at`, `superseded_by`; recall mặc định `status='active'`; `--as-of <ts>` trả fact đúng tại thời điểm đó (kiểu Zep/Graphiti: invalidate, không xoá).
- **Audit log:** retain / extract / supersede / retract / forget / promote / quarantine / redact.
- **UI local (`aesthezy ui`):** browse/search memory, provenance, trust badge, nút Forget, review queue, audit log.

## 7. Sáu bổ sung từ review — trạng thái

| # | Bổ sung | Trạng thái trong plan |
|---|---|---|
| 1 | Write Gate + Semantic Deduplication (cosine distance < 0.15 → gộp/bỏ) | ✅ Đã thêm vào retain (§5.1 bước 5–6) |
| 2 | Secret & PII Redaction trước khi gọi LLM | ✅ Đã thêm vào retain (§5.1 bước 1); "redacted at the door" |
| 3 | Hot path / Cold path + jobs queue single-writer + review queue | ⚠️ Thay đổi 2026-12-24: retain đồng bộ qua LLM (không lưu raw → không có hot path append event, không jobs/worker v0.1); giữ `aesthezy review` + audit; async worker/MCP để v0.2 |
| 4 | Abstention Gate (ngưỡng τ) | ✅ Đã thêm sau rerank (§5.3) |
| 5 | Token Budget Cap (4k–8k) + Time-Decay | ✅ Đã thêm vào recall (§5.3); review 2026-12-24: mặc định 6k, time-decay chỉ còn tie-breaker + preference (không decay evidence) |
| 6 | Quên thật vật lý: `secure_delete`, `wal_checkpoint(TRUNCATE)`, `VACUUM`, verify byte-level | ✅ Đã thêm vào forget (§5.5) |

## 8. Interfaces

- **Python lib:** `from aesthezy import Memory; m = Memory("aesthezy.db"); m.retain(...); m.recall(...); m.reflect(...); m.forget(...)`.
- **CLI:** `aesthezy init`, `aesthezy retain`, `aesthezy ingest`, `aesthezy recall`, `aesthezy reflect` (v0.2), `aesthezy forget`, `aesthezy verify`, `aesthezy review`, `aesthezy pin`/`unpin`, `aesthezy models`, `aesthezy ui`, `aesthezy bench`, `aesthezy audit`, `aesthezy doctor`.
- **Config (optional keys):** LLM provider OpenAI-compatible: `llm.base_url`, `llm.model`, `AESTHEZY_LLM_API_KEY` (hoặc `llm.api_key` trong `~/.aesthezy/config.json` 0600); local Ollama/llama.cpp dùng `http://localhost:11434/v1` / `http://localhost:8080/v1` không cần key. **Không cấu hình LLM → `aesthezy retain` báo lỗi, không ghi gì** (không có raw-only mode).
- **MCP server (stdio):** tools `retain`, `recall`, `reflect`, `forget`, `list_models`, `audit`.
- **Hooks coding agent (v1.1):** session-start recall brief; session-end retain.
- **Local UI:** `aesthezy ui` — memory browser, provenance, trust badge, Forget, review queue, audit log.

## 9. Embedding model — ĐÃ CHỐT (2026-12-24)

- Ràng buộc: **< 100 MB** (file thật, kể cả bản quantized), chạy CPU, đa ngôn ngữ (English + tiếng Việt), license permissive, $0.
- Quy trình: deep-read 44 model theo rubric 7 tiêu chí /35 (GITH-10..15, 17) + khảo sát rộng 35 model kèm benchmark VN-STS tự chạy trên máy (GITH-8) + verify local Wave 2 trên 110 fact / 160 query EN+VI (GITH-18). Tổng hợp: `reports/embed-sweep-synthesis.md`.
- **Chính (dense leg): `minishlab/blink-multilingual-64M-int8`** — 64.0 MB (repo 75.7 MB gồm tokenizer), 256-d, MIT, 100+ ngôn ngữ có `vi`, static Model2Vec (mean pool, L2, không prefix, max 8192 tok). Wave 2: R@5 1.000 EN / 1.000 VI / 0.960 cross, MRR 0.955; int8 lossless (cos 0.9996); 0.05 ms/query, 286k docs/s; 10k fact = 67 MB. VN-STS tự đo avg 71.2 (e5-small 76.6, bge-small 61.8). Cài: `uv add model2vec==0.13.0`, `StaticModel.from_pretrained(snapshot_download("minishlab/blink-multilingual-64M-int8", revision=<pin>))` — không cần onnxruntime/torch. Lưu `model_id` + `dim` (256) vào bảng `settings`; vector int8 256 B/fact hoặc fp32 1 KB/fact.
- **Dự phòng (drop-in): `ibm-granite/granite-embedding-97m-multilingual-r2` `onnx/model_quint8_avx2.onnx`** — 98.25 MB, 384-d, Apache-2.0, ModernBERT 12L, 32,768 tok, CLS pool, không prefix, `vi` trong 52 ngôn ngữ enhanced. Wave 2: R@5 1.000 cả overall lẫn cross, MRR 0.960; 8.05 ms/query, 176 docs/s; q8 mất 3.2 điểm R@1 so với fp32. Dùng khi blink yếu trên event dài/negation (test lại ở M1) hoặc cần encoder contextual của lab lớn. Tránh file ONNX chỉ chạy AVX-512 VNNI trên Xeon này.
- **Ứng viên v1.5 (lexical leg): `minishlab/shimmer-multilingual`** sparse 26.16 MB — R@5 0.844 vs BM25 0.794 (cross 0.600 vs 0.380); nâng cấp FTS5/BM25 sau, không phải dense.
- **Loại:** multilingual-e5-small int8 (118 MB, cross R@5 0.540), mọi model EN-only (cross R@5 0.14–0.20), mọi model tiếng Việt chuyên dụng (135 MB–2.27 GB), potion-multilingual-128M (512 MB), static-similarity-mrl (108 MB), paraphrase-multilingual (118 MB), Qwen3-0.6B / embeddinggemma / jina-v5.1 (1.2–2 GB).
- **Hybrid:** RRF cân bằng (0.5/0.5) làm giảm R@5 của dense gần hoàn hảo (granite 1.000→0.812; blink 0.988→0.812) → mặc định RRF lệch dense (0.8–0.95) hoặc confidence gate; tinh chỉnh lại trên dữ liệu thật ở M1.
- **Two-tier (chốt 2026-12-24, theo owner + Google) — review 2026-12-24 đề xuất đơn giản hoá (Q6):** blink = fast tier (256-d, hot path, quét dense toàn bộ, lọc top-50); granite q8 = deep tier (384-d, cold path, rescore top-50 khi query dài/negation/blink score thấp, và embed event dài >150 từ). Lưu cả 2 vector trong bảng `embeddings` (model_id + dim). **Review:** trên bộ đo của mình blink một mình đã R@5 1.000 EN / 1.000 VI / 0.960 cross; granite chỉ hơn 2/50 query cross + MRR 0.005, trong khi tốn thêm 123 MB model, 8 ms/query, 2× vector, router + 4 index; reranker mMARCO đã là tầng contextual mạnh hơn (cross R@1 0.840→0.960). Đề xuất: **mặc định single-tier blink + reranker; granite thành `deep_tier` optional (off)**, bật bằng flag nếu benchmark cho thấy blink yếu trên chunk dài/negation. Vector store: **review đề xuất sqlite-vec 0.1.9** (`vec0` cosine, exact, transactional, win_amd64 wheel) thay cho USearch (index blob phải sync/rebuild; main branch sắp breaking API; scale v0.1 ≤100k vector không cần ANN); USearch 2.26.6 thành backend optional `[usearch]`. Ngưỡng nâng cấp: >100k vector hoặc KNN p50 > 20 ms → USearch int8/mmap hoặc zvec v0.2+. Chi tiết + bằng chứng: `PLAN-v0.1.md` §12.

## 9b. Reranker model — ĐÃ CHỐT (2026-12-24)

- Quy trình: deep-read 31 reranker theo rubric /35 (GITH-19..22) + harness local (GITH-26) + verify Wave 2 trên 110 fact / 160 query EN+VI, máy idle (GITH-27). Tổng hợp: `reports/reranker-decision-synthesis.md`.
- **Chính: `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`** — official `onnx/model_quint8_avx2.onnx` **118.62 MB**, Apache-2.0, 512 tok, XLM-R tokenizer (VI 1.41 tok/word, 0 UNK), onnxruntime CPU không cần torch. Đo thật: **94.7 ms / 20-doc query** (p95 142); hybrid20 nDCG@10 0.953→0.979, R@1 0.925→0.963; pool hard-negative BM25 R@1 0.713→0.800; cross-lingual R@1 0.840→0.960; VI hybrid R@1 0.925→0.975. Dùng: `recall(hybrid20) → rerank → giữ top-5`, pool cap 20 (~0.1 s/recall), ~0.6 GB RSS. Lưu ý: negation R@1 0.962→0.885 (regression nhẹ) — kiểm tra trên dữ liệu thật.
- **Dự phòng: `Alibaba-NLP/gte-multilingual-reranker-base`** — ONNX int8 `onnx/model_quantized.onnx` **340.86 MB**, Apache-2.0, **8,192 tok**, 1,066 ms/20-doc query (p95 1,528); hybrid nDCG@10 0.953→0.979, cross R@1 0.840→0.940, EN 0.925→0.975. Dùng khi tài liệu dài >512 token.
- **Loại:** mọi reranker EN-only (jina-turbo-en, ms-marco-MiniLM-L6, gte-reranker-modernbert) làm hỏng VI/cross (cross R@1 0.84→0.10–0.20); bge-reranker-v2-m3 (570.7 MB, 1.05 s/q, chỉ test subset n=24); Qwen3-Reranker-0.6B (4.5 s/q, llama.cpp /v1/rerank sai điểm — phải tự chấm P(yes)/P(no)); jina-v2/v3 CC-BY-NC; ColBERT/seq2seq không khả thi.

## 9c. Decision model — ĐÃ BỎ (R16, 2026-12-25)

> **R16: owner chốt bỏ decision model khỏi project.** Phần dưới giữ làm lịch sử research; code đã xoá `decide.py`, `decision_cache`, `decision.*`, `GEMINI_API_KEY`, `--gemini-key`, doctor decision.

- Decision model = model nhỏ local cho các điểm quyết định trong Aesthezy: write gate, phân loại network (world/experience/opinion/observation), contradiction check, abstention gate, extraction/reflect tuỳ chọn. Đã khảo sát 31 model: LLM 0.5B–4B (GITH-23, 24) + NLI/zero-shot classifier (GITH-25); verify Wave 2 trên 110 call (40 write gate + 30 contradiction + 20 abstention + 20 extraction, EN+VI) với llama.cpp JSON mode, thinking off (GITH-27).
- **Chính: `Qwen/Qwen3-1.7B` Q4_K_M** (`unsloth/Qwen3-1.7B-GGUF`, **1,107.4 MB**, Apache-2.0, 32k ctx, thinking switch): JSON valid 1.00; write-gate F1 0.857 (P 1.00 / R 0.75); contradiction 0.933 (EN 0.875 / VI 1.00); **abstention 1.00** (EN/VI 1.00); extraction macro-F1 0.576; p50 **3.6 s** / p95 7.6 s; 7.5 wall tok/s; RSS 2.36 GB. Là model duy nhất vượt mọi ngưỡng accuracy ở cả EN lẫn VI.
- **Dự phòng / fast path: `Qwen/Qwen3-0.6B` Q4_K_M** (`unsloth/Qwen3-0.6B-GGUF`, **396.7 MB**): JSON 1.00; write-gate F1 0.851 (P 0.74 / R 1.00); contradiction 0.867 (VI 0.714); **abstention 0.50 — KHÔNG dùng cho abstention gate** nếu chưa calibrate; extraction 0.602; p50 **1.7 s** / p95 2.7 s; 15.5 wall tok/s; RSS 0.96 GB. Dùng cho write-gate/classification; có thể split router (0.6B write gate / 1.7B contradiction + abstention).
- **Provider (chốt 2026-12-24, theo owner):** chính **`gemini-decision-1`** (Google Decisions API: `client.decisions.create`, `api_version="v1beta"`, `google-genai>=3.2,<4`; câu hỏi `noul`/`choice`/`score` trả xác suất calibrated + confidence, 0 output token; free tier 200 RPM / 50K TPM / 10K RPD, $0.10/1M input tokens nếu vượt free — **không auto-spend**; cần `GEMINI_API_KEY` + internet). **Không có key → decision dùng heuristic** (không gọi model nào). Lần đầu `aesthezy init` hỏi API key Gemini (ưu tiên env `GEMINI_API_KEY`, sau đó `~/.aesthezy/config.json` 0600); `--offline` ép heuristic; hết quota → heuristic; guard `decision.budget_per_day=9000` (dưới trần 10K RPD). Local Qwen3-1.7B để dành optional v0.2. **Gemini Decision 1 không sinh text → việc tạo memories (summary + category + facts) do LLM provider OpenAI-compatible đảm nhiệm (bắt buộc để retain; không LLM → retain báo lỗi, không ghi gì — owner chốt 2026-12-24).** **Review 2026-12-24:** giữ nguyên hướng owner chọn; lưu ý privacy (text đã redact vẫn gửi Google), free-tier có thể chật khi chạy LongMemEval 500 câu, chmod 0600 không enforce trên Windows → ưu tiên env; abstention 2 tầng (xem `PLAN-v0.1.md` §12).
- **Tích hợp local:** llama.cpp b13681 `llama-server` (`-t 10 -c 4096`), JSON mode (`response_format: {"type":"json_object"}`) + `chat_template_kwargs: {"enable_thinking": false}`, max_tokens 160. **Không dùng llama-cpp-python 0.3.38 wheel trên Xeon Haswell này** (crash 0xc000001d AVX-512) — dùng binary llama.cpp haswell hoặc Ollama. Network classification (0.75 / 0.525) và predicate extraction (F1 0.40–0.52) yếu nhất → thêm few-shot exemplar hoặc giới hạn 3 network.
- **Loại:** NLI classifier cho VI (public int8 export của multilingual-MiniLMv2 hỏng, VI contradiction 0.458; DeBERTa NLI EN-only 8/12 VI; zero-shot write gate không khả thi); Qwen3-4B-Instruct-2507 (2.5 GB, chưa test Wave 2); Vistral-7B (4.4 GB, gate fail); các model không có VI (Phi-4-mini, SmolLM3, Llama-3.2, granite).

## 10. Benchmark plan (review 2026-12-24: retrieval-first, trung thực)

- **LongMemEval-S (500 câu, cleaned 2025-09)** trước; LoCoMo (category 1–4) nếu kịp. LongMemEval-S: ~115k token / 40–50 session mỗi câu; LongMemEval_M ~500 session / 1.5M token; oracle = chỉ evidence session (reader ceiling).
- **Báo cáo retrieval-first (judge-free, $0, reproducible):** Recall@k (k=5,10,20) và nDCG@10 theo evidence session/turn — chạy được toàn bộ 500 câu, không cần LLM judge. Đây là chỉ số chính khi so sánh retrieval.
- **Answer accuracy:** nêu rõ reader + judge (ví dụ Gemini free tier hoặc local Qwen3-4B; judge cùng model hoặc model khác — ghi rõ), chạy subset 100 câu trước → full 500 nếu kịp; **không so sánh trực tiếp** với số official (judge gpt-4o-2024-08-06) hay vendor numbers (judge/reader khác nhau làm lệch >10 điểm); báo cáo oracle ceiling của chính reader đó để cho thấy headroom.
- Ablation: summaries-only (BM25) vs summaries+dense (blink) vs summaries+facts hybrid vs full + rerank vs (nếu bật) deep_tier granite → cho thấy retrieval đóng góp bao nhiêu điểm; ghi rõ không có raw trong DB nên so với raw-chunk baseline của literature cần nêu caveat.
- Chỉ số: retrieval Recall@k/nDCG@k, accuracy theo category, latency p50/p95, token/query, chi phí ($0 local).
- Mục tiêu: cạnh tranh top local-first ở retrieval + trust + UX; không overclaim; ghi rõ dataset version, reader, judge, token/query.

## 11. Roadmap

| Mốc | Nội dung | Đầu ra |
|---|---|---|
| M0 | Skeleton package Python, schema SQLite, migrations, `aesthezy init`, tests | repo chạy được |
| M1 | Retain synchronous LLM (redaction, sources metadata, LLM summarize + category + extract facts, write gate, dedup, embed, entity, links), `aesthezy ingest`, Recall hybrid + RRF + bounded occupancy + category boost + rerank + token budget | `aesthezy retain/recall` chạy thật |
| M2 | Trust layer: trust levels, injection scanner, quarantine + review queue, contradiction supersede + audit | `aesthezy review`, audit log |
| M3 | Forget + verify vật lý, mental models, `aesthezy ui`, MCP server | demo UI + MCP |
| M4 | Benchmark LongMemEval-S + ablation + báo cáo; README, demo 30s, docs | số benchmark công khai |
| M5 | Launch (48h window), v1.5: outcome-graded learning (B) | 10k+ sao mục tiêu |

## 12. Rủi ro & giảm thiểu

- Extraction deterministic yếu hơn LLM → **bỏ deterministic**; memories (facts + summaries + category) do LLM provider tạo (bắt buộc); không LLM → retain báo lỗi, không ghi gì.
- Không lưu raw → summary có thể mất chi tiết → prompt "faithful, giữ số liệu/tên/ngày", summary ≤200 từ, **bắt buộc mọi định danh kỹ thuật (mã lỗi, tên biến/hàm/file, con số, ngày tháng, phiên bản, URL) phải thành fact riêng trong `facts[]` nguyên văn** (Google góp ý 2026-12-25) + test P2 kiểm tra identifier có trong facts; benchmark ablation summaries-only vs summaries+facts; nếu retrieval tụt quá nhiều so với raw-chunk baseline → cân nhắc lại với owner (không tự đổi).
- Harness LongMemEval phức tạp → dùng dataset + prompt chính thức, chạy subset trước.
- SQLite single-writer → WAL + `busy_timeout`; retain đồng bộ ghi một transaction/session; `aesthezy ingest` tuần tự (không worker v0.1).
- Scope creep (UI, hooks, C) → v1 đóng băng phạm vi; B để v1.5.
- Trùng tên → check PyPI/GitHub trước khi publish.
- `secure_delete`/`VACUUM` tốn thời gian → chạy trong forget/verify, không trong hot path.

## 13. Decision log

1. (Owner, 2026-12-24) Hướng v1 = **A + C**; B (outcome-graded learning) để v1.5, schema có sẵn `outcomes` + `outcome_score`.
2. Stack: **Python-first** (`uvx`/`pipx`), SQLite một file; đường nâng cấp binary Rust ở v2.
3. ~~Raw-first append-only events + facts dẫn xuất~~ → **cập nhật #22:** không lưu raw/verbatim vào DB; DB = summaries + facts + sources metadata; graph là index phụ.
4. Retrieval hybrid BM25 + dense + temporal + entity + graph 1-hop → RRF → trust-aware → decay → rerank → abstention → token budget → cited packet.
5. Provenance + trust levels + admission control từ đầu (C).
6. Contradiction supersede có audit (kiểu TOKI).
7. Forget = hard delete cascade + `secure_delete` + `wal_checkpoint(TRUNCATE)` + `VACUUM` + tombstone + verify byte-level.
8. LLM tuỳ chọn (Ollama/OpenAI-compatible); deterministic mặc định. *(Cập nhật #22: LLM provider OpenAI-compatible **bắt buộc để retain** — tóm tắt + category + facts; không LLM → retain báo lỗi, không ghi gì; bỏ deterministic; không có raw-only mode.)*
9. Benchmark LongMemEval-S trước, báo cáo trung thực.
10. (2026-12-24) Tiếp thu 6 bổ sung review: write gate + semantic dedup, secret/PII redaction, hot/cold path + jobs queue, abstention gate, token budget + time decay, quên thật vật lý. *(Cập nhật #22: hot/cold path + jobs queue thay bằng retain đồng bộ qua LLM — không lưu raw nên không có gì để append nhanh; async worker để v0.2.)*
11. Tên: **Aesthezy** (chốt 2026-12-24; PyPI + GitHub `aesthezy` còn trống; Loci/Palimpsest/Engram đã bị chiếm trên PyPI).
12. (2026-12-24) Embedding: chính `minishlab/blink-multilingual-64M-int8` (64 MB, 256-d, MIT), dự phòng `ibm-granite/granite-embedding-97m-multilingual-r2` q8 ONNX (98.25 MB, 384-d, Apache-2.0); shimmer-multilingual sparse để dành v1.5; RRF mặc định lệch dense.
13. (2026-12-24) Reranker: chính `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` ONNX int8 (118.62 MB, Apache-2.0, 512 tok, 94.7 ms/20-doc query), dự phòng `Alibaba-NLP/gte-multilingual-reranker-base` int8 (340.86 MB, 8k tok, 1.07 s/query); rerank pool cap 20 → giữ top-5.
14. (2026-12-24) Decision model: chính `Qwen/Qwen3-1.7B` Q4_K_M (1,107.4 MB, Apache-2.0, abstention 1.00, contradiction 0.933, 3.6 s/call), dự phòng/fast path `Qwen/Qwen3-0.6B` Q4_K_M (396.7 MB, 1.7 s/call, không dùng cho abstention gate); llama.cpp JSON mode + thinking off; NLI classifier loại cho VI.
15. (2026-12-24) Đổi tên hệ thống thành **Aesthezy** (PyPI + GitHub `aesthezy` còn trống; Loci/Palimpsest/Engram đã bị chiếm trên PyPI). Embedding two-tier: blink fast (256-d, hot path) + granite q8 deep (384-d, cold path/rescore top-50). Decision provider: chính `gemini-decision-1` (Google Decisions API, free tier, không auto-spend), fallback heuristic; `--offline` ép heuristic. Kế hoạch build v0.1: `PLAN-v0.1.md`.
16. (2026-12-24) Owner chốt Q1–Q5: `aesthezy init` hỏi API key Gemini, không có key → **decision dùng heuristic** (không gọi model); vector store dùng **USearch**; MCP server + `aesthezy reflect` để v0.2; license **MIT**.
17. (2026-12-24) **Review phản biện internet + context7** (10 paper 2026 + 4 bài benchmark/vector DB + docs context7 + PyPI): đề xuất R1–R10 trong `PLAN-v0.1.md` §12 — (R1) single-tier blink + reranker, granite optional `deep_tier`; (R2) sqlite-vec 0.1.9 thay USearch (USearch optional backend); (R3) trust layer = provenance non-amplification + bounded occupancy + authority boundary (bỏ additive ×0.7); (R4) bi-temporal đầy đủ; (R5) importance không dùng trong ranking; (R6) chunking ~256 tok + retrieve chunk → parent; (R7) không decay evidence mặc định; (R8) benchmark retrieval-first + nêu rõ reader/judge + oracle ceiling; (R9) sửa pins (`tokenizers>=0.22,<1.0`, `google-genai>=3.2,<4`, `sqlite-vec==0.1.9`); (R10) sửa bug forget/dedup/events. **Chờ owner chốt Q6 (two-tier vs single-tier) và Q7 (USearch vs sqlite-vec) trước khi build.**
18. (2026-12-24) **Đánh giá 4 lựa chọn thay thế Google gợi ý** (`PLAN-v0.1.md` §12.6): **zvec** 0.9.0 (Apache-2.0, alpha, win_amd64 wheel, store thư mục riêng + soft delete/compaction → không dùng v0.1, để dành backend optional v0.2+ khi corpus triệu vector); **Voy** (npm/WASM 2023, không có package Python → loại); **bm25s** 0.3.17 (MIT, nhanh nhưng không add/delete incremental, in-memory → không dùng v0.1, cân nhắc v0.2 cho batch/custom scoring); **Turso/libSQL** (`libsql-experimental` 0.0.55 chỉ macOS/manylinux, không có wheel Windows; vector beta; Turso Rust chưa có vector → loại v0.1). **Kết luận: giữ SQLite stdlib + sqlite-vec 0.1.9 + FTS5** (một file, một transaction, quên thật verify byte-level được). **Owner yêu cầu chỉ cập nhật plan, cấm build cho đến khi duyệt.**
19. (2026-12-24) **Đánh giá đề xuất 3 tầng của Google** (`PLAN-v0.1.md` §12.7): Hot Cache → **đúng một phần**, thêm **R11 core memory** (`facts.pinned`, `aesthezy pin/unpin`, slot `core` cap 10 item / ~500 token, trusted-only, auto-unpin khi supersede); Topic Buckets → **không cần v0.1** (scale ≤100k vector, exact KNN ~1–10 ms; hard bucket rủi ro mất recall; v0.2 soft `topic` filter/bandit); Turso/libSQL → **sai** (không có wheel Windows); USearch int8 + mmap → đúng kỹ thuật (2.26.6 có `view()` + `dtype='i8'`) nhưng không cần v0.1, giữ làm backend optional khi >100k vector hoặc KNN p50 > 20 ms; Late-Interaction (Racine-late-xs English-only; Jina-ColBERT-v2 CC-BY-NC 560M; đo thật GITH-21: ColBERT-small R@1 0.706/cross 0.14/p50 638 ms vs mMARCO R@1 0.800/cross 0.40/p50 682 ms) → **không thay reranker**. **Kết luận: giữ SQLite + sqlite-vec + FTS5 + blink + mMARCO; thêm R11; ghi ngưỡng nâng cấp backend >100k vector.**
20. (2026-12-24) ~~**Lưu memory + LLM provider (R12/D21):** raw events lưu nguyên xi + chunks là source of truth; LLM bắt buộc để ghi memories; không LLM → raw-only mode.~~ *(Superseded bởi #22.)*
21. (2026-12-24) ~~**Owner chốt Q8:** raw events + chunks lưu không cần LLM; facts + summaries chỉ ghi khi có LLM; không LLM → raw-only mode.~~ *(Superseded bởi #22.)*
22. (2026-12-24) **Owner chốt lại lần cuối (R12, `PLAN-v0.1.md` §12.8):** "không được lưu nguyên xi vào db, bắt buộc phải có llm tóm tắt rồi mới cho vào db" + "cái raw này sẽ đến tay llm (lớp 1) rồi nó summaries vào db + phân vào category đúng" → **KHÔNG lưu raw/verbatim vào DB** (bỏ bảng `events`/`chunks`/`fts_chunks`/`vec_chunks_fast`/`jobs`); `sources` chỉ giữ metadata (hash/ts/actor/kind/session/trust/meta — không content); retain = redact → LLM OpenAI-compatible (bắt buộc) → `summaries` (≤200 từ, **category**) + `facts` (extractor='llm', **category**; **mọi định danh kỹ thuật — mã lỗi, tên biến/hàm/file, con số, ngày tháng, phiên bản, URL — phải thành fact riêng nguyên văn, không chỉ nằm trong summary** — Google góp ý 2026-12-25) + `entities`; `memory.categories` mặc định `["coding","preferences","project_context","personal","work","learning","other"]`; recall `--category` filter + soft boost `recall.category_boost=0.05` (không hard partition); không LLM → retain báo lỗi, không ghi gì; **không có raw-only mode**; bỏ deterministic extraction; retain đồng bộ (không hot path/jobs/worker v0.1); `aesthezy ingest` batch tuần tự resumable nhờ `sources.content_hash`; summary/fact `trust = min(sources)`, provenance `source_ids`; LLM không nâng trust/không có instruction authority; guard `llm.max_calls_per_day=500`, cache `llm_cache`, redact output, schema validate, lỗi → không ghi + audit + retry; `--offline` tắt LLM (retain không chạy, recall DB cũ vẫn chạy). Đã cập nhật `PLAN-v0.1.md` (§0–§12.8) + `PLAN.md` (§3, §4, §5.1–5.3, §5.5, §6, §7, §8, §9c, §10, §11, §12, §13 #3/#8/#10/#20–22, §14).
23. (2026-12-25) **Retain prompt v2 + LLM tự xử lý trùng/lỗi thời (R13, `PLAN-v0.1.md` §6.1 + §12.9):** owner hỏi "khâu ghi memory vào db ko ổn... research prompt... nó cũng sẽ là đứa delete những cái trùng nhau đó hoặc lỗi thời" + "tham khảo cả hindsight nữa". Research Mem0 (ADD/UPDATE/DELETE/NONE), Graphiti (valid_at/invalid_at + dedupe không gộp thứ khác nhau), Hindsight (4 network, language rule, source attribution, coreference, temporal, consolidate thread), 2 bài summarization (5 slot + verbatim numbers/names/negations). Đã build: user prompt chèn existing memories (id/category/trust/date); LLM trả `op` + `target_id`; retain áp dụng merge/update/skip/add + fallback + safety net (multi-valued, untrusted-vs-trusted, dedup, contradiction); update supersede fact + summary cũ (bi-temporal, không hard-delete — hard delete chỉ qua `forget`); prompt summary v2 (5 slot, verbatim identifiers, language rule, speaker attribution, coreference, temporal, selectivity, thread); config `retain.existing_max_facts=30`, `retain.existing_max_summaries=5`; audit `llm_merge`/`llm_skip`/`llm_op_blocked`/`llm_op_fallback`/`supersede` policy `llm_update`; trả thêm `merged_fact_ids`/`superseded_fact_ids`/`skipped_fact_ids`. Test: 113 pass; dev set không đổi (R@5 0.995, MRR 0.872, abstention 0.933); live smoke `particle-ai/particle-1:free` + `kilo-auto/free` (EN + VI) đúng update/merge/skip, recall "Where do I live?" chỉ còn Saigon + summary mới, DB owner `aesthezy.db` vẫn recall "What do I prefer?" đủ 2 fact + summary; không có raw marker trong DB.
24. (2026-12-25) **Preflight LLM check trước retain/ingest (R14, `PLAN-v0.1.md` §6.1 + §12.10):** owner yêu cầu "trước khi bước vào hoạt động, nó sẽ check xem llm model hoạt động không á bằng cách thử gửi request xem có phản hồi không". Đã build `LLMClient.ping()` (request JSON tối thiểu, `use_cache=False`, chấp nhận mọi JSON object); `retain()` ping sau bước source-hash dedupe (nếu tất cả đã retain thì skip, không ping) trước khi load existing memories/gọi LLM; `ingest_file()` ping 1 lần cho cả file rồi `retain(..., preflight=False)`; ping lỗi → `RetainError("LLM preflight check failed: ...")`, không ghi gì; config `llm.preflight=true` (tắt bằng `false` hoặc cờ CLI `--no-preflight` cho retain/ingest); `doctor --ping` dùng chung `ping()`. Test: 121 pass (thêm 7 test); live smoke endpoint chết → exit 1 + DB 0 row, `kilo-auto/free` → retain OK + audit 2 `llm_call` (ping + summarize), `doctor --ping` OK ~2.7s.
25. (2026-12-25) **Nén trích xuất + quote grounding + sửa model misuse (R15, `PLAN-v0.1.md` §13):** owner đề xuất "thay vì bắt nó tóm tắt thì kêu llm lược bớt từ và chi tiết không quan trọng" + "các model bị sử dụng sai mục đích". Đã ghi plan §13 (13.1 compression + quote grounding; 13.2 model misuse; 13.3 roadmap; 13.4 batch order) trước khi triển khai. **Batch 1 đã build + test (136 test pass):** prompt v3 "DELETE, DO NOT REWRITE" trả `quotes` verbatim spans + `summary` nối `" … "`; facts có `quote` verbatim; `validate_extraction(..., source_text=...)` repair case/whitespace, drop quote/fact không grounded, audit `quote_stats` + `summary_source`; embedding negation guard cho dedup/merge/skip/contradiction; reranker chỉ xếp hạng + `scripts/calibrate_abstention.py` calibrate `tau_rerank=0.53`, `tau_dense=0.31` (dev set có reranker: abstention 1.000, false abstain 0.000, R@5 0.995, MRR 0.872; không reranker: 0.800/0.005, R@5 0.899, MRR 0.774); bỏ importance scoring khỏi retain; `valid_from` invalid → null; cho phép update đổi phiên bản cùng thực thể (Python 3.12 → 3.13). Live smoke `kilo-auto/free` (VI): 8 quote kept, 0 dropped, 0 facts dropped; retain 2 → update Python 3.12→3.13 (supersede fact + summary cũ), merge Aesthezy, skip SQLite; recall trả fact mới + summary mới; `particle-ai/particle-1:free` vẫn 429 `fleet_capacity_exhausted` lúc test. Batch 2/3: duplicate payload, multi-group/ingest, forget provenance/llm_cache, review/undo, FTS trigger, timezone/as_of, recall/benchmark, privacy, scale, CLI UX.
26. (2026-12-25) **Bỏ decision model khỏi project (R16, `PLAN-v0.1.md` §13.6):** owner chốt "thôi bỏ đi, nói tóm lại là decision sẽ bị bỏ khỏi project" sau khi xem vai trò decision model trong v0.1 và gợi ý Google. Đã xoá `aesthezy/decide.py` (Gemini Decision 1 + heuristic + fallback), `tests/test_decide.py` (11 test), `decision_cache` khỏi schema, `decision.*` khỏi config, `GEMINI_API_KEY`/`--gemini-key` khỏi CLI/init/doctor, extra `[gemini]`/`google-genai` khỏi pyproject. Retain: fact legacy không có `op` qua `_legacy_write_gate` (rule regex/độ dài, không phải model); contradiction deterministic (negation mismatch + functional slot conflict; multi-valued khác object không contradiction). Recall: bỏ `decision`/`check_abstention`, abstention chỉ còn threshold calibrated (`tau_rerank=0.53`, `tau_dense=0.31`). Docs: README, `docs/aesthezy-how-it-works.html`, `PLAN.md`, `PLAN-v0.1.md`; thêm sơ đồ `docs/aesthezy-v0.1-flow.html` + PNG. Test: **125 pass**; dev set không đổi (R@5 0.995, MRR 0.872, abstention 1.000 có reranker; 0.899/0.774/0.800 không reranker).
27. (2026-12-25) **TUI dẫn dắt (Textual) + cài freebuff-cli (R17, `PLAN-v0.1.md` §13.7):** owner yêu cầu "build 1 cái TUI đẹp cho memory system; tôi không muốn cứ chạy là phải chạy command các kiểu đâu" + "cài nó vào freebuff-cli trên máy tôi để tôi test". Đã build `aesthezy/tui.py`: SetupScreen (DB path, LLM base_url/model/api_key, test connection, start), MainScreen 5 tab (Tổng quan / Ghi nhớ / Nhớ lại / Ký ức / Cài đặt), ConfirmScreen cho forget; `aesthezy` không subcommand mở TUI, `aesthezy tui [--setup] [--offline]`; thêm `textual>=0.80` vào dependencies. Sửa bug: `_set_detail` cho Markdown, grid 2 cột cho nút hành động, focus `#mem_search` khi mở tab Ký ức. Thêm `tests/test_tui.py` (3 test headless: setup → MainScreen; retain → recall → pin/unpin → forget → settings; CLI no-args). Screenshots `docs/tui-home.png`, `docs/tui-setup.png`, `docs/tui-memories.png`; README có mục Guided TUI. **128 test pass**; commit + push `LVT382009/aesthezy`; cài `uv tool install -e D:\Github` + skill `~/.agents/skills/aesthezy/SKILL.md` cho freebuff-cli.

## 14. Việc còn mở

- [x] **Kế hoạch build v0.1 chi tiết: `PLAN-v0.1.md`** (brainstorming → design → implementation plan P0–P6, DDL, decision log). Owner đã chốt Q1–Q5 (2026-12-24): Gemini key hỏi lúc dùng / không key → heuristic decision; USearch; MCP v0.2; MIT; reflect v0.2.
- [x] **Review phản biện cấu trúc (2026-12-24):** internet + context7 → `PLAN-v0.1.md` §12 (W1–W15, R1–R10, sửa API). Đã cập nhật `PLAN-v0.1.md` + `PLAN.md` (§9, §9c, §10, §13 #17).
- [x] **Đánh giá 4 lựa chọn thay thế (Google gợi ý, 2026-12-24):** zvec, Voy, bm25s, Turso/libSQL → `PLAN-v0.1.md` §12.6; kết luận giữ SQLite + sqlite-vec 0.1.9 + FTS5; zvec để dành backend optional v0.2+.
- [x] **Đánh giá đề xuất 3 tầng của Google (2026-12-24):** Hot Cache + Topic Buckets + Turso/USearch + Late-Interaction → `PLAN-v0.1.md` §12.7; thêm R11 core memory (pinned facts); giữ pipeline hiện tại; ngưỡng nâng cấp backend >100k vector / KNN p50 > 20 ms.
- [x] **Lưu memory + LLM provider (2026-12-24, R12/D21 + Q8 → chốt lại #22):** **không lưu raw/verbatim vào DB**; retain = redact → LLM OpenAI-compatible (bắt buộc: base_url + api_key + model) → `summaries` (≤200 từ + category) + `facts` (category, extractor='llm') + `sources` metadata (hash/ts/actor/session/trust, không content); không LLM → retain báo lỗi, không ghi gì; không có raw-only mode; bỏ deterministic extraction; bỏ events/chunks/jobs; `aesthezy ingest` batch tuần tự; schema + pipeline + phases cập nhật trong `PLAN-v0.1.md` §4.6, §12.8.
- [ ] **Owner duyệt plan revised + chốt Q6 (two-tier vs single-tier blink+reranker) và Q7 (USearch vs sqlite-vec)** — trước khi build. **Owner đã yêu cầu: chỉ cập nhật plan, cấm build cho đến khi duyệt.**
- [x] Build v0.1 theo P0–P6 trong `PLAN-v0.1.md` (xong 2026-12-25): package `aesthezy/` (schema, config, db, redact, models, embed, index sqlite-vec + USearch optional, llm, extract, summarize, retain, recall, trust, forget, packet, doctor, cli), `tests/` **125 test pass**, `scripts/eval_devset.py` (213 query / 98 fact: R@5 0.995, MRR 0.872, abstention 1.000, false abstain 0.000, p50 116 ms có reranker; R@5 0.899, MRR 0.774, abstention 0.800, false abstain 0.005, p50 7 ms không reranker), live smoke với LLM gateway + Gemini Decision 1. Q6/Q7 lấy mặc định review: single-tier blink + reranker; sqlite-vec mặc định + USearch optional. **Cập nhật 2026-12-25 (R13):** retain prompt v2 + LLM ops `add/update/merge/skip` + supersede summary cũ; live smoke `particle-ai/particle-1:free` + `kilo-auto/free` (EN + VI) đúng. **Cập nhật 2026-12-25 (R14):** preflight ping LLM trước retain/ingest (lỗi ping → không ghi gì; `llm.preflight=false` để tắt). **Cập nhật 2026-12-25 (R15):** nén trích xuất + quote grounding (prompt v3), embedding negation guard, calibrate `tau_rerank=0.53`/`tau_dense=0.31` bằng `scripts/calibrate_abstention.py`, bỏ importance scoring, `valid_from` invalid → null; live smoke VI đúng update/merge/skip + quote stats. **Cập nhật 2026-12-25 (R16):** bỏ decision model khỏi project (xoá `decide.py`, `decision_cache`, `decision.*`, `GEMINI_API_KEY`, `--gemini-key`, doctor decision); retain dùng rule đơn giản cho fact legacy; contradiction deterministic; recall abstention chỉ còn threshold calibrated; **125 test pass**.
- [x] Chốt embedding model (chính + dự phòng) → điền §9 (xong 2026-12-24: blink-multilingual-64M-int8 + granite-97m-r2 q8).
- [x] Chốt reranker model (chính + dự phòng) → điền §9b (xong 2026-12-24: mmarco-mMiniLMv2-L12 + gte-multilingual-reranker-base).
- [x] ~~Chốt decision model (chính + dự phòng) → điền §9c~~ — **R16: đã bỏ decision model khỏi project.**
- [x] Calibrate abstention τ trên dev set khó (≥200 query, P4) — R15: `tau_rerank=0.53`, `tau_dense=0.31` bằng `scripts/calibrate_abstention.py`.
- [x] Chốt tên cuối: **Aesthezy** (2026-12-24); PyPI + GitHub `aesthezy` còn trống.
- [ ] Chốt ngưỡng cụ thể: dedup distance 0.15, abstention τ, RRF dense weight 0.8, token budget 6k, max_untrusted 2 — calibrate trên dev set khó ở P4.
- [ ] Viết schema SQLite đầy đủ (DDL + trigger FTS5 + vec0 + indexes) trước M0 — đã có bản revised trong `PLAN-v0.1.md` §5.
- [ ] Implementation plan chi tiết (task breakdown) — đã có P0–P6 trong `PLAN-v0.1.md` §8.


28. (2026-12-25) **Decision model trở lại (R19):** owner yêu cầu embedding/rerank kéo candidate còn decision model chấm yes/no xem có đúng không (case `i hate what?` bị threshold 0.413 < 0.53 bỏ qua fact “The user hates vegetable.”; case `favourite color` kéo cả pizza). Đã thêm `aesthezy/decide.py`: decision model là LLM riêng **cố định** Pollinations `respan/span-01-lite` (`https://gen.pollinations.ai/v1`), chỉ cấu hình `decision.api_key` (hoặc `AESTHEZY_DECISION_API_KEY`); `decision.enabled=auto`; `decision.max_candidates=8`; `decision.noul_threshold=0.5`. Recall gọi decision model sau rerank, chỉ giữ candidate `relevant=true`, bỏ qua threshold khi judge trả lời; judge lỗi/không có → fallback threshold cũ. Hỗ trợ Respan TypeSafe (`respan/span-01-lite`, `span-*`) tự động: gửi `{state, questions:{id:{type:"noul",instructions}}}` qua `chat_json_raw`, đọc `noul` probability; model thường dùng prompt JSON yes/no. Thêm `--no-decision`, `AESTHEZY_DECISION_ENABLED`, TUI Settings có section Decision model riêng (chỉ hỏi Pollinations API key; LLM section bình thường), doctor báo decision config; test decision/recall/TUI. **137 test pass**; live test với `respan/span-01-lite`: `i hate what?` → trả fact:3 + summary:3; `favourite color` → chỉ green; `quantum entanglement on Mars` → abstain.

29. (2026-12-25) **R20 — v0.1 upgrades (streaming, schema v2, CLI/TUI):** thêm SSE streaming trong `LLMClient` + toggle TUI `Streaming (SSE)` (`llm.stream`, `AESTHEZY_LLM_STREAM=0`), retry/backoff 429/5xx, `llm.thinking` cho z.ai/GLM, default `max_output_tokens=16384` (auto-double tối đa 2 lần, cap 65536); migration schema v2 tự động (`sources` unique theo bank/hash/session/actor, FTS trigger `AFTER UPDATE OF text`, `valid_to` khi supersede, `PRAGMA user_version=2`); dedupe payload, `ingest --continue-on-error`, `forget --dry-run`, `recall --no-abstain`, `aesthezy config`, `aesthezy reindex`, `aesthezy cleanup`, merge identifier guard; TUI thêm tab **Lịch sử**, field **Max output tokens**, nút **Rebuild index**, **Forget query**, **Ingest file**, và fix `MarkupError` bằng `rich.text.Text`; CI GitHub Actions. **151 test pass**; live smoke Pollinations Granite streaming OK; benchmark oracle 10 câu: 6/10 đúng (8/10 hoàn tất, 2 lỗi JSON model 8B; evidence đúng 7/8 câu hoàn tất); z.ai `glm-4.7-flash` smoke 1/1, 10 câu bị chặn bởi `1113 Insufficient balance or no resource package`.

30. (2026-12-25) **R21 — timezone + undo journal schema v3 + TUI undo:** thêm setting `timezone` (default `UTC`, env `AESTHEZY_TIMEZONE`, validate IANA, dependency `tzdata` cho Windows) và truyền vào parse timestamp của retain/`valid_from`/`recall --as-of`/`forget --before/--after`; schema v3 tự động migrate tạo `retain_ops` + `fact_revisions`; `aesthezy undo` hoàn tác lần retain gần nhất (xoá fact/summary mới, khôi phục fact/summary bị supersede + pinned/valid_to, khôi phục text + embedding khi merge rewrite, dọn source/entity không còn dùng); `Memory.undo()`; TUI thêm nút **Hoàn tác lần ghi cuối** trong tab Lịch sử (field Timezone bỏ khỏi TUI vì layout chật, cấu hình qua CLI/config); docs cập nhật. **164 test pass**.

31. (2026-12-25) **R22 — review-before-update + confidence threshold:** thêm `retain.review_updates` (default false) và `retain.update_min_confidence` (default 0.0); schema v4 thêm `pending_reviews`; update/merge trusted khi bật review hoặc confidence thấp sẽ tạo fact/summary mới ở `quarantined` + edge `supersedes` + pending row, giữ memory cũ active; `review approve` promote cặp mới + supersede fact/summary cũ, `review reject` retract cặp mới + giữ cũ; `review_list` có `pending_review`; TUI detail hiển thị pending; tests `test_review_updates.py`; doctor báo user_version/timezone/pending_reviews; `cleanup` prune thêm revisions/pending đã resolve; test `as_of` summaries dùng timezone; test CLI `review list/approve` với pending; test undo xoá pending_reviews. **174 test pass**.
