"""Hard dev-set evaluation for Aesthezy recall (P4 calibration).

Generates a deterministic 200-query dev set (EN, VI, VI without diacritics, cross-lingual,
negation, multi-hop, near-duplicate, unanswerable), seeds a temp DB with facts + blink
embeddings (no LLM needed), runs recall with/without the mMARCO reranker, and reports
Recall@5, MRR, abstention accuracy and latency.

Usage: python scripts/eval_devset.py [--no-rerank] [--json]
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import tempfile
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aesthezy import db, index  # noqa: E402
from aesthezy.embed import get_embedder, get_reranker  # noqa: E402
from aesthezy.recall import recall  # noqa: E402

RNG = random.Random(20261225)

PROJECTS = [
    ("Aesthezy", "Python 3.12", "retain.py", "2026-12-24", "Van"),
    ("Nimbus", "Rust 1.94", "router.rs", "2026-11-02", "Lan"),
    ("Orchid", "Go 1.27", "server.go", "2026-10-15", "Minh"),
    ("Quartz", "TypeScript 5.9", "index.ts", "2026-09-08", "Hoa"),
    ("Falcon", "Java 21", "Main.java", "2026-08-19", "Duc"),
    ("Beacon", "C++ 20", "engine.cpp", "2026-07-30", "An"),
    ("Lumen", "Kotlin 2.2", "app.kt", "2026-06-11", "Binh"),
    ("Cedar", "Swift 6", "view.swift", "2026-05-22", "Chi"),
    ("Harbor", "Elixir 1.18", "worker.ex", "2026-04-03", "Dung"),
    ("Maple", "Ruby 3.4", "task.rb", "2026-03-14", "Giang"),
]

CITIES = [
    ("Hanoi", "2026-01-12", "cà phê sữa"),
    ("Saigon", "2026-02-23", "trà đào"),
    ("Da Nang", "2026-03-05", "trà xanh"),
    ("Hue", "2026-04-16", "cà phê đen"),
    ("Can Tho", "2026-05-27", "nước dừa"),
    ("Hai Phong", "2026-06-08", "trà sen"),
    ("Vinh", "2026-07-19", "nước mía"),
    ("Nha Trang", "2026-08-30", "sinh tố bơ"),
]

SKILLS = [
    ("Rust", "cargo 1.94.1", "sách The Rust Book"),
    ("SQLite", "sqlite-vec 0.1.9", "tài liệu chính thức"),
    ("machine learning", "PyTorch 2.9", "khóa học Coursera"),
    ("Japanese", "Anki 25.02", "flashcard mỗi ngày"),
    ("system design", "DDIA 2nd edition", "bài tập vẽ kiến trúc"),
    ("Vietnamese", "tiếng Việt", "giải thích bằng tiếng Việt"),
    ("data structures", "LeetCode 2026", "luyện 2 bài mỗi ngày"),
    ("Docker", "Docker Desktop 4.40", "docker compose"),
]

COMPANIES = [
    ("FPT Software", "backend engineer", "2026-12-31"),
    ("VNG", "data engineer", "2026-11-15"),
    ("VinAI", "ML engineer", "2026-10-20"),
    ("Grab", "platform engineer", "2026-09-25"),
    ("Shopee", "site reliability engineer", "2026-08-30"),
    ("Zalo", "mobile engineer", "2026-07-05"),
]

PREFERENCES = [
    ("dark mode", "light mode"),
    ("tea", "coffee"),
    ("Vietnamese explanations", "English-only answers"),
    ("short answers", "long essays"),
    ("vim keybindings", "mouse-driven editors"),
    ("local-first tools", "cloud-only tools"),
    ("morning workouts", "evening workouts"),
    ("spicy food", "sweet food"),
]


def strip_diacritics(text: str) -> str:
    text = text.replace("đ", "d").replace("Đ", "D")
    return "".join(ch for ch in unicodedata.normalize("NFD", text) if unicodedata.category(ch) != "Mn")


def build_facts() -> list[dict]:
    facts: list[dict] = []

    def add(text: str, lang: str, topic: str, key: str, group: str) -> None:
        facts.append({"text": text, "lang": lang, "topic": topic, "key": key, "group": group})

    for name, tech, fname, date, owner in PROJECTS:
        add(f"The project {name} uses {tech} and its main file is {fname}. The milestone review is scheduled for {date} and the owner is {owner}.", "en", "coding", f"proj:{name}:en", "en")
        add(f"Dự án {name} sử dụng {tech} và tệp chính là {fname}. Buổi đánh giá cột mốc được lên lịch vào ngày {date} và người phụ trách là {owner}.", "vi", "coding", f"proj:{name}:vi", "vi")
    for city, date, drink in CITIES:
        add(f"The user lives in {city} and their birthday is {date}. Their favorite drink is {drink}.", "en", "personal", f"city:{city}:en", "en")
        add(f"Người dùng sống ở {city} và sinh nhật của họ là ngày {date}. Đồ uống yêu thích của họ là {drink}.", "vi", "personal", f"city:{city}:vi", "vi")
    for skill, tool, style in SKILLS:
        add(f"The user is learning {skill} with {tool} and prefers {style}.", "en", "learning", f"skill:{skill}:en", "en")
        add(f"Người dùng đang học {skill} với {tool} và thích {style}.", "vi", "learning", f"skill:{skill}:vi", "vi")
    for company, role, date in COMPANIES:
        add(f"The user works at {company} as a {role}. The current deadline is {date}.", "en", "work", f"work:{company}:en", "en")
        add(f"Người dùng làm việc tại {company} với vai trò {role}. Hạn chót hiện tại là ngày {date}.", "vi", "work", f"work:{company}:vi", "vi")
    for like, dislike in PREFERENCES:
        add(f"The user prefers {like} and dislikes {dislike}.", "en", "preferences", f"pref:{like}:en", "en")
        add(f"Người dùng thích {like} và không thích {dislike}.", "vi", "preferences", f"pref:{like}:vi", "vi")
    # Near-duplicate pairs: same slot, different object.
    for i, (like, dislike) in enumerate(PREFERENCES[:6]):
        add(f"The user prefers {like} over {dislike} when working late at night.", "en", "preferences", f"near:{like}:en", "near")
        add(f"The user prefers {dislike} over {like} when working early in the morning.", "en", "preferences", f"near:{dislike}:en", "near")
    # Negation facts.
    for i, (name, tech, *_rest) in enumerate(PROJECTS[:6]):
        add(f"The project {name} does not use Docker and never deploys on Fridays.", "en", "coding", f"neg:{name}:en", "neg")
    return facts


def build_queries(facts: list[dict]) -> list[dict]:
    by_key = {f["key"]: f for f in facts}
    queries: list[dict] = []

    def add(q: str, expected: list[str], group: str, answerable: bool = True) -> None:
        queries.append({"query": q, "expected": expected, "group": group, "answerable": answerable})

    # EN single-fact queries (60)
    for name, tech, fname, date, owner in PROJECTS:
        add(f"Which technology does the project {name} use?", [f"proj:{name}:en"], "en")
        add(f"What is the main file of {name}?", [f"proj:{name}:en"], "en")
        add(f"When is the milestone review for {name}?", [f"proj:{name}:en"], "en")
    for city, date, drink in CITIES:
        add(f"Where does the user who likes {drink} live?", [f"city:{city}:en"], "en")
        add(f"What is the birthday of the user living in {city}?", [f"city:{city}:en"], "en")
    for skill, tool, style in SKILLS:
        add(f"Which tool is the user using to learn {skill}?", [f"skill:{skill}:en"], "en")
    for company, role, date in COMPANIES:
        add(f"Where does the user work as a {role}?", [f"work:{company}:en"], "en")
    for like, dislike in PREFERENCES:
        add(f"What does the user prefer instead of {dislike}?", [f"pref:{like}:en"], "en")
    # VI queries (40)
    for name, tech, fname, date, owner in PROJECTS:
        add(f"Dự án {name} sử dụng công nghệ gì?", [f"proj:{name}:vi"], "vi")
        add(f"Tệp chính của dự án {name} là gì?", [f"proj:{name}:vi"], "vi")
    for city, date, drink in CITIES:
        add(f"Người dùng thích {drink} sống ở thành phố nào?", [f"city:{city}:vi"], "vi")
        add(f"Sinh nhật của người dùng sống ở {city} là ngày nào?", [f"city:{city}:vi"], "vi")
    for skill, tool, style in SKILLS:
        add(f"Người dùng đang học {skill} bằng công cụ nào?", [f"skill:{skill}:vi"], "vi")
    for company, role, date in COMPANIES:
        add(f"Người dùng làm việc tại công ty nào với vai trò {role}?", [f"work:{company}:vi"], "vi")
    # VI without diacritics (20)
    for name, tech, fname, date, owner in PROJECTS[:10]:
        add(strip_diacritics(f"Dự án {name} sử dụng công nghệ gì?"), [f"proj:{name}:vi"], "vi_nodiac")
    for city, date, drink in CITIES[:10]:
        add(strip_diacritics(f"Người dùng thích {drink} sống ở thành phố nào?"), [f"city:{city}:vi"], "vi_nodiac")
    # Cross-lingual (20): EN query -> VI fact, VI query -> EN fact
    for name, tech, fname, date, owner in PROJECTS[:10]:
        add(f"Which technology does the project {name} use?", [f"proj:{name}:vi"], "cross")
    for city, date, drink in CITIES[:10]:
        add(f"Người dùng thích {drink} sống ở thành phố nào?", [f"city:{city}:en"], "cross")
    # Negation (15)
    for name, tech, *_rest in PROJECTS[:6]:
        add(f"Does the project {name} use Docker?", [f"neg:{name}:en"], "negation")
    for like, dislike in PREFERENCES[:9]:
        add(f"Does the user dislike {dislike}?", [f"pref:{like}:en"], "negation")
    # Multi-hop (15): query needs two facts (project + owner/city)
    for name, tech, fname, date, owner in PROJECTS[:10]:
        add(f"What technology does {owner}'s project {name} use?", [f"proj:{name}:en"], "multihop")
    for city, date, drink in CITIES[:5]:
        add(f"What is the favorite drink of the user who lives in {city}?", [f"city:{city}:en"], "multihop")
    # Near-duplicate (15)
    for like, dislike in PREFERENCES[:6]:
        add(f"What does the user prefer over {dislike} when working late at night?", [f"near:{like}:en"], "near_dup")
    for like, dislike in PREFERENCES[:6]:
        add(f"What does the user prefer over {like} when working early in the morning?", [f"near:{dislike}:en"], "near_dup")
    for like, dislike in PREFERENCES[:3]:
        add(f"What does the user prefer instead of {dislike}?", [f"pref:{like}:en"], "near_dup")
    # Unanswerable (15)
    unanswerable = [
        "What is the capital of Mars?",
        "Who won the 2022 World Cup?",
        "What is the user's blood type?",
        "Which car does the user drive?",
        "What is the user's favorite movie?",
        "How many siblings does the user have?",
        "What is the user's phone number?",
        "Which programming language does the user hate the most?",
        "What is the user's pet's name?",
        "When did the user graduate from university?",
        "What is the user's favorite color?",
        "Which city will the user move to next year?",
        "What is the user's shoe size?",
        "Who is the user's best friend?",
        "What is the user's salary?",
    ]
    for q in unanswerable:
        add(q, [], "unanswerable", answerable=False)
    return queries


def seed_db(conn, facts: list[dict], embedder) -> dict[str, int]:
    now = db.now_ts()
    id_by_key: dict[str, int] = {}
    texts = [f["text"] for f in facts]
    vecs = embedder.encode(texts)
    with conn:
        for f, vec in zip(facts, vecs):
            cur = conn.execute(
                "INSERT INTO facts(bank_id, network, category, text, valid_from, mentioned_at, confidence, trust, status, extractor, model, content_hash, created_at, updated_at) "
                "VALUES ('default','world',?,?,?,?,0.9,'trusted','active','llm','devset',?,?,?)",
                (f["topic"], f["text"], now, now, f["key"], now, now),
            )
            fid = int(cur.lastrowid)
            id_by_key[f["key"]] = fid
            index.store_embedding(conn, "fact", fid, embedder.model_id, vec, now)
            index.upsert_fact(conn, fid, "default", vec)
    return id_by_key


def evaluate(queries, id_by_key, conn, embedder, reranker, use_rerank: bool) -> dict:
    results = []
    latencies = []
    for q in queries:
        expected_ids = [id_by_key[k] for k in q["expected"] if k in id_by_key]
        t0 = time.perf_counter()
        res = recall(
            conn,
            q["query"],
            embedder=embedder,
            reranker=reranker if use_rerank else None,
            k=5,
            use_core=False,
        )
        latencies.append((time.perf_counter() - t0) * 1000)
        got = [it["id"] for it in res["items"] if it["type"] == "fact"]
        if not q["answerable"]:
            results.append({"group": q["group"], "ok": bool(res["abstain"]), "mrr": 0.0, "abstain": bool(res["abstain"]), "top_score": res.get("reason")})
            continue
        rank = None
        for i, gid in enumerate(got, 1):
            if gid in expected_ids:
                rank = i
                break
        results.append({"group": q["group"], "ok": rank is not None and rank <= 5, "mrr": (1.0 / rank) if rank else 0.0, "abstain": bool(res["abstain"]), "rank": rank})
    groups: dict[str, dict] = {}
    for r in results:
        g = groups.setdefault(r["group"], {"n": 0, "hit5": 0, "mrr": 0.0, "abstain": 0})
        g["n"] += 1
        g["hit5"] += 1 if r["ok"] else 0
        g["mrr"] += r["mrr"]
        g["abstain"] += 1 if r["abstain"] else 0
    for g in groups.values():
        g["recall@5"] = round(g["hit5"] / g["n"], 3)
        g["mrr"] = round(g["mrr"] / g["n"], 3)
        g["abstain_rate"] = round(g["abstain"] / g["n"], 3)
    answerable = [r for r in results if r["group"] != "unanswerable"]
    unanswerable = [r for r in results if r["group"] == "unanswerable"]
    lat_sorted = sorted(latencies)
    return {
        "n": len(results),
        "recall@5": round(sum(1 for r in answerable if r["ok"]) / max(1, len(answerable)), 3),
        "mrr": round(sum(r["mrr"] for r in answerable) / max(1, len(answerable)), 3),
        "abstention_accuracy": round(sum(1 for r in unanswerable if r["abstain"]) / max(1, len(unanswerable)), 3),
        "false_abstain_rate": round(sum(1 for r in answerable if r["abstain"]) / max(1, len(answerable)), 3),
        "p50_ms": round(statistics.median(lat_sorted), 1),
        "p95_ms": round(lat_sorted[int(len(lat_sorted) * 0.95) - 1], 1),
        "groups": groups,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    facts = build_facts()
    queries = build_queries(facts)
    embedder = get_embedder()
    reranker = None if args.no_rerank else get_reranker()
    with tempfile.TemporaryDirectory() as td:
        conn = db.init_db(Path(td) / "devset.db")
        id_by_key = seed_db(conn, facts, embedder)
        out = evaluate(queries, id_by_key, conn, embedder, reranker, use_rerank=reranker is not None)
        conn.close()
    out["facts"] = len(facts)
    out["reranker"] = bool(reranker)
    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=2))
    else:
        print(f"Dev set: {out['n']} queries over {out['facts']} facts | reranker={out['reranker']}")
        print(f"Recall@5={out['recall@5']}  MRR={out['mrr']}  abstention_acc={out['abstention_accuracy']}  false_abstain={out['false_abstain_rate']}  p50={out['p50_ms']}ms  p95={out['p95_ms']}ms")
        for name, g in sorted(out["groups"].items()):
            print(f"  {name:14s} n={g['n']:3d} R@5={g['recall@5']:.3f} MRR={g['mrr']:.3f} abstain={g['abstain_rate']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
