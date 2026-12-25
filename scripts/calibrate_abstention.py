"""Calibrate the recall abstention thresholds on the deterministic dev set.

The mMARCO reranker is a relevance ranker, not a calibrated answerability
probability; its top score is only a threshold feature. This script sweeps
tau_rerank / tau_dense over answerable vs unanswerable dev queries and picks
the threshold with the best balanced accuracy (abstain on unanswerable +
answer on answerable), reporting false-abstain rate too.

Usage: python scripts/calibrate_abstention.py [--json]
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from aesthezy import config, db  # noqa: E402
from aesthezy.embed import get_embedder, get_reranker  # noqa: E402
from aesthezy.recall import is_unaccented_vietnamese, recall  # noqa: E402
from eval_devset import build_facts, build_queries, seed_db  # noqa: E402


def _top_scores(queries, id_by_key, conn, embedder, reranker, use_rerank: bool) -> list[dict]:
    rows: list[dict] = []
    for q in queries:
        res = recall(
            conn,
            q["query"],
            embedder=embedder,
            reranker=reranker if use_rerank else None,
            k=5,
            use_core=False,
        )
        items = res["items"]
        if use_rerank:
            score = float(items[0].get("rerank_score", 0.0)) if items else 0.0
        else:
            dense = [1.0 - float(it["dense_dist"]) for it in items if it.get("dense_dist") is not None]
            score = max(dense) if dense else 0.0
        if is_unaccented_vietnamese(q["query"]) and any(it.get("bm25_rank") == 1 for it in items):
            score = max(score, 1.0)
        rows.append({"group": q["group"], "answerable": bool(q["answerable"]), "score": score})
    return rows


def _sweep(rows: list[dict], step: float = 0.01, max_false_abstain: float = 0.02) -> dict:
    answerable = [r["score"] for r in rows if r["answerable"]]
    unanswerable = [r["score"] for r in rows if not r["answerable"]]
    all_scores = answerable + unanswerable
    best = None
    best_unconstrained = None
    candidates = []
    t = 0.0
    while t <= 1.0 + 1e-9:
        tau = round(t, 2)
        false_abstain = sum(1 for s in answerable if s < tau) / max(1, len(answerable))
        abstain_acc = sum(1 for s in unanswerable if s < tau) / max(1, len(unanswerable))
        balanced = (abstain_acc + (1.0 - false_abstain)) / 2.0
        margin = min((abs(s - tau) for s in all_scores), default=0.0)
        row = {
            "tau": tau,
            "abstention_accuracy": round(abstain_acc, 4),
            "false_abstain_rate": round(false_abstain, 4),
            "balanced_accuracy": round(balanced, 4),
            "margin": round(margin, 4),
        }
        candidates.append(row)
        key_bal = (balanced, margin, abstain_acc, -false_abstain)
        if best_unconstrained is None or key_bal > best_unconstrained[0]:
            best_unconstrained = (key_bal, row)
        if false_abstain <= max_false_abstain + 1e-12:
            key = (abstain_acc, margin, -false_abstain)
            if best is None or key > best[0]:
                best = (key, row)
        t += step
    if best is None:
        best = best_unconstrained
    return {
        "best": best[1],
        "best_unconstrained": best_unconstrained[1],
        "max_false_abstain": max_false_abstain,
        "answerable_score_min": round(min(answerable), 4) if answerable else None,
        "answerable_score_median": round(sorted(answerable)[len(answerable) // 2], 4) if answerable else None,
        "unanswerable_score_max": round(max(unanswerable), 4) if unanswerable else None,
        "unanswerable_score_median": round(sorted(unanswerable)[len(unanswerable) // 2], 4) if unanswerable else None,
        "candidates": candidates,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--max-false-abstain", type=float, default=0.02)
    args = ap.parse_args()

    facts = build_facts()
    queries = build_queries(facts)
    embedder = get_embedder()
    reranker = get_reranker()
    with tempfile.TemporaryDirectory() as td:
        conn = db.init_db(Path(td) / "calibrate.db")
        id_by_key = seed_db(conn, facts, embedder)
        with conn:
            config.set_setting(conn, "abstention.tau_rerank", 0.0)
            config.set_setting(conn, "abstention.tau_dense", 0.0)
        rerank_rows = _top_scores(queries, id_by_key, conn, embedder, reranker, use_rerank=True)
        dense_rows = _top_scores(queries, id_by_key, conn, embedder, None, use_rerank=False)
        conn.close()

    out = {
        "n": len(queries),
        "current": {
            "tau_rerank": config.DEFAULTS["abstention.tau_rerank"],
            "tau_dense": config.DEFAULTS["abstention.tau_dense"],
        },
        "rerank": _sweep(rerank_rows, max_false_abstain=args.max_false_abstain),
        "dense": _sweep(dense_rows, max_false_abstain=args.max_false_abstain),
    }
    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=2))
    else:
        print(f"Calibration on {out['n']} dev queries")
        for name in ("rerank", "dense"):
            s = out[name]
            b = s["best"]
            print(
                f"{name}: best tau={b['tau']:.2f} balanced={b['balanced_accuracy']:.3f} "
                f"abstain_acc={b['abstention_accuracy']:.3f} false_abstain={b['false_abstain_rate']:.3f} "
                f"(budget false_abstain<={s['max_false_abstain']:.2f}; "
                f"unconstrained tau={s['best_unconstrained']['tau']:.2f} "
                f"abstain_acc={s['best_unconstrained']['abstention_accuracy']:.3f} "
                f"false_abstain={s['best_unconstrained']['false_abstain_rate']:.3f}; "
                f"answerable min={s['answerable_score_min']} median={s['answerable_score_median']}; "
                f"unanswerable max={s['unanswerable_score_max']} median={s['unanswerable_score_median']})"
            )
        print(f"current defaults: tau_rerank={out['current']['tau_rerank']} tau_dense={out['current']['tau_dense']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
