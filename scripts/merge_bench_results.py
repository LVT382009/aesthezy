"""Merge sharded LongMemEval JSONL results and recompute the report."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import bench_longmemeval as bench  # noqa: E402

_EXCLUDED_METADATA = {"shard_index", "shard_count", "selection", "db_dir", "requested_limit"}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _sibling_report(path: Path) -> Path:
    return path.with_suffix(".report.json")


def _load_report(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _metadata_equal(a: dict[str, Any], b: dict[str, Any]) -> bool:
    keys = (set(a) | set(b)) - _EXCLUDED_METADATA
    return all(a.get(k) == b.get(k) for k in keys)


def _expected_selection(args: argparse.Namespace) -> list[str] | None:
    if args.expected_selection:
        raw = json.loads(Path(args.expected_selection).read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return [str(x) for x in raw.get("selection", [])]
        return [str(x) for x in raw]
    if args.data:
        data = json.loads(Path(args.data).read_text(encoding="utf-8"))
        if args.split == "smoke":
            selected = bench.select_questions(data, args.limit if args.limit is not None else 6, args.seed)
        elif args.split == "dev":
            selected = bench.select_dev_split(data, dev_size=args.dev_size, seed=args.dev_seed)
            if args.limit is not None:
                selected = selected[: args.limit]
        elif args.split == "nondev":
            dev = bench.select_dev_split(data, dev_size=args.dev_size, seed=args.dev_seed)
            selected = bench.nondev_split(data, dev)
            if args.limit is not None:
                selected = selected[: args.limit]
        else:
            selected = list(data)
            if args.limit is not None:
                selected = selected[: args.limit]
        return [x["question_id"] for x in selected]
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--data", default=None)
    ap.add_argument("--split", choices=["smoke", "dev", "nondev", "all"], default="smoke")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--dev-size", type=int, default=100)
    ap.add_argument("--dev-seed", type=int, default=42)
    ap.add_argument("--shard-count", type=int, default=None)
    ap.add_argument("--expected-selection", default=None)
    ap.add_argument("--require-metadata", action="store_true")
    args = ap.parse_args()

    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    reports: list[dict[str, Any]] = []
    shard_indices: set[int] = set()
    metadata: dict[str, Any] | None = None
    for raw_path in args.inputs:
        path = Path(raw_path)
        if not path.exists():
            raise SystemExit(f"input not found: {path}")
        input_rows = _load_jsonl(path)
        for row in input_rows:
            qid = row["question_id"]
            if qid in seen:
                raise SystemExit(f"duplicate question_id across inputs: {qid}")
            seen.add(qid)
            rows.append(row)
        report = _load_report(_sibling_report(path))
        if report is None:
            if args.require_metadata:
                raise SystemExit(f"missing report for {path}")
            continue
        reports.append(report)
        if report.get("shard_index") is not None:
            shard_indices.add(int(report["shard_index"]))
        meta = report.get("metadata")
        if isinstance(meta, dict):
            if metadata is None:
                metadata = dict(meta)
            elif not _metadata_equal(metadata, meta):
                raise SystemExit(f"metadata mismatch in {path}")
        elif args.require_metadata:
            raise SystemExit(f"missing metadata in report for {path}")

    shard_count = args.shard_count
    if shard_count is None:
        shard_count = max((int(r.get("shard_count", 1) or 1) for r in reports), default=1)
    if shard_count > 1:
        expected_shards = set(range(shard_count))
        if shard_indices != expected_shards:
            missing = sorted(expected_shards - shard_indices)
            extra = sorted(shard_indices - expected_shards)
            raise SystemExit(f"shard indices mismatch: missing={missing} extra={extra}")

    expected = _expected_selection(args)
    if expected is not None:
        expected_set = set(expected)
        missing = sorted(expected_set - seen)
        extra = sorted(seen - expected_set)
        if missing or extra:
            raise SystemExit(f"selection mismatch: missing={missing[:10]} extra={extra[:10]}")
        order = {qid: i for i, qid in enumerate(expected)}
        rows.sort(key=lambda r: order.get(r["question_id"], 10**9))
    else:
        rows.sort(key=lambda r: r["question_id"])

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    report = {
        "benchmark": "LongMemEval",
        "split": args.split,
        "limit": len(rows),
        "selection_size": len(rows),
        "shard_count": 1,
        "shard_index": 0,
        "merged_from_shards": len(args.inputs),
        "selection": [r["question_id"] for r in rows],
        "metadata": metadata,
        "metrics": bench.summarize(rows),
        "results": rows,
    }
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Merged {len(rows)} rows -> {out_path} and {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
