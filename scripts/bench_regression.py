"""Benchmark regression gate for LongMemEval harness results."""
from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import bench_longmemeval as bench  # noqa: E402

_METADATA_FIELDS = (
    "schema_version",
    "dataset_name",
    "dataset_sha256",
    "split",
    "selection_size",
    "seed",
    "judge_samples",
    "reader_prompt_style",
    "llm_model",
    "llm_base_url",
    "embedding_provider",
    "embedding_model",
    "decision_enabled",
    "timezone",
    "config_hash",
    "code_version",
    "source_hash",
    "packet_version",
    "fallback_to_local",
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _sibling_report(path: Path) -> Path:
    return path.with_suffix(".report.json")


def _load_report(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _mcnemar(b: int, c: int) -> dict[str, Any]:
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p_value": 1.0}
    tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) * (0.5 ** n)
    return {"b": b, "c": c, "p_value": round(min(1.0, 2.0 * tail), 6)}


def _bootstrap(
    baseline: dict[str, dict[str, Any]], candidate: dict[str, dict[str, Any]], paired_ids: list[str]
) -> dict[str, Any]:
    if not paired_ids:
        return {"delta": 0.0, "ci_low": 0.0, "ci_high": 0.0, "resamples": 10000}
    rng = random.Random(20261227)
    deltas: list[float] = []
    n = len(paired_ids)
    for _ in range(10000):
        sample = [paired_ids[rng.randrange(n)] for _ in range(n)]
        b = sum(1 for q in sample if baseline[q].get("correct") is True)
        c = sum(1 for q in sample if candidate[q].get("correct") is True)
        deltas.append((c - b) / n)
    deltas.sort()
    lo = deltas[int(0.025 * len(deltas))]
    hi = deltas[min(len(deltas) - 1, int(0.975 * len(deltas)))]
    observed = (
        sum(1 for q in paired_ids if candidate[q].get("correct") is True)
        - sum(1 for q in paired_ids if baseline[q].get("correct") is True)
    ) / n
    return {"delta": round(observed, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4), "resamples": 10000}


def _metadata_check(
    baseline_report: dict[str, Any] | None,
    candidate_report: dict[str, Any] | None,
    *,
    allow_config_mismatch: bool,
    require_metadata: bool,
) -> dict[str, Any]:
    warnings: list[str] = []
    mismatches: list[str] = []
    if baseline_report is None:
        warnings.append("baseline report missing; metadata not checked")
    if candidate_report is None:
        warnings.append("candidate report missing; metadata not checked")
    checked = baseline_report is not None and candidate_report is not None
    if checked:
        bm = baseline_report.get("metadata") or {}
        cm = candidate_report.get("metadata") or {}
        if not bm or not cm:
            warnings.append("report metadata missing; metadata not checked")
            checked = False
        else:
            for field in _METADATA_FIELDS:
                if bm.get(field) != cm.get(field):
                    mismatches.append(field)
    return {
        "checked": checked,
        "mismatches": mismatches,
        "warnings": warnings,
        "allow_config_mismatch": bool(allow_config_mismatch),
        "require_metadata": bool(require_metadata),
    }


def compare(
    baseline: list[dict[str, Any]],
    candidate: list[dict[str, Any]],
    *,
    exclude_ids: set[str] | None = None,
    baseline_report: dict[str, Any] | None = None,
    candidate_report: dict[str, Any] | None = None,
    allow_config_mismatch: bool = False,
    require_metadata: bool = False,
    gate_mode: str = "paired",
    tolerance: float = 0.0,
    min_common: int = 1,
    max_regressions: int = 0,
    max_judge_errors: int = 0,
    min_accuracy: float | None = None,
    require_equal_n: bool = False,
) -> dict[str, Any]:
    base_by_id = {r["question_id"]: r for r in baseline}
    cand_by_id = {r["question_id"]: r for r in candidate}
    excluded = set(exclude_ids or set())
    common_ids = sorted((set(base_by_id) & set(cand_by_id)) - excluded)
    paired_ids = [
        qid
        for qid in common_ids
        if not base_by_id[qid].get("error")
        and not base_by_id[qid].get("judge_error")
        and base_by_id[qid].get("correct") is not None
        and not cand_by_id[qid].get("error")
        and not cand_by_id[qid].get("judge_error")
        and cand_by_id[qid].get("correct") is not None
    ]
    regressions: list[dict[str, Any]] = []
    improvements: list[dict[str, Any]] = []
    for qid in paired_ids:
        b = base_by_id[qid].get("correct") is True
        c = cand_by_id[qid].get("correct") is True
        if b and not c:
            regressions.append(
                {
                    "question_id": qid,
                    "question_type": cand_by_id[qid].get("question_type"),
                    "is_abstention": cand_by_id[qid].get("is_abstention"),
                    "baseline_hypothesis": base_by_id[qid].get("hypothesis"),
                    "candidate_hypothesis": cand_by_id[qid].get("hypothesis"),
                    "candidate_recall_abstain": cand_by_id[qid].get("recall_abstain"),
                    "candidate_recall_reason": cand_by_id[qid].get("recall_reason"),
                }
            )
        elif c and not b:
            improvements.append(
                {
                    "question_id": qid,
                    "question_type": cand_by_id[qid].get("question_type"),
                    "is_abstention": cand_by_id[qid].get("is_abstention"),
                    "baseline_hypothesis": base_by_id[qid].get("hypothesis"),
                    "candidate_hypothesis": cand_by_id[qid].get("hypothesis"),
                }
            )
    base_common = [base_by_id[q] for q in common_ids]
    cand_common = [cand_by_id[q] for q in common_ids]
    base_metrics_common = bench.summarize(base_common)
    cand_metrics_common = bench.summarize(cand_common)
    base_metrics_all = bench.summarize(baseline)
    cand_metrics_all = bench.summarize(candidate)
    failing_candidate_ids = sorted(
        qid
        for qid in common_ids
        if not cand_by_id[qid].get("error")
        and not cand_by_id[qid].get("judge_error")
        and cand_by_id[qid].get("correct") is False
    )
    judge_errors = sorted(qid for qid in common_ids if cand_by_id[qid].get("judge_error"))
    candidate_errors = sorted(qid for qid in common_ids if cand_by_id[qid].get("error"))
    mcnemar = _mcnemar(len(regressions), len(improvements))
    bootstrap = _bootstrap(base_by_id, cand_by_id, paired_ids)
    metadata = _metadata_check(
        baseline_report,
        candidate_report,
        allow_config_mismatch=allow_config_mismatch,
        require_metadata=require_metadata,
    )
    checks: list[dict[str, Any]] = []

    def add_check(name: str, passed: bool, detail: str) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    add_check("min_common", len(paired_ids) >= int(min_common), f"paired_n={len(paired_ids)} min_common={min_common}")
    add_check(
        "max_regressions",
        len(regressions) <= int(max_regressions),
        f"regressions={len(regressions)} max_regressions={max_regressions}",
    )
    add_check(
        "accuracy_tolerance",
        cand_metrics_common["accuracy"] >= base_metrics_common["accuracy"] - float(tolerance),
        f"candidate={cand_metrics_common['accuracy']:.4f} baseline={base_metrics_common['accuracy']:.4f} tolerance={tolerance}",
    )
    add_check(
        "max_judge_errors",
        len(judge_errors) <= int(max_judge_errors),
        f"judge_errors={len(judge_errors)} max_judge_errors={max_judge_errors}",
    )
    if min_accuracy is not None:
        add_check(
            "min_accuracy",
            cand_metrics_common["accuracy"] >= float(min_accuracy),
            f"candidate={cand_metrics_common['accuracy']:.4f} min_accuracy={min_accuracy}",
        )
    if require_equal_n:
        add_check(
            "require_equal_n",
            cand_metrics_all["n"] == base_metrics_all["n"] and len(paired_ids) == len(common_ids),
            f"candidate_n={cand_metrics_all['n']} baseline_n={base_metrics_all['n']} paired_n={len(paired_ids)} common_n={len(common_ids)}",
        )
    if gate_mode == "strict":
        add_check("strict_no_errors", len(candidate_errors) == 0, f"candidate_errors={len(candidate_errors)}")
    if metadata["mismatches"] and not allow_config_mismatch:
        add_check("metadata", False, "metadata mismatch: " + ", ".join(metadata["mismatches"]))
    if require_metadata and not metadata["checked"]:
        add_check("require_metadata", False, "metadata not checked")
    if gate_mode == "off":
        failures: list[str] = []
    else:
        failures = [c["name"] for c in checks if not c["passed"]]
    return {
        "common_questions": len(common_ids),
        "paired_n": len(paired_ids),
        "dev_excluded_n": len(excluded & (set(base_by_id) & set(cand_by_id))),
        "baseline_metrics": base_metrics_common,
        "candidate_metrics": cand_metrics_common,
        "baseline_metrics_common": base_metrics_common,
        "candidate_metrics_common": cand_metrics_common,
        "baseline_metrics_all": base_metrics_all,
        "candidate_metrics_all": cand_metrics_all,
        "delta": {
            "correct": cand_metrics_common["correct"] - base_metrics_common["correct"],
            "accuracy": round(cand_metrics_common["accuracy"] - base_metrics_common["accuracy"], 4),
            "accuracy_completed": round(
                cand_metrics_common["accuracy_completed"] - base_metrics_common["accuracy_completed"], 4
            ),
            "abstention_correct": cand_metrics_common["abstention"]["correct"]
            - base_metrics_common["abstention"]["correct"],
            "non_abstention_correct": cand_metrics_common["non_abstention"]["correct"]
            - base_metrics_common["non_abstention"]["correct"],
        },
        "regressions": regressions,
        "improvements": improvements,
        "failing_candidate_ids": failing_candidate_ids,
        "judge_errors": judge_errors,
        "candidate_errors": candidate_errors,
        "mcnemar": mcnemar,
        "bootstrap": bootstrap,
        "metadata": metadata,
        "gate": {
            "mode": gate_mode,
            "checks": checks,
            "failures": failures,
            "passed": not failures,
        },
    }


def format_report(result: dict[str, Any]) -> str:
    b = result["baseline_metrics"]
    c = result["candidate_metrics"]
    lines = [
        f"Common questions: {result['common_questions']} (paired n={result['paired_n']})",
        f"Baseline:  {b['correct']}/{b['n']} accuracy={b['accuracy']:.4f} "
        f"accuracy_completed={b['accuracy_completed']:.4f} "
        f"abstention={b['abstention']['correct']}/{b['abstention']['n']} "
        f"non_abstention={b['non_abstention']['correct']}/{b['non_abstention']['n']} "
        f"judge_agreement={b['judge']['agreement_mean']}",
        f"Candidate: {c['correct']}/{c['n']} accuracy={c['accuracy']:.4f} "
        f"accuracy_completed={c['accuracy_completed']:.4f} "
        f"abstention={c['abstention']['correct']}/{c['abstention']['n']} "
        f"non_abstention={c['non_abstention']['correct']}/{c['non_abstention']['n']} "
        f"judge_agreement={c['judge']['agreement_mean']}",
        f"Delta: correct={result['delta']['correct']:+d} accuracy={result['delta']['accuracy']:+.4f} "
        f"accuracy_completed={result['delta']['accuracy_completed']:+.4f} "
        f"abstention={result['delta']['abstention_correct']:+d} "
        f"non_abstention={result['delta']['non_abstention_correct']:+d}",
        f"McNemar: b={result['mcnemar']['b']} c={result['mcnemar']['c']} p={result['mcnemar']['p_value']}",
        f"Bootstrap: delta={result['bootstrap']['delta']:+.4f} CI=[{result['bootstrap']['ci_low']:+.4f}, {result['bootstrap']['ci_high']:+.4f}]",
        f"Metadata: checked={result['metadata']['checked']} mismatches={result['metadata']['mismatches']} warnings={result['metadata']['warnings']}",
        "Per-type:",
    ]
    for qtype in sorted(set(b["by_type"]) | set(c["by_type"])):
        bt = b["by_type"].get(qtype, {"correct": 0, "n": 0})
        ct = c["by_type"].get(qtype, {"correct": 0, "n": 0})
        lines.append(f"  {qtype}: {bt['correct']}/{bt['n']} -> {ct['correct']}/{ct['n']}")
    lines.append(f"Improvements ({len(result['improvements'])}):")
    for row in result["improvements"]:
        lines.append(f"  + {row['question_id']} ({row['question_type']})")
    lines.append(f"Regressions ({len(result['regressions'])}):")
    for row in result["regressions"]:
        lines.append(
            f"  - {row['question_id']} ({row['question_type']}) "
            f"abstain={row['candidate_recall_abstain']} reason={row['candidate_recall_reason']}"
        )
    lines.append(f"Failing candidate IDs: {', '.join(result['failing_candidate_ids']) or 'none'}")
    lines.append(f"Judge errors: {', '.join(result['judge_errors']) or 'none'}")
    lines.append(f"Gate: mode={result['gate']['mode']} passed={result['gate']['passed']} failures={result['gate']['failures']}")
    return "\n".join(lines)


def _load_dev_manifest(path: Path) -> set[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {str(x) for x in data.get("dev_ids", [])}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True, help="baseline JSONL result file")
    ap.add_argument("--candidate", default=None, help="candidate JSONL result file (compare only)")
    ap.add_argument("--data", default=None, help="LongMemEval JSON; if set, run the harness to produce --out")
    ap.add_argument("--out", default=None, help="candidate JSONL output path when running the harness")
    ap.add_argument("--report", default=None, help="harness report path when running the harness")
    ap.add_argument("--split", choices=["smoke", "dev", "nondev", "all"], default="smoke")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--judge-samples", type=int, default=None)
    ap.add_argument("--legacy-reader", action="store_true")
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--skip-ping", action="store_true")
    ap.add_argument("--max-calls", type=int, default=2000)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--keep-dbs", action="store_true")
    ap.add_argument("--keep-dbs-dir", default=None)
    ap.add_argument("--llm-model", default=None)
    ap.add_argument("--llm-base-url", default=None)
    ap.add_argument("--embedding-provider", choices=["local", "remote"], default=None)
    ap.add_argument("--decision-enabled", choices=["auto", "true", "false"], default=None)
    ap.add_argument("--exclude-dev", action="store_true")
    ap.add_argument("--dev-manifest", default=None)
    ap.add_argument("--write-dev-manifest", default=None)
    ap.add_argument("--gate-mode", choices=["paired", "strict", "off"], default="paired")
    ap.add_argument("--tolerance", type=float, default=0.0)
    ap.add_argument("--min-common", type=int, default=None)
    ap.add_argument("--allow-small", action="store_true")
    ap.add_argument("--max-regressions", type=int, default=None)
    ap.add_argument("--max-judge-errors", type=int, default=0)
    ap.add_argument("--min-accuracy", type=float, default=None)
    ap.add_argument("--require-equal-n", action="store_true")
    ap.add_argument("--baseline-report", default=None)
    ap.add_argument("--candidate-report", default=None)
    ap.add_argument("--allow-config-mismatch", action="store_true")
    ap.add_argument("--require-metadata", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    baseline_path = Path(args.baseline)
    if not baseline_path.exists():
        ap.error(f"baseline not found: {baseline_path}")
    baseline = load_jsonl(baseline_path)
    candidate_path = Path(args.candidate) if args.candidate else None
    effective_judge_samples = (
        args.judge_samples if args.judge_samples is not None else (2 if args.data else 1)
    )
    dev_ids: set[str] | None = None
    if args.data:
        if not args.out:
            ap.error("--out is required with --data")
        candidate_path = Path(args.out)
        data_path = Path(args.data)
        data = json.loads(data_path.read_text(encoding="utf-8"))
        if args.write_dev_manifest:
            manifest = bench.dev_manifest(data)
            manifest["dataset"] = data_path.stem
            Path(args.write_dev_manifest).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        if args.exclude_dev:
            if args.dev_manifest:
                dev_ids = _load_dev_manifest(Path(args.dev_manifest))
                known = {x["question_id"] for x in data}
                missing = sorted(dev_ids - known)
                if missing:
                    ap.error(f"dev manifest IDs not in data: {missing[:5]}")
            else:
                dev_ids = {x["question_id"] for x in bench.select_dev_split(data)}
        cmd = [
            sys.executable,
            str(SCRIPTS / "bench_longmemeval.py"),
            "--data",
            str(data_path),
            "--split",
            args.split,
            "--seed",
            str(args.seed),
            "--out",
            str(candidate_path),
            "--judge-samples",
            str(effective_judge_samples),
        ]
        if args.limit is not None:
            cmd.extend(["--limit", str(args.limit)])
        if args.report:
            cmd.extend(["--report", args.report])
        if args.legacy_reader:
            cmd.append("--legacy-reader")
        if args.stream:
            cmd.append("--stream")
        if args.skip_ping:
            cmd.append("--skip-ping")
        if args.max_calls is not None:
            cmd.extend(["--max-calls", str(args.max_calls)])
        if args.retries is not None:
            cmd.extend(["--retries", str(args.retries)])
        if args.keep_dbs:
            cmd.append("--keep-dbs")
        if args.keep_dbs_dir:
            cmd.extend(["--keep-dbs-dir", args.keep_dbs_dir])
        if args.llm_model:
            cmd.extend(["--llm-model", args.llm_model])
        if args.llm_base_url:
            cmd.extend(["--llm-base-url", args.llm_base_url])
        if args.embedding_provider:
            cmd.extend(["--embedding-provider", args.embedding_provider])
        if args.decision_enabled:
            cmd.extend(["--decision-enabled", args.decision_enabled])
        subprocess.run(cmd, check=True)
    if candidate_path is None:
        ap.error("provide --candidate or --data/--out")
    candidate = load_jsonl(candidate_path)
    if args.exclude_dev and dev_ids is None:
        manifest_path = Path(args.dev_manifest) if args.dev_manifest else Path.home() / ".capy" / "work" / "bench" / "dev_manifest.json"
        if not manifest_path.exists():
            ap.error(f"--exclude-dev requires --dev-manifest or existing {manifest_path}")
        dev_ids = _load_dev_manifest(manifest_path)
    baseline_report = _load_report(Path(args.baseline_report) if args.baseline_report else _sibling_report(baseline_path))
    candidate_report = _load_report(Path(args.candidate_report) if args.candidate_report else _sibling_report(candidate_path))
    min_common = args.min_common if args.min_common is not None else (1 if args.allow_small else (100 if args.data else 1))
    max_regressions = 0 if args.gate_mode == "strict" else (args.max_regressions if args.max_regressions is not None else 0)
    tolerance = 0.0 if args.gate_mode == "strict" else args.tolerance
    max_judge_errors = 0 if args.gate_mode == "strict" else args.max_judge_errors
    require_equal_n = bool(args.require_equal_n or args.gate_mode == "strict")
    result = compare(
        baseline,
        candidate,
        exclude_ids=dev_ids,
        baseline_report=baseline_report,
        candidate_report=candidate_report,
        allow_config_mismatch=args.allow_config_mismatch,
        require_metadata=args.require_metadata,
        gate_mode=args.gate_mode,
        tolerance=tolerance,
        min_common=min_common,
        max_regressions=max_regressions,
        max_judge_errors=max_judge_errors,
        min_accuracy=args.min_accuracy,
        require_equal_n=require_equal_n,
    )
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(format_report(result))
    return 0 if result["gate"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
