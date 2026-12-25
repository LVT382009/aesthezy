from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
for p in (str(ROOT), str(SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from calibrate_abstention import _sweep  # noqa: E402


def _rows(answerable, unanswerable):
    rows = [{"group": "a", "answerable": True, "score": s} for s in answerable]
    rows += [{"group": "u", "answerable": False, "score": s} for s in unanswerable]
    return rows


def test_sweep_separates_clean_distributions():
    out = _sweep(_rows([0.9, 0.95], [0.1, 0.2]))
    assert out["best"]["abstention_accuracy"] == 1.0
    assert out["best"]["false_abstain_rate"] == 0.0
    assert 0.2 < out["best"]["tau"] < 0.9


def test_sweep_respects_false_abstain_budget():
    rows = _rows([0.25, 0.9], [0.1, 0.3])
    constrained = _sweep(rows, max_false_abstain=0.02)
    unconstrained = _sweep(rows, max_false_abstain=1.0)
    assert constrained["best"]["false_abstain_rate"] <= 0.02
    assert unconstrained["best"]["false_abstain_rate"] > 0.02
    assert constrained["best"]["tau"] <= 0.25
