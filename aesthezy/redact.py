"""Secret / PII redaction. Secrets never reach the LLM or the DB."""
from __future__ import annotations

import re
from typing import Any

_SECRET_PATTERNS: list[tuple[str, str]] = [
    ("private_key", r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"),
    ("jwt", r"eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),
    (
        "api_key",
        r"(?:sk-(?:proj-)?[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"
        r"|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{30,}|xox[baprs]-[A-Za-z0-9-]{10,}|glpat-[A-Za-z0-9_-]{16,})",
    ),
    ("bearer", r"(?i:Bearer)\s+[A-Za-z0-9._~+/-]{16,}=*"),
    (
        "secret_assignment",
        r"(?i:\b(?P<key>password|passwd|pwd|secret|token|api[_-]?key|access[_-]?key)\b)\s*[:=]\s*[\"']?(?P<val>[^\s\"',;]{4,})[\"']?",
    ),
]

_EMAIL = r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
_PHONE = r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?){2,4}\d{2,4}(?!\d)"


def _build_regex(email: bool, phone: bool) -> re.Pattern[str]:
    parts = [f"(?P<{name}>{pat})" for name, pat in _SECRET_PATTERNS]
    if email:
        parts.append(f"(?P<email>{_EMAIL})")
    if phone:
        parts.append(f"(?P<phone>{_PHONE})")
    return re.compile("|".join(parts))


def redact_text(text: str, email: bool = True, phone: bool = False) -> tuple[str, list[dict[str, Any]]]:
    """Return (redacted_text, spans). Spans are (kind, start, end) in redacted coordinates."""
    if not text:
        return text, []
    regex = _build_regex(email, phone)
    out: list[str] = []
    spans: list[dict[str, Any]] = []
    pos = 0
    for m in regex.finditer(text):
        kind = m.lastgroup or "secret"
        if kind == "phone":
            digits = sum(ch.isdigit() for ch in m.group(0))
            if digits < 9 or digits > 15:
                continue
        out.append(text[pos : m.start()])
        if kind == "secret_assignment":
            placeholder = f"{m.group('key')}=[REDACTED:secret]"
            kind = "secret"
        else:
            placeholder = f"[REDACTED:{kind}]"
        start = sum(len(x) for x in out)
        out.append(placeholder)
        end = start + len(placeholder)
        spans.append({"kind": kind, "span_start": start, "span_end": end})
        pos = m.end()
    out.append(text[pos:])
    return "".join(out), spans


def redact_obj(obj: Any, email: bool = True, phone: bool = False) -> Any:
    """Recursively redact every string inside a JSON-like object."""
    if isinstance(obj, str):
        return redact_text(obj, email=email, phone=phone)[0]
    if isinstance(obj, list):
        return [redact_obj(x, email=email, phone=phone) for x in obj]
    if isinstance(obj, dict):
        return {k: redact_obj(v, email=email, phone=phone) for k, v in obj.items()}
    return obj
