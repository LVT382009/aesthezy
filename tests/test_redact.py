from __future__ import annotations

from aesthezy.redact import redact_obj, redact_text

FAKE_SK = "sk-" + "abcdefghijklmnopqrstuvwx"
FAKE_GHP = "ghp_" + "ABCDEFGHIJKLMNOPQRSTUVWXYZ012345"
FAKE_JWT = "eyJ" + "hbGciOiJIUzI1NiJ9." + "eyJzdWIiOiIxMjM0NTY3ODkwIn0." + "abcdefghijklmnop"
FAKE_PEM = "-----BEGIN RSA PRIVATE KEY-----\n" + "MIIEow\n" + "-----END RSA PRIVATE KEY-----"


def test_redacts_api_keys_and_tokens():
    text = f"my key is {FAKE_SK} and {FAKE_GHP}"
    out, spans = redact_text(text)
    assert FAKE_SK not in out
    assert FAKE_GHP not in out
    assert "[REDACTED:api_key]" in out
    assert len(spans) == 2
    for sp in spans:
        assert out[sp["span_start"] : sp["span_end"]].startswith("[REDACTED:")


def test_redacts_bearer_jwt_private_key():
    bearer = "Bearer " + "abcdefghijklmnopqrstuvwxyz123456"
    text = f"Authorization: {bearer}\n{FAKE_JWT}\n{FAKE_PEM}"
    out, spans = redact_text(text)
    assert FAKE_JWT not in out
    assert "abcdefghijklmnopqrstuvwxyz123456" not in out
    assert "MIIEow" not in out
    kinds = {s["kind"] for s in spans}
    assert {"jwt", "bearer", "private_key"} <= kinds


def test_redacts_secret_assignment_keeps_key_name():
    out, spans = redact_text("password=hunter2 and token: abcdef123456")
    assert "hunter2" not in out
    assert "abcdef123456" not in out
    assert "password=[REDACTED:secret]" in out
    assert "token=[REDACTED:secret]" in out


def test_email_optional():
    text = "contact me at alice@example.com"
    out, spans = redact_text(text, email=True)
    assert "alice@example.com" not in out
    assert "[REDACTED:email]" in out
    out2, spans2 = redact_text(text, email=False)
    assert "alice@example.com" in out2
    assert spans2 == []


def test_phone_optional():
    text = "call me at +84 912 345 678"
    out, spans = redact_text(text, email=False, phone=True)
    assert "912 345 678" not in out
    assert any(s["kind"] == "phone" for s in spans)
    out2, _ = redact_text(text, email=False, phone=False)
    assert "912 345 678" in out2


def test_redact_obj_recursive():
    obj = {"summary": f"key {FAKE_SK}", "facts": [{"text": "email a@b.com"}], "n": 3}
    out = redact_obj(obj)
    assert FAKE_SK not in out["summary"]
    assert "a@b.com" not in out["facts"][0]["text"]
    assert out["n"] == 3


def test_clean_text_unchanged():
    text = "I prefer dark mode and Python 3.12."
    out, spans = redact_text(text)
    assert out == text
    assert spans == []
