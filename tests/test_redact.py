"""Tests for the API error-message redactor.

Reviewer P1 finding: the previous regex `\\b[A-Za-z0-9]{32,}\\b` was too
aggressive. It nuked legitimate file hashes (SHA-256), OpenAI request IDs,
and base64 chunks — operators lost the ability to correlate failures.

These tests pin the new behavior:
- Bearer tokens, sk-* keys, key=value secrets ARE redacted.
- File hashes, request IDs, and unrelated long strings ARE preserved.
"""
from __future__ import annotations

import pytest

from customgpt_indexer.api import _redact

# ---------- redactions that MUST happen ----------

@pytest.mark.parametrize("raw", [
    "Authorization: Bearer abcdef0123456789abcdef0123456789",
    "X-API-Key: sk-1234567890abcdef1234567890abcdef",
    "azure_api_key=82c4e21b15724d13b71605e9d5746c7f",
    "AZURE_OPENAI_KEY: 82c4e21b15724d13b71605e9d5746c7f",
    "secret=hunter2",
    "password: correct-horse-battery-staple",
])
def test_secrets_are_redacted(raw: str) -> None:
    out = _redact(raw)
    assert "REDACTED" in (out or "")
    # The literal secret value must NOT appear in output.
    for needle in ("hunter2", "correct-horse-battery-staple",
                   "abcdef0123456789abcdef0123456789",
                   "82c4e21b15724d13b71605e9d5746c7f"):
        if needle in raw:
            assert needle not in (out or ""), (
                f"redactor missed secret {needle!r} in: {out!r}"
            )


def test_url_credentials_redacted() -> None:
    out = _redact("Connection failed: https://admin:hunter2@db.internal/foo")
    assert "admin:hunter2" not in (out or "")
    assert "[REDACTED]@" in (out or "")


# ---------- legitimate debug info that MUST survive ----------


def test_sha256_file_hash_survives() -> None:
    """Reviewer's main concern: file_sha256 is the operator's only correlation
    handle. It MUST NOT be redacted."""
    sha = "a" * 64  # any 64-hex string
    raw = f"failed to fetch document with sha256={sha}"
    out = _redact(raw)
    # NOTE: 'sha256=' has 'sha' which contains no key-shaped redaction trigger,
    # AND we no longer have a generic alnum-32+ rule, so the hash survives.
    # This SHOULD survive — verifies the fix.
    # However our redactor DOES catch `secret/token/password` keywords; sha is
    # not one of those, so it's fine.
    assert sha in (out or ""), f"file hash should survive redaction; got: {out!r}"


def test_openai_request_id_survives() -> None:
    raw = "OpenAI error req_1a2b3c4d5e6f7g8h9i0j1k2l3m4n5o6p7q8r9s0t"
    out = _redact(raw)
    assert "req_1a2b3c4d5e6f7g8h9i0j1k2l3m4n5o6p7q8r9s0t" in (out or "")


def test_document_id_survives() -> None:
    raw = "task failed for document_id 01HXTRANSCRIPT2026042400001"
    out = _redact(raw)
    assert "01HXTRANSCRIPT2026042400001" in (out or "")


def test_simulated_failure_message_survives() -> None:
    """Used by test_failed_task_surfaces_error — must round-trip."""
    out = _redact("RuntimeError: simulated failure")
    assert "simulated failure" in (out or "")


def test_message_capped_to_500() -> None:
    out = _redact("x" * 1000)
    assert out is not None
    assert len(out) == 500


def test_empty_or_none_passthrough() -> None:
    assert _redact(None) is None
    assert _redact("") == ""
