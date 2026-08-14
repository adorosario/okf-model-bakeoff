"""Integration tests for the FastAPI app.

Celery is in EAGER mode (see conftest), so apply_async runs the task inline.
The agent loop is patched so we don't hit the LLM. Verifies the full
HTTP submit→poll lifecycle end-to-end.
"""
from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from customgpt_indexer.api import app
from customgpt_indexer.models import (
    DocumentMetadata,
    GenerateRequest,
    GenerateResult,
    GenerationStats,
)


def _payload_dict() -> dict:
    return {
        "document_id": "01HXAPI0000000000000000",
        "project_id": 1,
        "page_id": 1,
        "source": {
            "type": "md",
            "filename": "x.md",
            "mimetype": "text/markdown",
            "bytes": 10,
            "sha256": "0" * 64,
        },
        "full_text": "# Hello\n\nbody body body",
        "extraction_metadata": {"tool": "raw-md", "confidence": 1.0, "warnings": []},
    }


def _fake_result_for(req: GenerateRequest) -> GenerateResult:
    now = datetime.now(tz=UTC)
    md = DocumentMetadata(
        document_id=req.document_id,
        project_id=req.project_id,
        page_id=req.page_id,
        pipeline_version="test",
        source_type=req.source.type,
        source_uri=req.source.uri or "x",
        source_mimetype=req.source.mimetype,
        source_bytes=req.source.bytes,
        file_sha256=req.source.sha256,
        extraction_tool="raw-md",
        original_format="text/markdown",
        ingest_timestamp=now,
        title="Hello",
        abstract="ab",
        summary_short="ss",
        summary_long="sl",
        document_type="blog_post",
        domain="general",
    )
    return GenerateResult(
        document_id=req.document_id,
        metadata=md,
        # CN1 / kimi-k2.6: this used to be `"---\nx: 1\n---\n# Hello\n"` —
        # frontmatter this pipeline renders itself plus a bare heading, i.e.
        # an artefact with no content at all, standing in for a SUCCESSFUL
        # generation. `GET /tasks/{id}` now refuses to serve that, so the
        # double had to become a document instead of a shape.
        init_md="---\nx: 1\n---\n# Hello\n\nbody body body\n",
        init_md_token_count=10,
        generation=GenerationStats(
            started_at=now, finished_at=now,
            models_used=["fake"], tokens_in=0, tokens_out=0, cost_usd=0.0,
        ),
    )


@pytest.fixture(autouse=True)
def _disable_api_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    """In-process FastAPI tests run without API keys configured (which means
    `require_api_key` falls through to dev-mode no-auth). Pin this so a future
    `INDEXER_API_KEYS=somekey` value in the test environment doesn't suddenly
    break these tests with 401s."""
    from customgpt_indexer.settings import settings as _s
    monkeypatch.setattr(_s, "indexer_api_keys", "")


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def test_health(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_submit_and_poll_succeeds(client: TestClient) -> None:
    """In eager mode, submit returns 202 with a task_id; the work has
    already run by the time we GET /tasks/{id}."""
    async def fake_run_loop(req):
        return _fake_result_for(req)

    with patch("customgpt_indexer.tasks.run_loop", new=fake_run_loop):
        r = client.post("/tasks", json=_payload_dict())
    assert r.status_code == 202
    body = r.json()
    assert body["task_id"].startswith("tsk_")
    assert body["status"] == "queued"
    task_id = body["task_id"]

    poll = client.get(f"/tasks/{task_id}")
    assert poll.status_code == 200
    pj = poll.json()
    assert pj["status"] == "succeeded"
    assert pj["result"]["document_id"] == "01HXAPI0000000000000000"
    assert pj["result"]["metadata"]["title"] == "Hello"


def test_submit_invalid_payload_400(client: TestClient) -> None:
    r = client.post("/tasks", json={"document_id": "x"})  # missing required fields
    assert r.status_code == 422


def test_get_unknown_task_returns_queued(client: TestClient) -> None:
    """Celery returns PENDING for unknown task_ids — we surface that as 'queued'.
    This is intentional behavior; documenting it here so it doesn't regress."""
    r = client.get("/tasks/tsk_nonexistent")
    assert r.status_code == 200
    assert r.json()["status"] == "queued"


def test_failed_task_surfaces_error(client: TestClient) -> None:
    """Production behavior: submit ALWAYS returns 202 (the broker accepted the
    job), and the failure surfaces only in the polling response. Pinned —
    previously this test accepted either 202+failed OR 500, which made it
    impossible to fail when the failure path silently broke."""
    async def boom(req):
        raise RuntimeError("simulated failure")

    with patch("customgpt_indexer.tasks.run_loop", new=boom):
        r = client.post("/tasks", json=_payload_dict())
    assert r.status_code == 202, f"submit should always 202, got {r.status_code}"
    task_id = r.json()["task_id"]

    poll = client.get(f"/tasks/{task_id}")
    assert poll.status_code == 200
    body = poll.json()
    assert body["status"] == "failed", f"expected 'failed', got {body['status']}"
    assert body["error"], "error field must be populated on failure"
    assert "simulated failure" in body["error"]
