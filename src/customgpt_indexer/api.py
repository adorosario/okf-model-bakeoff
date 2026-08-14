"""FastAPI app — POST /tasks (submit), GET /tasks/{id} (poll)."""
from __future__ import annotations

import logging
import re
from typing import Any

from celery.result import AsyncResult
from fastapi import Depends, FastAPI, Header, HTTPException, status
from ulid import ULID

from customgpt_indexer.agent.loop import (
    EmptyArtifactError,
    assert_result_artifact_nonempty,
)
from customgpt_indexer.celery_app import celery_app
from customgpt_indexer.models import (
    GenerateRequest,
    GenerateResult,
    TaskState,
    TaskStatusResponse,
    TaskSubmitResponse,
)
from customgpt_indexer.settings import settings
from customgpt_indexer.tasks import generate_init_md

log = logging.getLogger(__name__)

# Redaction patterns for the user-visible `error` field on /tasks/{id}.
# Full exceptions go to the worker log; we only surface a sanitized message
# so an upstream URL/key that ends up in an exception string never leaks.
#
# Reviewer P1 finding: the previous catch-all `\b[A-Za-z0-9]{32,}\b` regex
# destroyed legitimate SHA-256 file hashes, OpenAI request IDs, and base64
# payloads — operators lost the ability to correlate failures to source docs.
# These patterns now target only KNOWN secret shapes, so debugging info that
# is ALSO long-and-alphanumeric (file_sha256, x-request-id, etc.) survives.
_REDACT_PATTERNS = [
    # Bearer tokens (HTTP Authorization headers).
    (re.compile(r"Bearer\s+\S+", re.I), "Bearer [REDACTED]"),
    # OpenAI / Anthropic-style API keys (well-known prefixes).
    (re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}"), "[REDACTED_API_KEY]"),
    # Azure OpenAI keys are 32-char hex; redact only when proximate to a key
    # name (anything ending in _key / -key / x-api-key / authorization).
    # Bare 32-char hex elsewhere survives — that's the trade-off the
    # reviewer asked for (preserve sha256/request-ids).
    (re.compile(r"(?i)([a-z][a-z0-9_-]*[_-]?key|x-api-key|authorization)\s*[:=]\s*[A-Fa-f0-9]{32,}"),
     r"\1=[REDACTED_API_KEY]"),
    # Generic key=value where the value looks high-entropy AND the key name
    # contains 'token' / 'secret' / 'password'.
    (re.compile(r"(?i)\b(token|secret|password|passwd)\s*[:=]\s*\S+"),
     r"\1=[REDACTED]"),
    # URL credentials (https://user:pass@host).
    (re.compile(r"(https?://)[^/@\s:]+:[^/@\s]+@"), r"\1[REDACTED]@"),
]


def _redact(msg: str | None) -> str | None:
    if not msg:
        return msg
    out = msg
    for pat, repl in _REDACT_PATTERNS:
        out = pat.sub(repl, out)
    return out[:500]  # cap message length

app = FastAPI(
    title="CustomGPT.ai File Indexer (POC)",
    description="Per-document init.md + structured metadata generator.",
    version="0.1.0",
)


# F6 fix: production-mode interlock + warning logging at startup.
@app.on_event("startup")
async def _check_auth_posture() -> None:
    """Refuse to start with no API keys when ENVIRONMENT=production. In
    dev, log a WARNING (not DEBUG) so a forgotten env var is loud."""
    import os

    from customgpt_indexer.logging_setup import configure_logging
    configure_logging()  # F5 fix: do it at app startup, not module import

    keys_set = bool(settings.allowed_api_keys)
    env = (settings.environment or os.environ.get("ENVIRONMENT", "dev")).lower()
    if env == "production" and not keys_set:
        raise RuntimeError(
            "ENVIRONMENT=production but INDEXER_API_KEYS is empty. "
            "API auth would be silently disabled. Refusing to start."
        )
    if not keys_set:
        log.warning(
            "API auth DISABLED — INDEXER_API_KEYS is empty. "
            "Acceptable for dev; set ENVIRONMENT=production to interlock."
        )
    else:
        log.info("API auth enabled with %d key(s)", len(settings.allowed_api_keys))


# ---------- S2 fix: API-key auth ----------

async def require_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> str:
    """Reject requests lacking a valid X-API-Key header.

    Allowlist comes from `INDEXER_API_KEYS` (comma-separated). When the
    list is empty, auth is DISABLED (dev convenience) — but a startup
    warning is logged so it can't ship to prod silently.
    """
    allowed = settings.allowed_api_keys
    if not allowed:
        # Dev mode: no keys configured. Log once via the access path.
        log.debug("API auth disabled (INDEXER_API_KEYS empty)")
        return "dev-no-auth"
    if not x_api_key or x_api_key not in allowed:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="missing or invalid X-API-Key",
            headers={"WWW-Authenticate": "ApiKey"},
        )
    return x_api_key


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/tasks", response_model=TaskSubmitResponse, status_code=202)
async def submit_task(
    request: GenerateRequest,
    _api_key: str = Depends(require_api_key),
) -> TaskSubmitResponse:
    task_id = f"tsk_{ULID()}"
    async_result: AsyncResult = generate_init_md.apply_async(
        args=[request.model_dump(mode="json")],
        task_id=task_id,
    )
    log.info("Submitted task_id=%s celery_id=%s document_id=%s", task_id, async_result.id, request.document_id)
    return TaskSubmitResponse(
        task_id=task_id,
        status=TaskState.queued,
        result_url=f"/tasks/{task_id}",
    )


_CELERY_TO_STATE = {
    "PENDING": TaskState.queued,
    "RECEIVED": TaskState.queued,
    "STARTED": TaskState.running,
    "RETRY": TaskState.running,
    "SUCCESS": TaskState.succeeded,
    "FAILURE": TaskState.failed,
    "REVOKED": TaskState.failed,
}


@app.get("/tasks/{task_id}", response_model=TaskStatusResponse)
async def get_task(
    task_id: str,
    _api_key: str = Depends(require_api_key),
) -> TaskStatusResponse:
    async_result = AsyncResult(task_id, app=celery_app)
    state = _CELERY_TO_STATE.get(async_result.state, TaskState.queued)

    result_obj: GenerateResult | None = None
    error: str | None = None

    if state == TaskState.succeeded:
        try:
            payload: Any = async_result.result
            result_obj = GenerateResult.model_validate(payload)
            # CN1 / kimi-k2.6: LAST LINE OF DEFENCE. `loop.run_loop` refuses to
            # return an empty artefact and `tasks.py` refuses to serve a
            # pre-gate cache entry holding one, so nothing should reach here —
            # but this endpoint is what a caller believes, and a result that
            # predates both gates (already in Celery's result backend, or
            # replayed from an older worker) would otherwise be answered
            # `status: "succeeded"` with an empty `init_md` and no error at
            # all. That is the original defect, served over HTTP.
            assert_result_artifact_nonempty(result_obj)
        # Stage 0: dropped a dead BLE001 suppression directive here (RUF100).
        # It was unused under the current ruff config AND would stay unused if
        # BLE were enabled -- BLE001 does not fire on a blind except whose
        # handler calls log.exception(), which this one does.
        except EmptyArtifactError as e:
            log.error("task %s SUCCEEDED with an empty artefact: %s", task_id, e)
            state = TaskState.failed
            result_obj = None  # never hand back the empty artefact as a result
            error = _redact(str(e))
        except Exception as e:
            log.exception("Result deserialization failed for %s", task_id)
            state = TaskState.failed
            error = f"result deserialization failed: {e}"
    elif state == TaskState.failed:
        raw = str(async_result.result) if async_result.result is not None else "unknown error"
        log.warning("task %s failed; raw_error=%r", task_id, raw)
        error = _redact(raw)

    return TaskStatusResponse(
        task_id=task_id,
        status=state,
        started_at=getattr(async_result, "date_started", None),
        finished_at=getattr(async_result, "date_done", None),
        result=result_obj,
        error=error,
    )


@app.delete("/tasks/{task_id}", status_code=204)
async def cancel_task(
    task_id: str,
    _api_key: str = Depends(require_api_key),
) -> None:
    async_result = AsyncResult(task_id, app=celery_app)
    if async_result.state in {"SUCCESS", "FAILURE", "REVOKED"}:
        raise HTTPException(status_code=409, detail=f"task already terminal: {async_result.state}")
    async_result.revoke(terminate=True)
