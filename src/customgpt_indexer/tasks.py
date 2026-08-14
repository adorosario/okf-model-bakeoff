"""Celery task definitions.

Wave 2 fixes integrated:
  - S8: worker traceback redaction (no Azure URLs / hex secrets in result store)
  - G2: idempotency cache (`(file_sha256, schema_version, pipeline_version)`
        → cached result; same payload twice = $0 + cache hit)
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import hashlib
import json
import logging
import re
import traceback
from collections.abc import Awaitable
from typing import Any

import redis

from customgpt_indexer.agent.loop import (
    EmptyArtifactError,
    assert_artifact_nonempty,
    has_partial_ledger,
    partial_ledger_of,
    run_loop,
)
from customgpt_indexer.celery_app import celery_app
from customgpt_indexer.logging_setup import bind_task_context, clear_task_context
from customgpt_indexer.models import GenerateRequest, format_cost_usd
from customgpt_indexer.settings import settings

# F5 fix: configure_logging() removed from import time — it was hijacking
# stdout to JSON for any CLI that imported tasks (bench, calibrate, etc.).
# The Celery worker triggers it via the worker_init signal in
# celery_app.py. The FastAPI app does it in lifespan startup.
log = logging.getLogger(__name__)


# ---------- S8: traceback redaction ----------

_WORKER_REDACT = [
    (re.compile(r"https?://[^\s'\"<>]+\.openai\.azure\.com[^\s'\"<>]*"), "[AZURE_ENDPOINT_REDACTED]"),
    (re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}"), "[ANTHROPIC_KEY_REDACTED]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{30,}"), "[OPENAI_KEY_REDACTED]"),
    (re.compile(r"(?i)(authorization|api[_-]?key|x-api-key)\s*[:=]\s*\S+"),
     r"\1=[REDACTED]"),
    (re.compile(r"\bapi-version=\d{4}-\d{2}-\d{2}[^\s'\"<>]*"), "api-version=[REDACTED]"),
]


def _redact_worker_text(s: str) -> str:
    out = s
    for pat, repl in _WORKER_REDACT:
        out = pat.sub(repl, out)
    return out[:4000]  # cap exception size


# ---------- G2: idempotency cache ----------


def _idempotency_key(req: GenerateRequest) -> str:
    """Cache-key tuple. F2 fix: includes the resolved cost_tier so a paid
    `ultrahigh` request never serves a cached `low`-tier result."""
    # Resolve the actual deployments for this request (so the key tracks
    # WHICH models would be used, not just settings defaults).
    from customgpt_indexer.agent.loop import _resolve_deployments
    extract_dep, compose_dep = _resolve_deployments(
        req.cost_tier.value if req.cost_tier else None
    )
    parts = [
        req.source.sha256,
        settings.schema_version,
        settings.pipeline_version,
        extract_dep,
        compose_dep,
        (req.cost_tier.value if req.cost_tier else "(default)"),
        str(req.page_id),
    ]
    return "indexer:idem:" + hashlib.sha256("|".join(parts).encode()).hexdigest()[:32]


def _redis_client() -> redis.Redis | None:
    """Best-effort Redis connection. Cache misses fall through to fresh runs."""
    try:
        return redis.from_url(settings.redis_url, socket_timeout=2.0)
    # Broad by design: any redis/URL/DNS failure must degrade to "no cache",
    # never take the task down. (Directive-free: BLE is not in the ruff
    # select list, so a suppression comment here would be dead weight.)
    except Exception as e:
        log.warning("idempotency cache disabled (no Redis): %s", e)
        return None


def _cache_lookup(req: GenerateRequest) -> dict[str, Any] | None:
    r = _redis_client()
    if r is None:
        return None
    try:
        raw = r.get(_idempotency_key(req))
        if raw:
            log.info("idempotency cache HIT for document_id=%s page_id=%s",
                     req.document_id, req.page_id)
            return json.loads(raw)
    except (redis.RedisError, json.JSONDecodeError) as e:
        log.warning("idempotency cache lookup failed: %s", e)
    return None


def _cache_store(req: GenerateRequest, result_dict: dict[str, Any], *, ttl_s: int = 7 * 24 * 3600) -> None:
    r = _redis_client()
    if r is None:
        return
    try:
        r.setex(_idempotency_key(req), ttl_s, json.dumps(result_dict, default=str))
    except (redis.RedisError, TypeError) as e:
        log.warning("idempotency cache store failed: %s", e)


# ---------- CN1: empty-artefact honesty at the service boundary -------------


def _cached_artifact_is_empty(cached: dict[str, Any], document_id: str) -> bool:
    """True when a cached payload holds an init.md with no content.

    Best-effort and fail-OPEN on a shape it does not understand: a cache
    entry we cannot parse is not evidence of emptiness, and refusing to serve
    every unfamiliar payload would be its own outage.
    """
    try:
        assert_artifact_nonempty(
            cached.get("init_md"),
            document_id=document_id,
            init_md_token_count=cached.get("init_md_token_count"),
        )
    except EmptyArtifactError:
        return True
    except Exception as e:  # unfamiliar payload shape — not proof of emptiness
        log.warning("could not check cached artefact for emptiness: %s", e)
    return False


def _failure_spend_note(task_id: str | None, exc: BaseException) -> str:
    """A human-readable ledger footer for a task that FAILED after paying.

    Never raises: losing the cost trail is bad, losing the original failure
    behind a bookkeeping error would be worse.
    """
    try:
        if not has_partial_ledger(exc):
            log.error(
                "Task %s failed and carried NO cost ledger: the money spent "
                "before the failure is UNKNOWN, not zero.", task_id,
            )
            return (
                " [spend: UNKNOWN — this failure carried no cost ledger, so what "
                "was billed before it cannot be reconstructed. Do not read the "
                "absence as $0.00.]"
            )
        from customgpt_indexer.models import (
            ledger_priced_subtotal_usd,
            unpriced_entries,
        )
        entries = partial_ledger_of(exc)
        floor = float(ledger_priced_subtotal_usd(entries))
        unpriced = len(unpriced_entries(entries))
        tokens_in = sum(int(e.tokens_in or 0) for e in entries)
        tokens_out = sum(int(e.tokens_out or 0) for e in entries)
        log.error(
            "Task %s FAILED after billing at least $%.6f (%d in / %d out tokens, "
            "%d unpriced call(s)). The task has no result; the spend is real.",
            task_id, floor, tokens_in, tokens_out, unpriced,
        )
        return (
            f" [spend before failure: >= ${floor:.6f} over {len(entries)} ledger "
            f"row(s), {tokens_in} in / {tokens_out} out tokens"
            + (f", {unpriced} unpriced call(s) so the true total is higher"
               if unpriced else "")
            + "; this is a FLOOR, and the failure does not refund it.]"
        )
    except Exception as e:  # pragma: no cover - defensive
        log.warning("could not summarize the partial ledger: %s", e)
        return " [spend: UNKNOWN — the partial ledger could not be summarized.]"


# ---------- async runner ----------


# Stage 0 lint fix: PEP 695 type parameter (UP047) replaces the module-level
# `T = TypeVar("T")`. Same generic signature; py312 is the floor already.
def _run_coro[T](coro: Awaitable[T]) -> T:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)  # type: ignore[arg-type]
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
        return ex.submit(lambda: asyncio.run(coro)).result()  # type: ignore[arg-type]


# ---------- The Celery task ----------


@celery_app.task(
    name="generate_init_md",
    bind=True,
    # G4 fix: retry on transient Azure failures with exponential backoff.
    autoretry_for=(ConnectionError, TimeoutError),
    retry_backoff=True,
    retry_backoff_max=300,
    retry_jitter=True,
    max_retries=5,
    # D1 (partial) fix: don't drop a task on worker crash.
    acks_late=True,
)
def generate_init_md(self, request_payload: dict[str, Any]) -> dict[str, Any]:
    """Run the agent loop on a GenerateRequest payload, return GenerateResult dict."""
    try:
        req = GenerateRequest.model_validate(request_payload)
    # Broad by design: model_validate can raise several exception types and
    # every one of them may echo caller input.
    except Exception as e:
        # Validation errors must be redacted too — Pydantic echoes input.
        raise RuntimeError(_redact_worker_text(f"invalid payload: {e}")) from None

    bind_task_context(
        task_id=self.request.id,
        document_id=req.document_id,
        project_id=req.project_id,
        page_id=req.page_id,
        sha256_prefix=req.source.sha256[:16],
        pipeline_version=settings.pipeline_version,
    )
    log.info(
        "Task %s starting; document_id=%s page_id=%s sha256=%s",
        self.request.id, req.document_id, req.page_id, req.source.sha256[:16],
    )

    # G2: idempotency cache check.
    cached = _cache_lookup(req)
    if cached is not None and _cached_artifact_is_empty(cached, req.document_id):
        # CN1 / kimi-k2.6: `_cache_store` now only ever runs on a result that
        # passed the empty-artefact gate, so nothing new can be poisoned. But
        # entries written BEFORE the gate existed have a 7-day TTL and are
        # still out there, and serving one would replay the exact defect —
        # `succeeded`, with an empty artefact, for free. Treat it as a MISS and
        # regenerate: self-healing, and the fresh run either produces content
        # or fails loudly.
        log.error(
            "idempotency cache entry for document_id=%s holds an EMPTY init.md "
            "(pre-gate poison); discarding it and regenerating.",
            req.document_id,
        )
        cached = None
    if cached is not None:
        log.info("Returning cached result for task %s", self.request.id)
        # Annotate the cache hit truthfully:
        #   - cost_usd stays as the historical generation cost (so dashboards
        #     can answer "what does this doc cost to produce?").
        #   - billable_cost_usd is set to 0.0 (so callers know THEY didn't pay).
        #   - cache_hit signals the replay so renderers can flag it loudly.
        # Previously cost_usd was forcibly zeroed, which made cache hits look
        # like fresh-but-free runs in HITL dashboards — a real-world bug the
        # /optimize-artefacts pass caught.
        if "generation" in cached:
            cached["generation"]["cache_hit"] = True
            cached["generation"]["billable_cost_usd"] = 0.0
        return cached

    try:
        result = _run_coro(run_loop(req))
    # Broad by design: every loop failure must pass through redaction before
    # it escapes into Celery's result backend.
    except Exception as e:
        # S8 fix: redact before re-raising so Celery's traceback storage
        # doesn't end up holding Azure URLs / API keys / api-version params.
        redacted = _redact_worker_text(traceback.format_exc())
        log.error("Task %s failed (redacted):\n%s", self.request.id, redacted)
        # CN1 / kimi-k2.6: Celery's result backend keeps the exception STRING
        # and nothing else, so a failed task is where a partial ledger goes to
        # die — 30K billed output tokens with no record anywhere. The floor is
        # appended to the message the caller will read on `GET /tasks/{id}`,
        # and logged structurally beside it. Absence of a ledger says UNKNOWN,
        # never $0.00; that distinction is the whole point of `has_partial_
        # ledger` and collapsing it is how a crash comes to read as free.
        raise RuntimeError(
            _redact_worker_text(str(e) + _failure_spend_note(self.request.id, e))
        ) from None

    # D1 (cost-ledger ownership, one-line coupling): `generation.cost_usd` is
    # now `float | None` — None means the run contains a call with no verified
    # rate, so there IS no total. `%.4f` on None raises, which is the correct
    # reaction from arithmetic but a poor one from a log line, so the value is
    # rendered through `format_cost_usd`, which prints UNKNOWN rather than a
    # number that does not exist.
    log.info(
        "Task %s done; init_md_tokens=%d cost_usd=%s",
        self.request.id, result.init_md_token_count,
        format_cost_usd(
            result.generation.cost_usd,
            unpriced_calls=result.generation.unpriced_calls,
        ),
    )
    result_dict = result.model_dump(mode="json")
    _cache_store(req, result_dict)
    clear_task_context()
    return result_dict
