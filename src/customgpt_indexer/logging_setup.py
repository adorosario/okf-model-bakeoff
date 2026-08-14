"""Structured-logging setup (Dean G5 fix).

Previous logging: stdlib `logging.getLogger(__name__)`, %-formatted, no
JSON, no request/correlation IDs, no Azure x-request-id correlation. An
operator chasing a bad task had grep + luck.

This module wires `structlog` so every log line is JSON, every line in a
task lifecycle carries `task_id` / `document_id` / `project_id`, and the
fields are queryable in any log aggregator (Loki, Datadog, CloudWatch).

Usage:
    from customgpt_indexer.logging_setup import configure_logging, bind_task_context
    configure_logging()
    log = structlog.get_logger()
    log.info("task_started", task_id=tid, document_id=did)
"""
from __future__ import annotations

import logging
import sys

import structlog


def configure_logging(level: str = "INFO") -> None:
    """Set up JSON structured logs to stdout. Idempotent."""
    log_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=log_level,
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,  # bound vars
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.dict_tracebacks,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


def bind_task_context(**fields: str | int) -> None:
    """Bind task-scoped vars (task_id, document_id, project_id, etc.)
    onto every subsequent log line in this contextvar scope.
    Use at the start of a Celery task / FastAPI request handler."""
    structlog.contextvars.bind_contextvars(**fields)


def clear_task_context() -> None:
    """Call at the end of a task to avoid leaking context across reuses."""
    structlog.contextvars.clear_contextvars()
