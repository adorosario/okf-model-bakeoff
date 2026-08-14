"""Celery app — Redis broker + result backend."""
from __future__ import annotations

from celery import Celery
from celery.signals import worker_process_init

from customgpt_indexer.settings import settings


@worker_process_init.connect
def _bootstrap_logging(**_kwargs: object) -> None:
    """F5 fix: structured-logs setup runs in WORKER bootstrap, not at
    import time of `tasks.py`. CLIs that import tasks for type-checking
    or test discovery no longer get their stdout hijacked to JSON."""
    from customgpt_indexer.logging_setup import configure_logging
    configure_logging()

celery_app = Celery(
    "customgpt_indexer",
    broker=settings.redis_url,
    backend=settings.redis_url,
    include=["customgpt_indexer.tasks"],
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    task_track_started=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    result_expires=24 * 60 * 60,  # 24h
    task_time_limit=15 * 60,  # 15 min hard kill
    task_soft_time_limit=10 * 60,  # 10 min soft warning
)
