"""Shared pytest fixtures.

Sets up Celery in EAGER mode so tasks run inline in the test process —
no broker, no worker container, no flakiness. Real LLM calls are NOT
made unless the test is explicitly marked @pytest.mark.live.
"""
from __future__ import annotations

import os
from collections.abc import Generator

import pytest

os.environ.setdefault("CELERY_TASK_ALWAYS_EAGER", "1")


@pytest.fixture(autouse=True)
def _no_idempotency_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bypass the production Redis idempotency cache in unit tests.

    Tests share fixture payloads (same sha256), so without this every
    test after the first sees a stale cached result. Patches the cache
    helpers in tasks.py to no-ops."""
    import customgpt_indexer.tasks as tasks_mod
    monkeypatch.setattr(tasks_mod, "_cache_lookup", lambda req: None)
    monkeypatch.setattr(tasks_mod, "_cache_store", lambda req, result, ttl_s=0: None)


@pytest.fixture(autouse=True)
def _no_classifier_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """Disable the polite-reclass separate-classifier LLM call in unit tests.

    Without this, mocked-loop tests fire a REAL Azure call inside the
    classifier pass — slow + costs money + flaky. Tests that want to
    exercise the classifier explicitly should patch this back.

    We patch BOTH the `classify` source module AND the `loop` module's
    re-export so that test_import_without_secrets' re-import doesn't
    bypass the mock by re-binding the name from a fresh `classify`."""
    import customgpt_indexer.agent.classify as classify_mod
    import customgpt_indexer.agent.loop as loop_mod

    async def _noop(*args: object, **kwargs: object) -> None:
        return None
    monkeypatch.setattr(classify_mod, "classify_via_separate_pass", _noop)
    monkeypatch.setattr(loop_mod, "classify_via_separate_pass", _noop)


@pytest.fixture(autouse=True)
def _eager_celery() -> Generator[None, None, None]:
    """Force Celery into eager mode so apply_async runs inline."""
    from customgpt_indexer.celery_app import celery_app

    prev = (
        celery_app.conf.task_always_eager,
        celery_app.conf.task_eager_propagates,
        celery_app.conf.task_store_eager_result,
    )
    celery_app.conf.task_always_eager = True
    celery_app.conf.task_eager_propagates = False  # let exceptions surface as task FAILURE
    celery_app.conf.task_store_eager_result = True  # AsyncResult(...).result still works
    yield
    (
        celery_app.conf.task_always_eager,
        celery_app.conf.task_eager_propagates,
        celery_app.conf.task_store_eager_result,
    ) = prev


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "live: requires real Azure OpenAI access")
    config.addinivalue_line("markers", "slow: long-running benchmark or end-to-end test")
