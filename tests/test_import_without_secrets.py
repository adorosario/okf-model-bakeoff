"""Module-import smoke tests — must succeed without Azure secrets in env.

Critic's P0 finding: COMPOSE_AGENT was constructed at module import time, so
pytest --collect-only died if AZURE_OPENAI_MAIN_KEY was empty. CI without
secrets couldn't even discover tests.

These tests force-clear the credential, reload the module, and assert that
neither the import nor a fresh test run blows up. The actual LLM call paths
remain protected by the runtime check inside `azure_client()`.
"""
from __future__ import annotations

import importlib
import os
import sys


def test_loop_import_without_azure_key() -> None:
    """Importing customgpt_indexer.agent.loop must succeed even when
    AZURE_OPENAI_MAIN_KEY is empty. Prior code constructed COMPOSE_AGENT at
    module top-level which transitively required the key."""
    prev_key = os.environ.get("AZURE_OPENAI_MAIN_KEY", "")
    os.environ["AZURE_OPENAI_MAIN_KEY"] = ""

    # Drop cached modules so we exercise a fresh import path.
    purged = []
    for mod_name in list(sys.modules.keys()):
        if mod_name.startswith("customgpt_indexer.agent"):
            purged.append(mod_name)
            del sys.modules[mod_name]
    # Also drop the cached settings so the empty env is picked up.
    if "customgpt_indexer.settings" in sys.modules:
        del sys.modules["customgpt_indexer.settings"]

    try:
        # The act under test:
        loop = importlib.import_module("customgpt_indexer.agent.loop")
        # Sanity: the module exposes its expected public symbols.
        assert hasattr(loop, "run_loop")
        assert hasattr(loop, "_safe_wrap_body")
    finally:
        # Restore env so other tests in this run aren't poisoned.
        os.environ["AZURE_OPENAI_MAIN_KEY"] = prev_key
        for mod_name in purged:
            sys.modules.pop(mod_name, None)


def test_loop_runtime_call_without_key_raises_clearly() -> None:
    """Belt-and-braces: even though import succeeds, the FIRST runtime call
    that needs the key should raise a clear, actionable error. We don't want
    a silent fallback to an unauthenticated request."""
    from customgpt_indexer.agent.azure_client import azure_client

    prev_key = os.environ.get("AZURE_OPENAI_MAIN_KEY", "")
    os.environ["AZURE_OPENAI_MAIN_KEY"] = ""

    try:
        # Drop the lru_cache and the settings so the empty env is picked up.
        azure_client.cache_clear()
        if "customgpt_indexer.settings" in sys.modules:
            del sys.modules["customgpt_indexer.settings"]
        # Also re-import azure_client so it sees fresh settings.
        import customgpt_indexer.agent.azure_client as ac_mod
        importlib.reload(ac_mod)
        ac_mod.azure_client.cache_clear()

        import pytest
        with pytest.raises(RuntimeError, match="AZURE_OPENAI_MAIN_KEY"):
            ac_mod.azure_client()
    finally:
        os.environ["AZURE_OPENAI_MAIN_KEY"] = prev_key
        # Reload again so subsequent tests see the real env.
        import customgpt_indexer.agent.azure_client as ac_mod
        importlib.reload(ac_mod)
        ac_mod.azure_client.cache_clear()
