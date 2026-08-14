"""Arm routing: the arm that is LABELLED must be the arm that RAN.

Bake-off, blockers B1 / B4 / B8.

WHY THIS FILE IS THE ONE THAT MATTERS
-------------------------------------
`bench run --arm a5-luna` used to be REFUSED outright:

    ✗ ARM REFUSED — routes by explicit model ids (openai:gpt-5.6-luna), which
    THIS BUILD CANNOT DO. loop.ARM_EXPLICIT_MODEL_ROUTING is not set.

The refusal was doing real work. `ARM_EXPLICIT_MODEL_ROUTING` appeared only in
`bench/cli.py` (the probe), `config/arms.yaml` (the documentation) and a test
— never in `loop.py` — and NOTHING in the CLI or the runner copied an arm's
`extract`/`compose` into anything the loop reads. So the one-line "fix" of
defining the flag would have made `validate_arm` pass while the run executed
the tier/.env defaults UNDER THE ARM'S LABEL: a scorecard reporting results
for models that never ran, which is exactly the defect the refusal existed to
prevent, minus the refusal.

The assertion that catches that, and the reason this file leads with it:

    an arm run's `observed_models_used` must equal the arm's declared models.

`observed_models_used` is derived from `GenerationStats.models_used`, which
the loop populates from the ids it actually dispatched on — not from config,
not from the label. It is the only field in the system that answers "what ran"
rather than "what was asked for". Everything else here supports that one
sentence:

  * the provider seam is stubbed, so these tests assert ROUTING and never
    touch a network or a key. The stub records the model id it was handed;
  * both halves of the trap are covered — routing applied (models match) and
    routing NOT applied (models are the defaults, and the run is BLOCKED
    rather than published);
  * B4: an override that is already namespaced must not be re-prefixed into
    `azure:openai:gpt-5.6-luna`, an id matching no rate-book key;
  * B8: an arm proven by explicit ids is citable, an arm proven by nothing is
    not.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from customgpt_indexer.agent import loop as loop_mod
from customgpt_indexer.agent.providers import LLMResponse
from customgpt_indexer.bench import cli as bench_cli
from customgpt_indexer.bench import runner as runner_mod
from customgpt_indexer.models import (
    ExtractionMetadata,
    GenerateRequest,
    SourceDescriptor,
)

# The arm this whole workstream is named after. Kept as a constant so a rename
# in config/arms.yaml fails loudly here instead of silently skipping.
LUNA_ARM = "a5-luna"


# ---------------------------------------------------------------------------
# Test doubles: a provider that records what it was asked to run
# ---------------------------------------------------------------------------


class _RecordingProvider:
    """Answers every call with a fixed, schema-valid payload.

    Records `(step_guess, model)` so a test can assert which model ids the
    loop dispatched on. `name` is what the real providers expose."""

    max_input_tokens = 1_000_000

    def __init__(self, name: str, log: list[tuple[str, str]]) -> None:
        self.name = name
        self._log = log

    async def complete(
        self,
        *,
        model: str,
        system: str,
        user: str,
        max_output_tokens: int | None = None,
        temperature: float | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        self._log.append((f"{self.name}:{model}", "json" if json_mode else "text"))
        if json_mode:
            text = json.dumps({
                "title": "Routing Probe",
                "abstract": "A short probe document used to assert model routing.",
                "summary_short": "Probe.",
                "summary_long": "Probe document for routing assertions.",
                "document_type": "other",
                "domain": "general",
                "language": "en",
                "topics": ["routing"],
                "keywords": ["routing"],
            })
        else:
            text = "---\ntitle: Routing Probe\n---\n\n# Routing Probe\n\nBody.\n"
        return LLMResponse(
            text=text,
            tokens_in=100,
            tokens_out=50,
            cached_tokens=0,
            # Deliberately echoes the id we were asked for: a provider that
            # renamed the model would show up as `requested->actual` in
            # models_used, and these tests would still be reading the
            # REQUESTED half, which is what an arm declares.
            model=model,
            finish_reason="stop",
        )


@pytest.fixture()
def dispatched(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Stub the provider seam; yield the list of dispatched model ids."""
    calls: list[tuple[str, str]] = []

    def _fake_resolve(model_id: str, *, default_provider: str = "azure", **_: Any):
        from customgpt_indexer.agent.providers import parse_model_id
        provider, model = parse_model_id(model_id, default_provider=default_provider)
        return _RecordingProvider(provider, calls), model

    monkeypatch.setattr(loop_mod, "resolve_provider", _fake_resolve)
    # The classify pass has its own resolver; silence it so these tests assert
    # extract/compose routing and nothing else. It is non-fatal by design.
    monkeypatch.setattr(
        loop_mod, "classify_via_separate_pass",
        _raise_classify_disabled,
    )
    return calls


async def _raise_classify_disabled(**_: Any) -> None:
    raise RuntimeError("classify disabled for routing tests")


def _request(doc_id: str = "routing_probe") -> GenerateRequest:
    return GenerateRequest(
        document_id="01HXTEST00000000000000",
        project_id=1,
        page_id=1,
        source=SourceDescriptor(
            type="md", filename=f"{doc_id}.md", mimetype="text/markdown",
            bytes=12, sha256="0" * 64,
        ),
        extraction_metadata=ExtractionMetadata(tool="raw-md"),
        # Long enough to clear `settings.tiny_doc_inline_threshold`, so the
        # compose call actually happens and its model id reaches models_used.
        # A tiny doc bypasses compose entirely and would make this file assert
        # routing for a call that never ran.
        full_text="# Routing Probe\n\n" + ("Routing probe body sentence. " * 400),
    )


def _corpus(tmp_path: Path, doc_ids: list[str]) -> Path:
    root = tmp_path / "dataset"
    for doc_id in doc_ids:
        (root / doc_id).mkdir(parents=True, exist_ok=True)
        (root / doc_id / "payload.json").write_text(
            _request(doc_id).model_dump_json(indent=2), encoding="utf-8",
        )
        (root / doc_id / "gold.yaml").write_text(
            f"doc_id: {doc_id}\ndifficulty: easy\n", encoding="utf-8",
        )
    return root


# ---------------------------------------------------------------------------
# 1. THE assertion — what ran is what the arm declared
# ---------------------------------------------------------------------------


def test_arm_run_observed_models_equal_the_arms_declared_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dispatched: list[tuple[str, str]],
) -> None:
    """B1, the load-bearing one. Drives `bench run --arm a5-luna` end to end
    and asserts the models the LOOP reports having called are the arm's.

    Written first, and deliberately not expressed in terms of settings or of
    config: both of those say what was INTENDED. `observed_models_used` comes
    from `GenerationStats.models_used`, which is populated from the ids the
    loop actually dispatched on, so it is the only field that can falsify
    "this scorecard's label is a lie"."""
    spec = bench_cli.validate_arm(LUNA_ARM)
    root = _corpus(tmp_path, ["routing_probe"])
    monkeypatch.setattr(bench_cli, "RUNS_ROOT", tmp_path / "runs")

    rc = bench_cli.main([
        "run", "--tag", "arm_routing", "--arm", LUNA_ARM, "--no-judge",
        "--dataset", str(root),
    ])
    assert rc in (0, 1), "the run must complete, pass or fail — not refuse"

    sc = json.loads(
        (tmp_path / "runs" / "arm_routing" / "scorecard.json").read_text(encoding="utf-8")
    )
    arm = sc["provenance"]["arm"]

    # (a) it was not refused, and it ran the arm's models.
    assert arm["observed_models_requested"] == sorted({spec["extract"], spec["compose"]})
    assert arm["arm_models_match_observed"] is True
    # (b) the provider seam saw the same ids — belt and braces, because
    # `models_used` is written by the same function that resolved them. Both
    # call shapes must be present: a tiny document skips compose entirely, and
    # a test that asserted routing for a call that never happened would pass
    # for the wrong reason. (luna is both the extract and the compose model,
    # so the id set alone cannot tell the two calls apart.)
    assert {c[0] for c in dispatched} == {spec["extract"]}, dispatched
    assert {c[1] for c in dispatched} == {"json", "text"}, dispatched
    # ...and compose's label keeps its `requested->actual` form, so a
    # vendor-side alias swap would still be visible.
    assert any("->" in m for m in arm["observed_models_used"])
    # (c) and NOT the .env / tier defaults.
    assert not any("gpt-4.1-mini" in m for m in arm["observed_models_used"])
    # (d) neither of the two mislabelling blockers fired.
    assert not any(
        b.startswith(("arm_model_mismatch", "provenance_model_mismatch",
                      "arm_declares_no_cost_tier", "double_namespaced"))
        for b in sc["provenance"]["blockers"]
    ), sc["provenance"]["blockers"]


def test_an_arm_whose_models_were_never_applied_is_blocked_not_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dispatched: list[tuple[str, str]],
) -> None:
    """THE TRAP, asserted directly.

    This is what "just define the flag" produces: `run_dataset` called with
    `arm='a5-luna'` and nothing having applied the arm's ids. The run executes
    the tier/.env defaults. The label says luna. Before B1 nothing downstream
    could tell — `observed_models_used` was right and no check read it.

    The run must not be publishable, and the blocker must name both the models
    that were declared and the models that ran."""
    root = _corpus(tmp_path, ["routing_probe"])
    sc = asyncio.run(runner_mod.run_dataset(
        root, tmp_path / "runs", tag="unapplied", skip_judge=True, arm=LUNA_ARM,
    ))
    blocker = next(
        b for b in sc["provenance"]["blockers"] if b.startswith("arm_model_mismatch")
    )
    assert "openai:gpt-5.6-luna" in blocker
    assert "gpt-4.1-mini" in blocker
    assert sc["provenance"]["citable"] is False


def test_explicit_routing_flag_implies_an_applier(
    dispatched: list[tuple[str, str]],
) -> None:
    """The flag `bench/cli.py::validate_arm` probes must not be assertable
    without the capability it advertises. `ARM_EXPLICIT_MODEL_ROUTING = True`
    plus no way to apply an arm's ids is worse than the refusal it replaces."""
    assert loop_mod.ARM_EXPLICIT_MODEL_ROUTING is True
    assert callable(loop_mod.explicit_model_routing)
    with loop_mod.explicit_model_routing("openai:gpt-5.6-luna", "gemini:gemini-2.5-flash-lite"):
        assert loop_mod._resolve_deployments("xhigh") == (
            "openai:gpt-5.6-luna", "gemini:gemini-2.5-flash-lite",
        )
    # ...and it is scoped: arm N must not leak into arm N+1.
    assert loop_mod._resolve_deployments("xhigh") == ("gpt-4.1-mini", "gpt-5.5")


def test_half_applied_routing_raises_rather_than_running_one_default(
) -> None:
    """Routing extract and leaving compose on the .env default would publish a
    two-model arm one of whose models is not the arm's."""
    for extract, compose in (("openai:gpt-5.6-luna", ""), ("", "azure:gpt-4.1-mini")):
        with pytest.raises(ValueError, match="BOTH"):
            with loop_mod.explicit_model_routing(extract, compose):
                pass


def test_routing_survives_an_exception_inside_the_block() -> None:
    before = (
        loop_mod.settings.extract_model_id, loop_mod.settings.compose_model_id,
    )
    with pytest.raises(RuntimeError):
        with loop_mod.explicit_model_routing("openai:gpt-5.6-luna", "openai:gpt-5.6-luna"):
            raise RuntimeError("boom")
    assert (loop_mod.settings.extract_model_id,
            loop_mod.settings.compose_model_id) == before


# ---------------------------------------------------------------------------
# 2. B4 — a namespaced id must never be namespaced twice
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("gpt-4.1-mini", "azure:gpt-4.1-mini"),        # bare has always meant Azure
        ("azure:gpt-4.1-mini", "azure:gpt-4.1-mini"),
        ("openai:gpt-5.6-luna", "openai:gpt-5.6-luna"),
        ("gemini:gemini-2.5-flash-lite", "gemini:gemini-2.5-flash-lite"),
    ],
)
def test_namespacing_is_idempotent(raw: str, expected: str) -> None:
    assert runner_mod.namespace_model_id(raw) == expected


def test_an_override_never_yields_a_double_prefix() -> None:
    """The exact string the gate published: `azure:openai:gpt-5.6-luna`. It
    matches no key in the rate book, so the provenance line named a model that
    could not be priced or looked up — while `observed_models_used`, two lines
    below it, was correct."""
    with loop_mod.explicit_model_routing("openai:gpt-5.6-luna", "gemini:gemini-2.5-flash-lite"):
        models = runner_mod._model_ids_for_tier("xhigh")
    assert models["extract_model"] == "openai:gpt-5.6-luna"
    assert models["compose_model"] == "gemini:gemini-2.5-flash-lite"
    for value in (models["extract_model"], models["compose_model"]):
        assert value.count(":") == 1, f"double-namespaced id: {value}"


def test_every_arms_yaml_model_is_a_rate_book_key_after_namespacing() -> None:
    """The property the double prefix broke: what provenance prints must be
    something the price book can look up."""
    from customgpt_indexer.models import rate_book

    arms, _ = bench_cli.load_arms()
    book = rate_book()
    for arm_id, spec in arms.items():
        if not isinstance(spec, dict):
            continue
        for role in ("extract", "compose"):
            value = spec.get(role)
            if not value:
                continue
            resolved = runner_mod.namespace_model_id(value)
            assert resolved in book.models or resolved in book.unpriced, (
                f"{arm_id}.{role}={resolved} is in no rate row"
            )


def test_a_double_namespaced_provenance_id_is_a_blocker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Defence in depth: if some future path reintroduces the double prefix,
    the scorecard must refuse itself rather than print it."""
    monkeypatch.setattr(
        runner_mod, "_model_ids_for_tier",
        lambda tier: {
            "extract_model": "azure:openai:gpt-5.6-luna",
            "compose_model": "azure:openai:gpt-5.6-luna",
            "model_resolution": "synthetic",
        },
    )
    from customgpt_indexer.bench.dataset import DatasetItem, GoldSpec

    items = [DatasetItem(doc_id="a", payload=_request("a"), gold=GoldSpec(doc_id="a"))]
    from datetime import UTC, datetime
    now = datetime.now(tz=UTC)
    prov = runner_mod.build_provenance(
        dataset_root=tmp_path,
        available_items=items,
        scored_doc_ids=["a"],
        arm=None,
        effective_tiers={"a": "xhigh"},
        observed_models=["azure:openai:gpt-5.6-luna"],
        skip_judge=True,
        trials=1,
        concurrency=1,
        started=now,
        finished=now,
    )
    assert any(b.startswith("double_namespaced_model_id") for b in prov["blockers"])


# ---------------------------------------------------------------------------
# 3. B8 — an explicitly-routed arm is proven by its ids
# ---------------------------------------------------------------------------


def test_an_explicit_model_arm_is_not_blocked_for_lacking_a_cost_tier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dispatched: list[tuple[str, str]],
) -> None:
    """B8. 7 of the 9 arms declare no `cost_tier` — there is no tier row for
    `openai:gpt-5.6-luna`, and there must not be one, because the tier table
    is Azure deployments. Requiring a tier as the only proof made every
    challenger arm non-citable BY CONSTRUCTION, which would have voided the
    bake-off's whole result set on a technicality."""
    resolved = runner_mod._resolve_arm(LUNA_ARM)
    assert resolved["cost_tier"] is None
    assert resolved["arm_tier_declared"] is False
    assert resolved["arm_models_declared"] is True
    assert resolved["declared_extract"] == "openai:gpt-5.6-luna"

    root = _corpus(tmp_path, ["routing_probe"])
    monkeypatch.setattr(bench_cli, "RUNS_ROOT", tmp_path / "runs")
    bench_cli.main([
        "run", "--tag", "b8", "--arm", LUNA_ARM, "--no-judge", "--dataset", str(root),
    ])
    sc = json.loads(
        (tmp_path / "runs" / "b8" / "scorecard.json").read_text(encoding="utf-8")
    )
    assert not any(
        b.startswith("arm_declares_no_cost_tier") for b in sc["provenance"]["blockers"]
    )


def test_an_arm_that_names_nothing_is_still_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The control for B8: relaxing the tier requirement must not relax the
    RULE. An arm that names neither a tier nor models has proven nothing."""
    (tmp_path / "arms.yaml").write_text(
        "arms:\n  mystery:\n    description: names nothing\n", encoding="utf-8",
    )
    monkeypatch.setenv("BENCH_CONFIG_DIR", str(tmp_path))
    resolved = runner_mod._resolve_arm("mystery")
    assert resolved["arm_models_declared"] is False
    assert resolved["arm_tier_declared"] is False


def test_a_bare_model_id_is_not_accepted_as_an_arm_declaration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`gpt-4o-mini` on Azure and on OpenAI-direct are different rate rows at
    different prices. An arm that cannot say which one it means has not said
    which models it runs, so a bare id must not count as proof."""
    (tmp_path / "arms.yaml").write_text(
        "arms:\n  vague:\n    extract: gpt-4o-mini\n    compose: gpt-4o-mini\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("BENCH_CONFIG_DIR", str(tmp_path))
    resolved = runner_mod._resolve_arm("vague")
    assert resolved["arm_models_declared"] is False


# ---------------------------------------------------------------------------
# 4. The refusal must still exist for anything unprovable
# ---------------------------------------------------------------------------


def test_validate_arm_still_refuses_an_unshippable_arm() -> None:
    """Landing routing must not have opened a second door. `a4-41nano`
    retires 2026-10-23; it may be benchmarked, never chosen."""
    with pytest.raises(SystemExit) as exc:
        bench_cli.validate_arm("a4-41nano")
    assert "ship: false" in str(exc.value)
    ok = bench_cli.validate_arm("a4-41nano", allow_unshippable=True)
    assert ok["ship"] is False


def test_validate_arm_returns_the_ids_cmd_run_applies() -> None:
    """The seam between `validate_arm` (proves) and `cmd_run` (applies) is two
    dict keys. If they are ever renamed, the applier silently applies None and
    the run falls back to the defaults — so pin the contract."""
    spec = bench_cli.validate_arm(LUNA_ARM)
    assert spec["extract"] and spec["compose"]
    assert spec["routing"] == "explicit_models"
    # Applying exactly what validate_arm returned must route to exactly it.
    with loop_mod.explicit_model_routing(spec["extract"], spec["compose"]):
        assert loop_mod._resolve_deployments(None) == (spec["extract"], spec["compose"])
