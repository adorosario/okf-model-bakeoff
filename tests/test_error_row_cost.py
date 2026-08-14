"""A crashed document spent real money. Never publish it as $0.00.

Bake-off, blocker B5.

THE DEFECT, REPRODUCED
----------------------
`openai:gpt-4.1-mini` on `faq_billing` crashed on schema validation
(`entities[4].type='email'` is not in the enum) AFTER two paid calls. What the
run published:

    row:        cost_usd=null  cost_lower_bound_usd=null
                cost_confidence=null  unpriced_calls=null
    aggregate:  total_cost_usd=0  total_cost_usd_confidence="priced"
                n_unpriced_calls=0

Money was spent and the scorecard said, with full confidence, that it was
free. This is the same defect class the nullable-cost work closed for UNPRICED
rows — a missing thing rendering as a good value — left live for ERROR rows.

WHY IT IS WORSE THAN A ROUNDING ERROR
-------------------------------------
The bake-off compares arms that DIFFER IN CRASH RATE. An arm whose documents
crash contributes their spend to the invoice and nothing to the total, so the
crashier the arm, the cheaper it reads. The error is not noise around the true
cost; it is a bias whose sign always favours the worse model. A cost column
built this way does not just mislead, it inverts the ranking.

WHAT IS ENFORCED HERE
---------------------
  1. an error row's `cost_usd` is null — ALWAYS, for every input. The document
     did not finish; its total does not exist;
  2. its FLOOR is real, published, and includes the calls billed before the
     crash (carried out of the loop on the exception, see
     `loop.attach_partial_ledger`);
  3. any error row poisons `aggregate.total_cost_usd` to null and downgrades
     the confidence away from "priced";
  4. "no ledger at all" is `unknown`, not `$0.00`. An empty ledger (failure
     before the first billable call) is a knowable floor of zero; a missing
     one means nobody was counting.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from customgpt_indexer.agent import loop as loop_mod
from customgpt_indexer.bench import runner as runner_mod
from customgpt_indexer.models import (
    ExtractionMetadata,
    GenerateRequest,
    SourceDescriptor,
    build_ledger_entry,
)


def _request(doc_id: str) -> GenerateRequest:
    return GenerateRequest(
        document_id="01HXTEST00000000000000",
        project_id=1,
        page_id=1,
        source=SourceDescriptor(
            type="md", filename=f"{doc_id}.md", mimetype="text/markdown",
            bytes=12, sha256="0" * 64,
        ),
        extraction_metadata=ExtractionMetadata(tool="raw-md"),
        full_text="# Doc\n\n" + ("Body sentence for the fixture document. " * 200),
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


def _paid_entries(n: int = 2) -> list[Any]:
    """What a crash leaves behind: two billed calls AND the deterministic
    steps that were merely recorded.

    The skipped rows are here on purpose. A first cut derived "models billed"
    from `f"{provider}:{model}"` over EVERY row, so the deterministic survey
    step reported a model called
    `none:(skipped: deterministic (regex + tokenizer, no LLM))` and fired a
    false `arm_model_mismatch` on a live run. A spurious blocker is a
    confident wrong statement too — and one that teaches readers to ignore
    blockers, which is worse than the blocker being absent."""
    from customgpt_indexer.models import skipped_ledger_entry

    return [
        skipped_ledger_entry(step="survey", reason="deterministic (no LLM)"),
        *[
            build_ledger_entry(
                step=step, provider="azure", model="gpt-4.1-mini",
                tokens_in=10_000, tokens_out=1_000,
            )
            for step in ("extract", "classify")[:n]
        ],
        skipped_ledger_entry(step="relate", reason="deterministic (no LLM)"),
    ]


# ---------------------------------------------------------------------------
# 1. The channel: a crash carries its ledger out with it
# ---------------------------------------------------------------------------


def test_run_loop_attaches_the_ledger_it_had_spent_when_it_raised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The mechanism B5 rests on. Without it the runner sees a string and no
    numbers, and "no numbers" was rendering as zero."""
    async def _boom(req, ledger):  # type: ignore[no-untyped-def]
        ledger.extend(_paid_entries())
        raise ValueError("entities[4].type='email' is not a valid DocumentType")

    monkeypatch.setattr(loop_mod, "_run_loop", _boom)
    with pytest.raises(ValueError) as exc:
        asyncio.run(loop_mod.run_loop(_request("faq_billing")))

    assert loop_mod.has_partial_ledger(exc.value) is True
    entries = loop_mod.partial_ledger_of(exc.value)
    assert [e.step for e in entries] == ["survey", "extract", "classify", "relate"]
    assert sum(e.cost_usd or 0.0 for e in entries) > 0.0


def test_the_original_exception_is_re_raised_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`tasks.py` and `api.py` catch these. Wrapping them in a new exception
    type to carry the ledger would have changed error handling in files this
    change does not own — so the type, message and traceback are untouched and
    only an attribute is added."""
    class _Custom(RuntimeError):
        pass

    async def _boom(req, ledger):  # type: ignore[no-untyped-def]
        raise _Custom("exact message")

    monkeypatch.setattr(loop_mod, "_run_loop", _boom)
    with pytest.raises(_Custom, match="^exact message$"):
        asyncio.run(loop_mod.run_loop(_request("a")))


def test_a_scorer_crash_after_generation_also_keeps_the_ledger(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """The generation already happened and was BILLED. A scorer raising must
    not erase the money either — the same channel carries it."""
    from customgpt_indexer.bench.dataset import DatasetItem, GoldSpec

    class _Gen:
        ledger = _paid_entries()

    class _Result:
        generation = _Gen()

    async def _fake_run_loop(payload):  # type: ignore[no-untyped-def]
        return _Result()

    monkeypatch.setattr(runner_mod, "run_loop", _fake_run_loop)
    monkeypatch.setattr(
        runner_mod, "score_schema_validity",
        lambda r: (_ for _ in ()).throw(RuntimeError("scorer exploded")),
    )
    item = DatasetItem(doc_id="a", payload=_request("a"), gold=GoldSpec(doc_id="a"))
    with pytest.raises(RuntimeError, match="scorer exploded") as exc:
        asyncio.run(runner_mod._run_one(item, skip_judge=True))
    assert loop_mod.partial_ledger_of(exc.value)


# ---------------------------------------------------------------------------
# 2. The row
# ---------------------------------------------------------------------------


def test_an_error_row_publishes_its_floor_and_never_a_total() -> None:
    exc = RuntimeError("boom")
    loop_mod.attach_partial_ledger(exc, _paid_entries())
    row = runner_mod._error_row_cost(exc, [])

    assert row["cost_usd"] is None, "a document that did not finish has no total"
    assert row["cost_lower_bound_usd"] > 0.0
    assert row["cost_confidence"] == "lower_bound"
    assert row["unpriced_calls"] == 0
    assert any("CRASHED" in w for w in row["cost_warnings"])


def test_an_error_row_with_no_ledger_reads_unknown_not_zero() -> None:
    """Absence of a ledger is absence of evidence. `0.0` here would be the
    original defect wearing a floor's name."""
    row = runner_mod._error_row_cost(RuntimeError("boom"), [])
    assert row["cost_usd"] is None
    assert row["cost_lower_bound_usd"] is None
    assert row["cost_confidence"] == "unknown"
    assert row["unpriced_calls"] is None
    assert "UNAVAILABLE" in row["cost_ledger_source"]


def test_an_empty_ledger_is_a_known_floor_of_zero() -> None:
    """The distinction the previous test depends on: a failure BEFORE the
    first billable call really did cost nothing, and saying so is not the same
    as saying nothing."""
    exc = RuntimeError("rejected pathological body")
    loop_mod.attach_partial_ledger(exc, [])
    row = runner_mod._error_row_cost(exc, [])
    assert row["cost_lower_bound_usd"] == 0.0
    assert row["cost_confidence"] == "lower_bound"


# ---------------------------------------------------------------------------
# 3. The aggregate — the number a bake-off actually compares
# ---------------------------------------------------------------------------


def _run_with_a_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, with_ledger: bool,
) -> dict:
    """Two documents; the second crashes after two paid calls."""
    from customgpt_indexer.bench.rubric import CriterionResult

    class _Gen:
        def __init__(self) -> None:
            self.cost_usd = 0.01
            self.cost_lower_bound_usd = 0.01
            self.unpriced_calls = 0
            self.warnings: list[str] = []
            self.tokens_in = 10
            self.tokens_out = 5
            self.models_used = ["gpt-4.1-mini", "gpt-5.5"]
            self.ledger: list[Any] = []
            from datetime import UTC, datetime
            self.started_at = self.finished_at = datetime.now(tz=UTC)

    class _Ok:
        def __init__(self) -> None:
            self.generation = _Gen()
            self.init_md_token_count = 10

        def model_dump_json(self, indent: int = 2) -> str:
            return json.dumps({"init_md": "# stub"}, indent=indent)

    async def _fake_run_one(item, *, skip_judge, with_hhem=False):  # type: ignore[no-untyped-def]
        if item.doc_id == "crasher":
            exc = ValueError("entities[4].type='email' is not a valid DocumentType")
            if with_ledger:
                loop_mod.attach_partial_ledger(exc, _paid_entries())
            raise exc
        return _Ok(), [CriterionResult(name="format_compliance", score=1.0, weight=1.0)]

    monkeypatch.setattr(runner_mod, "_run_one", _fake_run_one)
    root = _corpus(tmp_path, ["ok_doc", "crasher"])
    return asyncio.run(runner_mod.run_dataset(
        root, tmp_path / "runs", tag="crash", skip_judge=True,
    ))


def test_a_crashed_document_poisons_the_suite_total(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The headline assertion. Before B5 this aggregate read
    `total_cost_usd: 0, total_cost_usd_confidence: "priced"`."""
    sc = _run_with_a_crash(tmp_path, monkeypatch, with_ledger=True)
    agg = sc["aggregate"]

    assert agg["total_cost_usd"] is None, (
        "a run that lost a document to a crash has no total — the surviving "
        "rows are a subset of the work that was paid for"
    )
    assert agg["total_cost_usd_confidence"] == "lower_bound"
    # The floor includes BOTH the survivor and the crash's partial spend.
    assert agg["total_cost_usd_lower_bound"] > 0.01

    prov = sc["provenance"]
    blocker = next(b for b in prov["blockers"] if b.startswith("cost_incomplete"))
    assert "crasher" in blocker
    assert "crashier arm" in blocker
    assert prov["citable"] is False
    assert prov["cost"]["confidence"] == "lower_bound"
    assert prov["cost"]["incomplete_reasons"]


def test_the_crashed_rows_spend_reaches_the_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Excluding the crash from the floor understates the run by exactly the
    amount the crashiest arm spends, which is the bias that inverts a
    ranking."""
    with_crash = _run_with_a_crash(tmp_path, monkeypatch, with_ledger=True)
    crash_row = next(r for r in with_crash["rows"] if r["doc_id"] == "crasher")
    floor = with_crash["aggregate"]["total_cost_usd_lower_bound"]
    assert crash_row["cost_lower_bound_usd"] > 0.0
    assert floor == pytest.approx(0.01 + crash_row["cost_lower_bound_usd"], abs=1e-4)


def test_a_crash_with_no_ledger_is_unknown_and_still_not_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sc = _run_with_a_crash(tmp_path, monkeypatch, with_ledger=False)
    agg = sc["aggregate"]
    assert agg["total_cost_usd"] is None
    assert agg["total_cost_usd_confidence"] == "unknown"
    assert agg["n_unpriced_calls"] is None
    assert any(
        b.startswith("cost_confidence_unknown") for b in sc["provenance"]["blockers"]
    )


def test_the_cost_note_states_this_runs_actual_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The note used to be a static lookup on `cost_confidence`, so a run
    whose ONLY problem was a crashed document read "at least one LLM call had
    NO verified rate row" — beside `unpriced_calls: 0`. A confident, specific,
    WRONG explanation is worse than a vague one: it sends the reader to fix
    the price book while the pipeline is what is broken."""
    sc = _run_with_a_crash(tmp_path, monkeypatch, with_ledger=True)
    note = sc["provenance"]["cost"]["note"]
    assert sc["provenance"]["cost"]["unpriced_calls"] == 0
    assert "no verified rate row" not in note.lower()
    assert "lost mid-run" in note
    assert "crasher" in note


def test_a_crashed_document_records_the_models_it_billed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real spend with no completed row behind it must not leave the model
    column blank — that is the same provenance hole one level down."""
    sc = _run_with_a_crash(tmp_path, monkeypatch, with_ledger=True)
    row = next(r for r in sc["rows"] if r["doc_id"] == "crasher")
    # Billable rows only: the deterministic survey/relate steps in the same
    # ledger are NOT models.
    assert row["models_billed"] == ["azure:gpt-4.1-mini"]
    assert sc["provenance"]["arm"]["observed_models_billed_on_failed_docs"] == [
        "azure:gpt-4.1-mini"
    ]


def test_a_crash_that_billed_a_model_the_arm_never_named_is_a_blocker(
    tmp_path: Path,
) -> None:
    """A partial observation is checked as a SUBSET — equality would fire on
    every crashed run (compose may never have been reached) — but a model the
    arm did not name is still money spent under a false label."""
    from datetime import UTC, datetime

    from customgpt_indexer.bench.dataset import DatasetItem, GoldSpec

    items = [DatasetItem(doc_id="a", payload=_request("a"), gold=GoldSpec(doc_id="a"))]
    now = datetime.now(tz=UTC)
    prov = runner_mod.build_provenance(
        dataset_root=tmp_path,
        available_items=items,
        scored_doc_ids=[],
        failed_docs={"a": "boom"},
        arm="a5-luna",
        effective_tiers={"a": "xhigh"},
        observed_models=[],
        observed_models_partial=["azure:gpt-4.1-mini"],
        skip_judge=True,
        trials=1,
        concurrency=1,
        started=now,
        finished=now,
    )
    blocker = next(b for b in prov["blockers"] if b.startswith("arm_model_mismatch"))
    assert "azure:gpt-4.1-mini" in blocker and "CRASHED" in blocker


def test_a_crash_that_only_reached_extract_is_not_a_mismatch(
    tmp_path: Path,
) -> None:
    """The control: an arm whose document crashed after the extract call
    billed one of its two declared models and nothing else. That is a normal
    crash, not a mislabelled run, and must not raise a model blocker."""
    from datetime import UTC, datetime

    from customgpt_indexer.bench.dataset import DatasetItem, GoldSpec

    items = [DatasetItem(doc_id="a", payload=_request("a"), gold=GoldSpec(doc_id="a"))]
    now = datetime.now(tz=UTC)
    prov = runner_mod.build_provenance(
        dataset_root=tmp_path,
        available_items=items,
        scored_doc_ids=[],
        failed_docs={"a": "boom"},
        arm="a0-gpt41mini-gpt41",
        effective_tiers={"a": "xhigh"},
        observed_models=[],
        observed_models_partial=["openai:gpt-4.1-mini"],
        skip_judge=True,
        trials=1,
        concurrency=1,
        started=now,
        finished=now,
    )
    assert not any(b.startswith("arm_model_mismatch") for b in prov["blockers"])


def test_a_clean_run_still_publishes_a_priced_total(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The control. "error rows null the total" must not degrade into "the
    total is always null" — a cost column that is never a number is as useless
    as one that is always wrong."""
    from customgpt_indexer.bench.rubric import CriterionResult

    class _Gen:
        cost_usd = 0.02
        cost_lower_bound_usd = 0.02
        unpriced_calls = 0
        warnings: list[str] = []
        tokens_in = 10
        tokens_out = 5
        models_used = ["gpt-4.1-mini", "gpt-5.5"]
        from datetime import UTC, datetime
        started_at = finished_at = datetime.now(tz=UTC)

    class _Ok:
        generation = _Gen()
        init_md_token_count = 10

        def model_dump_json(self, indent: int = 2) -> str:
            return json.dumps({"init_md": "# stub"}, indent=indent)

    async def _fake_run_one(item, *, skip_judge, with_hhem=False):  # type: ignore[no-untyped-def]
        return _Ok(), [CriterionResult(name="format_compliance", score=1.0, weight=1.0)]

    monkeypatch.setattr(runner_mod, "_run_one", _fake_run_one)
    root = _corpus(tmp_path, ["a", "b"])
    sc = asyncio.run(runner_mod.run_dataset(
        root, tmp_path / "runs", tag="clean", skip_judge=True,
    ))
    assert sc["aggregate"]["total_cost_usd"] == pytest.approx(0.04)
    assert sc["aggregate"]["total_cost_usd_confidence"] == "priced"
    assert not any(
        b.startswith("cost_incomplete") for b in sc["provenance"]["blockers"]
    )
