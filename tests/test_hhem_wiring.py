"""HHEM must be REACHABLE, and reachable without a 14-hour sweep.

Bake-off, blocker B3.

`bench/scorers/hhem.py` was built, unit-tested and correctly registered in
`rubric.DIAGNOSTIC_CRITERIA` — and `grep -i hhem bench/runner.py` returned
nothing. The runner imported `all_deterministic` and nothing else, so every
scorecard the integration gate produced carried exactly six criteria and no
entailment number. A scorer nobody calls is not a scorer.

The obvious wiring is not viable at bake-off scale: HHEM is a T5 NLI model on
CPU at ~0.73 s per forward pass, minutes per document, ~14 hours for a
9-arm x 16-doc sweep — paid again on every re-score. But it is DETERMINISTIC
and depends only on (source_text, init_md), both of which every run already
persists. So the sweep stays fast and the diagnostic is computed once,
afterwards, over the saved artefacts.

These tests use an injected stub model: they assert the WIRING (that the
runner reaches the scorer, that the post-hoc pass finds the right artefacts,
that it refuses to score the wrong ones), not HHEM's numerics — those are
`tests/test_hhem_scorer.py`'s job and need the real 442 MB checkpoint.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from customgpt_indexer.bench import runner as runner_mod
from customgpt_indexer.bench.rubric import DIAGNOSTIC_CRITERIA
from customgpt_indexer.bench.scorers import hhem as hhem_mod
from customgpt_indexer.models import (
    ExtractionMetadata,
    GenerateRequest,
    SourceDescriptor,
)

CRITERION = "hhem_faithfulness"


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
        full_text=(
            "The quarterly report states that revenue grew by twelve percent. "
            "The board approved the dividend on the fourteenth of March. "
        ) * 20,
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


class _StubHhemModel:
    """Stands in for the 442 MB checkpoint. Deterministic by construction."""

    def __init__(self, score: float = 0.75) -> None:
        self.score = score
        self.calls = 0

    def predict(self, pairs: Any) -> list[float]:
        self.calls += len(list(pairs))
        return [self.score for _ in list(pairs)]


@pytest.fixture()
def stub_hhem(monkeypatch: pytest.MonkeyPatch) -> _StubHhemModel:
    stub = _StubHhemModel()
    monkeypatch.setattr(hhem_mod, "_load_model", lambda: stub)
    monkeypatch.setattr(hhem_mod, "hhem_available", lambda: (True, "stub"))
    monkeypatch.setattr(hhem_mod, "_predict_one", lambda model, p, h: stub.score)
    monkeypatch.setattr(
        hhem_mod, "_window_premise",
        lambda model, premise, cfg: [premise[:2000]],
    )
    return stub


def _real_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, hhem: bool) -> dict:
    """A run whose outputs are REAL `GenerateResult` JSON, so the post-hoc
    pass has something it can actually parse back."""
    from customgpt_indexer.bench.rubric import CriterionResult
    from customgpt_indexer.models import (
        DocumentMetadata,
        GenerateResult,
        GenerationStats,
        build_ledger_entry,
    )
    from datetime import UTC, datetime

    def _result(item) -> GenerateResult:  # type: ignore[no-untyped-def]
        now = datetime.now(tz=UTC)
        entry = build_ledger_entry(
            step="extract", provider="azure", model="gpt-4.1-mini",
            tokens_in=100, tokens_out=10,
        )
        return GenerateResult(
            document_id=item.payload.document_id,
            metadata=DocumentMetadata(
                document_id=item.payload.document_id,
                project_id=1, page_id=1, pipeline_version="t",
                source_type="md", source_uri=f"{item.doc_id}.md",
                source_mimetype="text/markdown", source_bytes=10,
                file_sha256="0" * 64, extraction_tool="raw-md",
                original_format="text/markdown", ingest_timestamp=now,
                title="Quarterly Report",
                abstract="Revenue grew by twelve percent.",
                summary_short="Revenue grew by twelve percent.",
                summary_long="The board approved the dividend on the fourteenth of March.",
                document_type="report", domain="operations",
            ),
            init_md=(
                "---\ntitle: Quarterly Report\n---\n\n"
                "# Quarterly Report\n\n"
                "Revenue grew by twelve percent this quarter.\n\n"
                "The board approved the dividend on the fourteenth of March.\n"
            ),
            init_md_token_count=42,
            generation=GenerationStats(
                started_at=now, finished_at=now,
                models_used=["gpt-4.1-mini", "gpt-5.5->gpt-5.5"],
                tokens_in=100, tokens_out=10,
                cost_usd=entry.cost_usd, billable_cost_usd=entry.cost_usd,
                cost_lower_bound_usd=entry.cost_usd or 0.0,
                cache_hit=False, ledger=[entry], unpriced_calls=0,
            ),
        )

    async def _fake_run_one(item, *, skip_judge, with_hhem=False):  # type: ignore[no-untyped-def]
        result = _result(item)
        criteria = [CriterionResult(name="format_compliance", score=1.0, weight=1.0)]
        if with_hhem:
            from customgpt_indexer.bench.scorers.hhem import all_hhem
            criteria.extend(all_hhem(item, result))
        return result, criteria

    monkeypatch.setattr(runner_mod, "_run_one", _fake_run_one)
    root = _corpus(tmp_path, ["doc_a", "doc_b"])
    return asyncio.run(runner_mod.run_dataset(
        root, tmp_path / "runs", tag="hhem_run", skip_judge=True, hhem=hhem,
    ))


# ---------------------------------------------------------------------------
# 1. The runner can reach the scorer at all
# ---------------------------------------------------------------------------


def test_hhem_is_registered_as_a_zero_weight_diagnostic() -> None:
    """It must never move `weighted_total` or any gate — it is a diagnostic,
    and it is blind to omission (a one-line init.md that says nothing false
    scores 1.0)."""
    from customgpt_indexer.bench.rubric import WEIGHTS

    assert CRITERION in DIAGNOSTIC_CRITERIA
    assert WEIGHTS.get(CRITERION, 0.0) == 0.0


def test_runner_reaches_hhem_when_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stub_hhem: _StubHhemModel,
) -> None:
    """B3: `grep -i hhem runner.py` used to return nothing."""
    sc = _real_run(tmp_path, monkeypatch, hhem=True)
    names = {c["name"] for r in sc["rows"] for c in r["criteria"]}
    assert CRITERION in names
    assert sc["hhem"]["status"] == "scored_inline"


def test_the_sweep_does_not_pay_for_hhem_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stub_hhem: _StubHhemModel,
) -> None:
    """~6 min/doc x 9 arms x 16 docs is ~14 hours. Inline-by-default would
    make the bake-off unrunnable, so the default must be off — and the
    scorecard must SAY it is off rather than leaving a reader to notice a
    missing key."""
    sc = _real_run(tmp_path, monkeypatch, hhem=False)
    names = {c["name"] for r in sc["rows"] for c in r["criteria"]}
    assert CRITERION not in names
    assert sc["hhem"]["status"] == "not_scored"
    assert "bench hhem --tag" in sc["hhem"]["note"]
    assert "never measured-and-fine" in sc["hhem"]["note"]


# ---------------------------------------------------------------------------
# 2. The post-hoc pass — the one that makes the sweep affordable
# ---------------------------------------------------------------------------


def test_post_hoc_scoring_produces_the_same_column_without_a_rerun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stub_hhem: _StubHhemModel,
) -> None:
    """The whole design: run the sweep fast, compute the diagnostic once
    afterwards from `outputs/<doc>.json` + the corpus. No API calls, no
    regeneration, no 14 hours."""
    _real_run(tmp_path, monkeypatch, hhem=False)
    run_dir = tmp_path / "runs" / "hhem_run"

    summary = runner_mod.score_hhem_posthoc(run_dir)
    assert summary["status"] == "scored_post_hoc"
    assert summary["n_scored"] == 2
    assert summary["n_unscored"] == 0
    assert summary["mean"] == pytest.approx(0.75)

    sc = json.loads((run_dir / "scorecard.json").read_text(encoding="utf-8"))
    for row in sc["rows"]:
        crit = next(c for c in row["criteria"] if c["name"] == CRITERION)
        assert crit["weight"] == 0.0
        assert crit["details"]["post_hoc"] is True
    assert sc["hhem"]["status"] == "scored_post_hoc"
    assert (run_dir / "hhem.json").is_file()


def test_post_hoc_scoring_does_not_move_any_score_or_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stub_hhem: _StubHhemModel,
) -> None:
    """Rewriting a paid run's scorecard is only acceptable if it cannot change
    what that scorecard already claimed."""
    before = _real_run(tmp_path, monkeypatch, hhem=False)
    run_dir = tmp_path / "runs" / "hhem_run"
    runner_mod.score_hhem_posthoc(run_dir)
    after = json.loads((run_dir / "scorecard.json").read_text(encoding="utf-8"))

    assert after["aggregate"] == before["aggregate"]
    assert after["suite_passed"] == before["suite_passed"]
    assert after["provenance"]["blockers"] == before["provenance"]["blockers"]
    for a, b in zip(after["rows"], before["rows"], strict=True):
        assert a["weighted_total"] == b["weighted_total"]


def test_post_hoc_scoring_is_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stub_hhem: _StubHhemModel,
) -> None:
    """Re-running must replace the column, not append a second copy of it."""
    _real_run(tmp_path, monkeypatch, hhem=False)
    run_dir = tmp_path / "runs" / "hhem_run"
    runner_mod.score_hhem_posthoc(run_dir)
    runner_mod.score_hhem_posthoc(run_dir)
    sc = json.loads((run_dir / "scorecard.json").read_text(encoding="utf-8"))
    for row in sc["rows"]:
        assert [c["name"] for c in row["criteria"]].count(CRITERION) == 1


def test_post_hoc_refuses_a_document_whose_source_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stub_hhem: _StubHhemModel,
) -> None:
    """A diagnostic computed against an EDITED corpus and filed next to a run's
    numbers is a fabricated measurement — it would read as a property of that
    run's models."""
    _real_run(tmp_path, monkeypatch, hhem=False)
    run_dir = tmp_path / "runs" / "hhem_run"
    payload = tmp_path / "dataset" / "doc_a" / "payload.json"
    data = json.loads(payload.read_text(encoding="utf-8"))
    data["full_text"] = "Something else entirely."
    payload.write_text(json.dumps(data), encoding="utf-8")

    summary = runner_mod.score_hhem_posthoc(run_dir)
    assert "doc_a" in summary["unscored"]
    assert "corpus drift" in summary["unscored"]["doc_a"]
    assert summary["n_scored"] == 1
    assert "1 of 2 rows" in summary["note"]


def test_an_unmeasurable_document_is_named_not_scored_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stub_hhem: _StubHhemModel,
) -> None:
    """The scorer's degraded contract is score 0.0 + `degraded: True`. Filing
    that 0.0 as a score would say "this arm fabricated everything", which is
    the worst thing to say by accident about a model. It is recorded as
    UNSCORED with the reason instead."""
    _real_run(tmp_path, monkeypatch, hhem=False)
    run_dir = tmp_path / "runs" / "hhem_run"
    monkeypatch.setattr(
        hhem_mod, "extract_hypothesis_units", lambda *a, **k: ([], {}),
    )
    summary = runner_mod.score_hhem_posthoc(run_dir)
    assert summary["n_scored"] == 0
    assert summary["status"] == "nothing_scored"
    assert summary["mean"] is None, "no measurement means no mean, not 0.0"
    assert all("no scoreable claims" in v for v in summary["unscored"].values())
    sc = json.loads((run_dir / "scorecard.json").read_text(encoding="utf-8"))
    assert not any(
        c["name"] == CRITERION for r in sc["rows"] for c in r["criteria"]
    )


def test_a_missing_hhem_model_writes_no_scores_at_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stub_hhem: _StubHhemModel,
) -> None:
    """"The instrument is missing" and "the arm scored zero" must never be the
    same output."""
    _real_run(tmp_path, monkeypatch, hhem=False)
    run_dir = tmp_path / "runs" / "hhem_run"
    monkeypatch.setattr(
        hhem_mod, "hhem_available", lambda: (False, "torch not installed"),
    )
    summary = runner_mod.score_hhem_posthoc(run_dir)
    assert summary["status"] == "unavailable"
    assert summary["n_scored"] == 0
    assert "torch not installed" in summary["reason"]
    sc = json.loads((run_dir / "scorecard.json").read_text(encoding="utf-8"))
    assert not any(
        c["name"] == CRITERION for r in sc["rows"] for c in r["criteria"]
    )


def test_post_hoc_refuses_a_missing_corpus_rather_than_scoring_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stub_hhem: _StubHhemModel,
) -> None:
    _real_run(tmp_path, monkeypatch, hhem=False)
    run_dir = tmp_path / "runs" / "hhem_run"
    with pytest.raises(SystemExit, match="cannot locate the corpus"):
        runner_mod.score_hhem_posthoc(run_dir, dataset_root=tmp_path / "nope")


def test_error_rows_are_reported_unscored_with_a_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stub_hhem: _StubHhemModel,
) -> None:
    """A crashed document produced no init.md. It is not a 0.0."""
    _real_run(tmp_path, monkeypatch, hhem=False)
    run_dir = tmp_path / "runs" / "hhem_run"
    sc = json.loads((run_dir / "scorecard.json").read_text(encoding="utf-8"))
    sc["rows"][0]["status"] = "error"
    (run_dir / "scorecard.json").write_text(json.dumps(sc), encoding="utf-8")

    summary = runner_mod.score_hhem_posthoc(run_dir)
    assert summary["n_scored"] == 1
    assert "row status='error'" in summary["unscored"]["doc_a"]
