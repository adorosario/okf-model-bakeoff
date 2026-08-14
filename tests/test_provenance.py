"""Stage 0: a number without a complete provenance block is not citable.

These tests exist because the six scorecards in `bench/runs/` look
authoritative and are not: all six are from 2026-04-27, on `gpt-4.1-mini` /
`gpt-4.1` (never the shipped `xhigh` default), on 5-6 of 16 dataset documents,
PRE the 903e7dd acid-test that changed both schema and prompt, with gpt-4.1
judging gpt-4.1, and with a judge that has never been calibrated against a
human. Nothing in that JSON says any of it.

So the properties asserted here are not "the block has some keys" — they are:
  1. Every context axis that would change the number is recorded.
  2. Absence is never renderable as presence (an uncomputed kappa is `null`
     PLUS an explicit "never_calibrated" marker).
  3. Anything that voids citability shows up in `blockers`, and `complete` is
     mechanically `not blockers`.
  4. Legacy scorecards still load, and render as loudly un-provenanced.

Round 2 (sections 10-15). An adversarial audit proved the first pass of this
module stamped completeness certificates on incomplete work, and that the test
gap lined up exactly with the bug: `test_partial_corpus_*` only ever exercised
`build_provenance` with a hand-supplied `scored` list, and the e2e test used
`only_doc_ids` — a FILTER — rather than a FAILURE. So the round-2 tests below
deliberately drive the real `run_dataset` path with documents that raise, with
unpriced calls, and with planted calibration records, because every one of
those defects was invisible to a test that called `build_provenance` directly.
"""
from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import pytest

from customgpt_indexer.bench import runner as runner_mod
from customgpt_indexer.bench.cli import (
    LEGACY_BANNER,
    _print_provenance,
    _print_provenance_mismatches,
    _resolve_dataset,
)
from customgpt_indexer.bench.dataset import DatasetItem, GoldSpec
from customgpt_indexer.bench.runner import (
    JUDGE_CRITERIA,
    PROVENANCE_VERSION,
    _resolve_arm,
    build_provenance,
)
from customgpt_indexer.models import ExtractionMetadata, GenerateRequest, SourceDescriptor

LEGACY_RUN_DIR = Path("/app/bench/runs/v0.3_post_skill")


def _plant_calibration(
    runs: Path, tag: str = "cal_tag", **per_criterion: object,
) -> Path:
    """Write calibration records under `<runs>/<tag>/calibration/`.

    `per_criterion` maps criterion → the record body (or a bare kappa). This
    is exactly the shape the reviewer used to plant a kappa of 0.05 and watch
    the `judge_never_calibrated` blocker disappear."""
    cal_dir = runs / tag / "calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    for criterion, body in per_criterion.items():
        record = dict(body) if isinstance(body, dict) else {"kappa": body}
        record.setdefault("criterion", criterion)
        record.setdefault("n_items", 50)
        record.setdefault("annotator", "a-human")
        (cal_dir / f"{criterion}.json").write_text(
            json.dumps(record), encoding="utf-8",
        )
    return cal_dir


def _fully_calibrated(runs: Path, kappa: float = 0.91, **extra: object) -> Path:
    """A record for EVERY judged criterion, each clearing the gate."""
    return _plant_calibration(
        runs, **{c: {"kappa": kappa, **extra} for c in JUDGE_CRITERIA},
    )


def _item(doc_id: str) -> DatasetItem:
    return DatasetItem(
        doc_id=doc_id,
        payload=GenerateRequest(
            document_id="01HXTEST00000000000000",
            project_id=1,
            page_id=1,
            source=SourceDescriptor(
                type="md", filename=f"{doc_id}.md", mimetype="text/markdown",
                bytes=12, sha256="0" * 64,
            ),
            full_text="# Heading\n\nBody text for the fixture document.\n",
            extraction_metadata=ExtractionMetadata(tool="raw-md"),
        ),
        gold=GoldSpec(doc_id=doc_id),
    )


def _corpus(tmp_path: Path, doc_ids: list[str]) -> tuple[Path, list[DatasetItem]]:
    """Materialise a throwaway corpus on disk so the manifest hash is real."""
    root = tmp_path / "dataset"
    items = []
    for d in doc_ids:
        (root / d).mkdir(parents=True, exist_ok=True)
        (root / d / "payload.json").write_text(f'{{"doc": "{d}"}}', encoding="utf-8")
        (root / d / "gold.yaml").write_text(f"doc_id: {d}\n", encoding="utf-8")
        items.append(_item(d))
    return root, items


def _build(tmp_path: Path, **overrides: object) -> dict:
    root, items = _corpus(tmp_path, overrides.pop("doc_ids", ["a", "b", "c"]))  # type: ignore[arg-type]
    scored = overrides.pop("scored", [i.doc_id for i in items])
    now = datetime.now(tz=UTC)
    kwargs: dict = {
        "dataset_root": root,
        "available_items": items,
        "scored_doc_ids": scored,
        "arm": None,
        "effective_tiers": {i.doc_id: "xhigh" for i in items},
        "observed_models": ["gpt-4.1-mini", "gpt-5.5"],
        "skip_judge": False,
        "trials": 1,
        "concurrency": 2,
        "started": now,
        "finished": now,
        "runs_root": tmp_path / "runs",
    }
    kwargs.update(overrides)  # type: ignore[arg-type]
    return build_provenance(**kwargs)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 1. Shape — every context axis is present
# ---------------------------------------------------------------------------


def test_provenance_records_every_context_axis(tmp_path: Path) -> None:
    """Each of these is an axis on which two runs can differ while producing
    the same headline number. If one goes missing, a scorecard becomes
    quotable without it — which is how 0.9336 escapes."""
    p = _build(tmp_path)
    assert p["provenance_version"] == PROVENANCE_VERSION
    for block in ("code", "arm", "judge", "rates", "truncation", "corpus", "execution"):
        assert block in p, f"missing provenance block: {block}"

    assert set(p["code"]) >= {"git_sha", "git_dirty", "pipeline_version", "schema_version"}
    assert set(p["arm"]) >= {"arm_id", "cost_tier_resolved", "extract_model", "compose_model"}
    assert set(p["judge"]) >= {"skipped", "model", "prompt_sha256", "calibration"}
    assert set(p["rates"]) >= {"status", "verified_on"}
    assert set(p["truncation"]) >= {
        "extract_body_budget_tokens", "compose_body_budget_tokens",
        "judge_source_budget_tokens", "init_md_token_cap",
    }
    assert set(p["corpus"]) >= {
        "manifest_sha256", "doc_ids_scored", "n_scored", "n_available",
    }
    assert set(p["execution"]) >= {"trials", "started_at", "finished_at"}


def test_provenance_is_json_serialisable(tmp_path: Path) -> None:
    """It has to survive `json.dump` into scorecard.json or it does not exist."""
    json.dumps(_build(tmp_path))


def test_complete_is_mechanically_not_blockers(tmp_path: Path) -> None:
    """`complete` must never be a judgement call — it is `not blockers`, so
    nobody can mark a blocker-carrying run citable by hand."""
    p = _build(tmp_path)
    assert p["complete"] is (not p["blockers"])
    assert p["citable"] == p["complete"]


# ---------------------------------------------------------------------------
# 2. Absence never looks like presence
# ---------------------------------------------------------------------------


def test_uncalibrated_judge_is_explicit_null_not_a_missing_key(tmp_path: Path) -> None:
    """Do NOT invent a kappa. If calibration has never run, that IS the
    finding, and it must be stated in words as well as in a null."""
    cal = _build(tmp_path)["judge"]["calibration"]
    if cal["calibrated"]:
        pytest.skip("a calibration record now exists in this checkout")
    assert cal["kappa"] is None
    assert cal["status"] == "never_calibrated"
    assert "never" in cal["note"].lower()
    assert cal["records"] == []
    assert cal["searched"], "must say where it looked, so the null is auditable"


def test_uncalibrated_judge_is_a_blocker(tmp_path: Path) -> None:
    p = _build(tmp_path)
    if p["judge"]["calibration"]["calibrated"]:
        pytest.skip("a calibration record now exists in this checkout")
    assert any(b.startswith("judge_never_calibrated") for b in p["blockers"])


def test_calibration_from_a_different_judge_model_is_flagged_stale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A kappa measured against another judge is not this judge's kappa."""
    runs = tmp_path / "runs"
    _fully_calibrated(runs, kappa=0.91, judge_model="azure:gpt-4.1")
    monkeypatch.setattr(
        runner_mod, "_judge_model_id",
        lambda: {"provider": "anthropic", "model": "anthropic:claude-sonnet-4-5-20250929"},
    )
    p = _build(tmp_path, runs_root=runs)
    cal = p["judge"]["calibration"]
    assert cal["calibrated"] is True
    assert cal["status"] == "stale_judge_model"
    assert cal["records"][0]["matches_current_judge_model"] is False


def test_judge_prompt_is_hashed_per_criterion(tmp_path: Path) -> None:
    """A prompt edit invalidates calibration; the hash is how anyone finds
    out. It must be per-criterion AND combined."""
    hashes = _build(tmp_path)["judge"]["prompt_sha256"]
    for criterion in JUDGE_CRITERIA:
        assert isinstance(hashes[criterion], str) and len(hashes[criterion]) == 64
    assert isinstance(hashes["combined"], str) and len(hashes["combined"]) == 64
    assert hashes["faithfulness"] != hashes["coverage"]


def test_judge_prompt_hash_changes_when_the_prompt_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from customgpt_indexer.bench.scorers import llm_judge as judge_mod

    before = _build(tmp_path)["judge"]["prompt_sha256"]["combined"]
    monkeypatch.setattr(
        judge_mod, "_COVERAGE_SYSTEM", judge_mod._COVERAGE_SYSTEM + "\nAlso be nicer.",
    )
    after = _build(tmp_path)["judge"]["prompt_sha256"]["combined"]
    assert before != after


# ---------------------------------------------------------------------------
# 3. Blockers — the traps that made the legacy runs uncitable
# ---------------------------------------------------------------------------


def test_skipped_judge_is_a_blocker_naming_the_lost_weight(tmp_path: Path) -> None:
    """`--no-judge` drops faithfulness+coverage = 0.50 of total weight. A
    scorecard that silently omits half the rubric is the worst trap in the
    set, so the blocker has to quantify it, not just mention it."""
    p = _build(tmp_path, skip_judge=True)
    assert p["judge"]["skipped"] is True
    assert p["judge"]["rubric_weight_judged"] == pytest.approx(0.50)
    assert p["judge"]["rubric_weight_scored"] == pytest.approx(0.50)
    blocker = next(b for b in p["blockers"] if b.startswith("judge_skipped"))
    assert "0.50" in blocker
    assert "faithfulness" in blocker and "coverage" in blocker
    assert p["complete"] is False


def test_judged_run_scores_full_rubric_weight(tmp_path: Path) -> None:
    p = _build(tmp_path, skip_judge=False)
    assert p["judge"]["rubric_weight_scored"] == pytest.approx(1.0)
    assert not any(b.startswith("judge_skipped") for b in p["blockers"])


def test_dirty_worktree_is_a_blocker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A scorecard produced from uncommitted code MUST say so."""
    monkeypatch.setattr(runner_mod, "_git_provenance", lambda: {
        "sha": "a" * 40, "sha_short": "aaaaaaa", "dirty": True,
        "source": "git-cli:/app", "unavailable_reason": None,
    })
    p = _build(tmp_path)
    assert p["code"]["git_dirty"] is True
    assert any(b.startswith("worktree_dirty") for b in p["blockers"])


def test_unknown_worktree_state_is_a_blocker_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`dirty: None` must not read as clean. The dev container has neither a
    git binary nor a mounted `.git`, so this is the common case there."""
    monkeypatch.setattr(runner_mod, "_git_provenance", lambda: {
        "sha": "b" * 40, "sha_short": "bbbbbbb", "dirty": None,
        "source": "dot-git-file:/app", "unavailable_reason": "no git binary",
    })
    p = _build(tmp_path)
    assert any(b.startswith("worktree_state_unknown") for b in p["blockers"])


def test_clean_committed_worktree_raises_no_git_blocker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runner_mod, "_git_provenance", lambda: {
        "sha": "c" * 40, "sha_short": "ccccccc", "dirty": False,
        "source": "git-cli:/app", "unavailable_reason": None,
    })
    p = _build(tmp_path)
    assert not any("worktree" in b or "git_sha" in b for b in p["blockers"])


def test_partial_corpus_is_a_blocker_that_states_the_fraction(tmp_path: Path) -> None:
    """Every legacy run scored 5-6 of 16 docs and reported a mean as if it
    covered the corpus."""
    p = _build(tmp_path, doc_ids=["a", "b", "c", "d"], scored=["a", "b"])
    corpus = p["corpus"]
    assert corpus["n_scored"] == 2
    assert corpus["n_available"] == 4
    assert corpus["coverage_fraction"] == pytest.approx(0.5)
    assert corpus["doc_ids_scored"] == ["a", "b"]
    assert corpus["doc_ids_excluded"] == ["c", "d"]
    assert any(b.startswith("partial_corpus") for b in p["blockers"])


def test_full_corpus_raises_no_partial_blocker(tmp_path: Path) -> None:
    p = _build(tmp_path, doc_ids=["a", "b"], scored=["a", "b"])
    assert not any(b.startswith("partial_corpus") for b in p["blockers"])


def test_corpus_manifest_hash_detects_a_corpus_edit(tmp_path: Path) -> None:
    root, items = _corpus(tmp_path, ["a", "b"])
    now = datetime.now(tz=UTC)
    common = dict(
        dataset_root=root, available_items=items, scored_doc_ids=["a", "b"],
        arm=None, effective_tiers={"a": "xhigh", "b": "xhigh"}, observed_models=[],
        skip_judge=False, trials=1, concurrency=1, started=now, finished=now,
        runs_root=tmp_path / "runs",
    )
    before = build_provenance(**common)["corpus"]["manifest_sha256"]  # type: ignore[arg-type]
    (root / "a" / "gold.yaml").write_text("doc_id: a\nmust_cover_points: [x]\n", encoding="utf-8")
    after = build_provenance(**common)["corpus"]["manifest_sha256"]  # type: ignore[arg-type]
    assert before != after, "a gold-standard edit must change the manifest hash"


def test_self_judging_is_a_blocker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """All six legacy runs had gpt-4.1 judging gpt-4.1. Circular eval is not
    a footnote; it voids the faithfulness and coverage numbers."""
    monkeypatch.setattr(runner_mod, "_judge_model_id", lambda: {
        "provider": "azure", "model": "azure:gpt-4.1",
    })
    p = _build(tmp_path, observed_models=["gpt-4.1", "gpt-4.1-mini"])
    assert any(b.startswith("self_judging") for b in p["blockers"])


def test_cross_model_judge_is_not_self_judging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runner_mod, "_judge_model_id", lambda: {
        "provider": "anthropic", "model": "anthropic:claude-sonnet-4-5-20250929",
    })
    p = _build(tmp_path, observed_models=["gpt-4.1-mini", "gpt-5.5"])
    assert not any(b.startswith("self_judging") for b in p["blockers"])


def test_single_trial_is_a_warning_not_a_blocker(tmp_path: Path) -> None:
    """Noise is a caveat, not a disqualifier — but it must be stated."""
    p = _build(tmp_path, trials=1)
    assert any(w.startswith("single_pass_scoring") for w in p["warnings"])
    assert not any(w.startswith("single_pass_scoring") for w in p["blockers"])
    assert not any(
        w.startswith("single_pass_scoring") for w in _build(tmp_path, trials=5)["warnings"]
    )


def test_mixed_cost_tiers_are_never_collapsed_to_one_label(tmp_path: Path) -> None:
    p = _build(tmp_path, effective_tiers={"a": "low", "b": "xhigh", "c": "xhigh"})
    assert p["arm"]["cost_tier_resolved"] is None
    assert p["arm"]["cost_tier_by_doc"] == {"a": "low", "b": "xhigh", "c": "xhigh"}
    assert any(w.startswith("mixed_cost_tiers") for w in p["warnings"])


# ---------------------------------------------------------------------------
# 4. Rate table — describe the book that ACTUALLY priced the calls (D5)
#
# The first pass re-implemented its own `config/` search. That search and the
# pricer's search disagreed: `_find_config_file` looked only under `config/`
# roots it knew about and reported `status: "absent"` — "every cost_usd in
# this scorecard is priced off hardcoded rates of unknown vintage" — while
# `models.price()` was pricing every call off `models.rate_book()`, whose rows
# carry `verified_on` dates. The block described a table that priced nothing,
# and its explanation was false in both directions. So these tests drive
# `models.rate_book`, the one loader the pricing code itself calls.
# ---------------------------------------------------------------------------


class _FakeRateBook:
    def __init__(self, models: dict, origin: str = "config/model_rates.yaml") -> None:
        self.models = models
        self.origin = origin
        self.sha256 = "deadbeef1234"
        self.schema_version = 1
        self.azure_billing_tier = "global"
        self.azure_multiplier = 1.0
        self.unpriced: dict = {}
        self.known_gaps: list = []


def _patch_rate_book(monkeypatch: pytest.MonkeyPatch, book: object) -> None:
    from customgpt_indexer import models as models_mod
    monkeypatch.setattr(models_mod, "rate_book", lambda: book)


def test_rate_table_is_read_from_the_same_loader_the_pricer_uses(
    tmp_path: Path,
) -> None:
    """Not a re-implemented `config/` search — `models.rate_book()` itself.
    Whatever priced this run is what the scorecard must describe."""
    from customgpt_indexer.models import rate_book

    rates = _build(tmp_path)["rates"]
    assert rates["source"] == "customgpt_indexer.models.rate_book()"
    book = rate_book()
    assert rates["sha256"] == book.sha256
    assert rates["origin"] == book.origin
    assert rates["n_models_priced"] == len(book.models)
    # The real book in this checkout prices real models and dates every row.
    assert rates["n_models_priced"] > 0
    assert rates["verified_on"], "the shipped price book dates every row"
    assert rates["models_missing_verified_on"] == []


def test_rate_table_reports_the_oldest_row_date_not_the_newest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A price book is exactly as fresh as its stalest row. Reporting the
    newest date would let one freshly-verified row vouch for a year-old one."""
    _patch_rate_book(monkeypatch, _FakeRateBook({
        "azure:new": {"verified_on": "2026-08-05"},
        "azure:stale": {"verified_on": "2024-01-01"},
    }))
    rates = _build(tmp_path)["rates"]
    assert rates["verified_on"] == "2024-01-01"
    assert rates["verified_on_newest"] == "2026-08-05"
    assert rates["status"] == "loaded"


def test_rate_row_without_verified_on_blocks_and_names_the_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_rate_book(monkeypatch, _FakeRateBook({
        "azure:ok": {"verified_on": "2026-08-04"},
        "azure:undated": {"in": 1.0},
    }))
    p = _build(tmp_path)
    assert p["rates"]["status"] == "loaded_without_verified_on"
    assert p["rates"]["models_missing_verified_on"] == ["azure:undated"]
    blocker = next(b for b in p["blockers"] if b.startswith("rate_table_unverified"))
    assert "azure:undated" in blocker


def test_embedded_rate_book_is_a_warning_naming_its_only_drift_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The embedded copy is dated, hashed and drift-guarded — so it is not a
    blocker — but the guard only runs where `config/` is reachable, and the
    scorecard has to say which copy priced it."""
    _patch_rate_book(monkeypatch, _FakeRateBook(
        {"azure:ok": {"verified_on": "2026-08-04"}},
        origin="embedded:config/model_rates.yaml",
    ))
    p = _build(tmp_path)
    assert p["rates"]["status"] == "loaded_embedded_fallback"
    assert p["rates"]["origin"].startswith("embedded:")
    assert not any(b.startswith("rate_table") for b in p["blockers"])
    assert any(w.startswith("rate_table_embedded_fallback") for w in p["warnings"])


def test_unreadable_rate_book_blocks_instead_of_crashing_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A malformed price book must not lose a run that cost real money — but
    nothing priced against it can be quoted either."""
    from customgpt_indexer import models as models_mod

    def _boom() -> object:
        raise RuntimeError("schema_version missing")

    monkeypatch.setattr(models_mod, "rate_book", _boom)
    p = _build(tmp_path)
    assert p["rates"]["status"].startswith("unreadable")
    assert p["rates"]["verified_on"] is None
    assert any(b.startswith("rate_table_unreadable") for b in p["blockers"])


def test_empty_rate_book_blocks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_rate_book(monkeypatch, _FakeRateBook({}))
    p = _build(tmp_path)
    assert p["rates"]["status"] == "empty"
    assert any(b.startswith("rate_table_empty") for b in p["blockers"])


# ---------------------------------------------------------------------------
# 5. Truncation constants — read from the real source, not mirrored
# ---------------------------------------------------------------------------


def test_truncation_constants_are_resolved_from_live_source(tmp_path: Path) -> None:
    """These live as function-local literals in `loop.py`, a file this
    workstream must not edit. Mirroring them here would go stale silently, so
    they are read out of the actual source. If loop.py is restructured this
    test fails loudly instead of the scorecard lying quietly."""
    t = _build(tmp_path)["truncation"]
    for key in ("extract_body_budget_tokens", "compose_body_budget_tokens"):
        assert isinstance(t[key], int) and t[key] > 0, f"{key} unresolved: {t[key]}"
    assert "unavailable" not in t["extract_body_budget_source"]
    assert "unavailable" not in t["compose_body_budget_source"]
    assert "unavailable" not in t["judge_source_budget_source"]
    assert t["tokenizer"] != "unknown"


def test_per_document_judge_budget_is_a_policy_not_a_fake_scalar(tmp_path: Path) -> None:
    """The judge now derives its source budget per document from the model's
    context window. Reporting one representative number for that would be a
    comfortable lie, so the scalar is null and the POLICY (its constants and
    formula) is recorded instead — plus the observed range when rows exist."""
    t = _build(tmp_path)["truncation"]
    src = t["judge_source_budget_source"]
    if src.startswith("derived_per_document"):
        assert t["judge_source_budget_tokens"] is None
        policy = t["judge_source_budget_policy"]
        assert policy and "formula" in policy
        assert policy["judge_max_output_tokens"] > 0
        assert policy["judge_min_source_budget_tokens"] > 0
    else:
        assert isinstance(t["judge_source_budget_tokens"], int)


def test_env_pinned_judge_budget_is_reported_as_a_scalar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pinning the budget (e.g. to reproduce the pre-Stage-0 60_000) makes a
    scalar real again, and the scorecard must show it."""
    monkeypatch.setenv("INDEXER_JUDGE_SOURCE_TOKEN_BUDGET", "60000")
    t = _build(tmp_path)["truncation"]
    assert t["judge_source_budget_tokens"] == 60_000
    assert t["judge_source_budget_source"].startswith("env:")


def test_observed_judge_budgets_are_summarised_when_rows_report_them(
    tmp_path: Path,
) -> None:
    t = _build(tmp_path, observed_judge_source_budgets=[91_000, 88_000, 91_000])["truncation"]
    assert t["judge_source_budget_observed"] == {"min": 88_000, "max": 91_000, "n": 3}


def test_unresolvable_truncation_constant_is_a_warning_not_a_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from customgpt_indexer.agent import loop as loop_mod

    monkeypatch.delattr(loop_mod, "_build_extract_user_prompt")
    p = _build(tmp_path)
    assert p["truncation"]["extract_body_budget_tokens"] is None
    assert any(w.startswith("truncation_constant_unresolved") for w in p["warnings"])


def test_judge_source_budget_is_recorded_separately_from_generator_budgets(
    tmp_path: Path,
) -> None:
    """If the judge truncates the source harder than the generator did, the
    judge grades against a document the generator never saw. Both numbers
    have to be on the scorecard for anyone to notice."""
    t = _build(tmp_path)["truncation"]
    assert "judge_source_budget_tokens" in t
    assert "compose_body_budget_tokens" in t


# ---------------------------------------------------------------------------
# 6. --arm resolution: forward-compatible, never silently mislabelled
# ---------------------------------------------------------------------------


def test_arm_falls_back_to_cost_tier_when_arms_yaml_is_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runner_mod, "_find_config_file", lambda name: None)
    resolved = _resolve_arm("xhigh")
    assert resolved["cost_tier"] == "xhigh"
    assert "cost-tier fallback" in resolved["arm_source"]
    assert resolved["arms_config_status"] == "absent"


def test_arm_is_read_from_arms_yaml_when_it_lands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    arms = tmp_path / "arms.yaml"
    arms.write_text(
        "arms:\n  single_pass_flash_lite:\n    cost_tier: low\n"
        "    description: the 2026-08-04 recommendation\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        runner_mod, "_find_config_file",
        lambda name: arms if name == "arms.yaml" else None,
    )
    resolved = _resolve_arm("single_pass_flash_lite")
    assert resolved["cost_tier"] == "low"
    assert resolved["arms_config_status"] == "loaded"
    assert resolved["spec"]["description"] == "the 2026-08-04 recommendation"


def test_unknown_arm_is_a_hard_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Running the default models under someone else's arm label is exactly
    the mislabelling this whole block exists to prevent — so it must not be a
    warning."""
    monkeypatch.setattr(runner_mod, "_find_config_file", lambda name: None)
    with pytest.raises(SystemExit) as exc:
        _resolve_arm("gemini_flash_lite_single_pass")
    assert "unknown --arm" in str(exc.value)


def test_no_arm_records_the_fallback_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner_mod, "_find_config_file", lambda name: None)
    resolved = _resolve_arm(None)
    assert resolved["arm_id"] is None
    assert resolved["cost_tier"] is None
    assert "settings default" in resolved["arm_source"]


def test_arm_models_are_namespaced_by_provider(tmp_path: Path) -> None:
    p = _build(tmp_path, effective_tiers={"a": "xhigh", "b": "xhigh", "c": "xhigh"})
    assert p["arm"]["extract_model"].startswith("azure:")
    assert p["arm"]["compose_model"].startswith("azure:")
    assert p["arm"]["cost_tier_resolved"] == "xhigh"


# ---------------------------------------------------------------------------
# 7. --dataset resolution (Stage 4 needs a second corpus)
# ---------------------------------------------------------------------------


def test_dataset_defaults_to_the_builtin_corpus() -> None:
    assert _resolve_dataset(None) == Path("/app/bench/dataset")


def test_dataset_accepts_an_explicit_path(tmp_path: Path) -> None:
    (tmp_path / "corpus2").mkdir()
    assert _resolve_dataset(str(tmp_path / "corpus2")) == tmp_path / "corpus2"


def test_missing_dataset_is_a_hard_error_not_a_silent_default() -> None:
    with pytest.raises(SystemExit) as exc:
        _resolve_dataset("no_such_corpus_anywhere")
    assert "not found" in str(exc.value)


# ---------------------------------------------------------------------------
# 8. Legacy scorecards: load without crashing, render as un-citable
# ---------------------------------------------------------------------------


def test_legacy_scorecard_without_provenance_renders_the_banner(
    capsys: pytest.CaptureFixture[str],
) -> None:
    _print_provenance({"tag": "v0.3_post_skill", "aggregate": {"mean_score": 0.9336}})
    out = capsys.readouterr().out
    assert "UN-PROVENANCED LEGACY RUN — NOT CITABLE" in out
    for missing in ("git sha", "judge", "truncation", "corpus"):
        assert missing in out.lower() or missing in out


@pytest.mark.skipif(
    not (LEGACY_RUN_DIR / "scorecard.json").exists(), reason="legacy run not present"
)
def test_real_legacy_scorecard_still_loads_and_shows(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Backward compatibility: the six existing scorecards have no provenance
    block, and reading them must not crash."""
    sc = json.loads((LEGACY_RUN_DIR / "scorecard.json").read_text(encoding="utf-8"))
    assert "provenance" not in sc, "fixture assumption: this run predates Stage 0"
    _print_provenance(sc)
    assert LEGACY_BANNER.splitlines()[0] in capsys.readouterr().out


def test_diff_against_a_legacy_run_prints_no_bogus_mismatch_table(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """We cannot enumerate how a legacy run differs — we do not know what it
    was. Staying silent there (the banner already fired) beats inventing an
    axis list."""
    _print_provenance_mismatches({}, {"provenance": {}}, "a", "b")
    assert capsys.readouterr().out == ""


def test_diff_flags_confounded_comparisons(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    a = {"provenance": _build(tmp_path / "a", skip_judge=False)}
    b = {"provenance": _build(tmp_path / "b", skip_judge=True)}
    _print_provenance_mismatches(a, b, "v1", "v2")
    out = capsys.readouterr().out
    assert "CONFOUNDED DIFF" in out
    assert "judge skipped" in out


# ---------------------------------------------------------------------------
# 9. End-to-end: the block actually lands in scorecard.json
# ---------------------------------------------------------------------------


class _FakeGeneration:
    """A stand-in for `GenerationStats` that obeys ITS contract, not a
    convenient one.

    Bake-off (task #7). The previous version of this fake set
    `cost_usd = 0.01` even when `unpriced_calls = 2` — a state the real
    `GenerationStats` model validator REJECTS ("a run containing an
    unpriceable call has NO total"). That single unfaithful line is why the
    whole D3 test section passed against a runner that raised `TypeError` on
    every unpriced run in production. A fake that cannot enter the failing
    state cannot catch the failure, so this one mirrors the real invariants:

      * `cost_usd is None` <=> `unpriced_calls > 0`
      * `cost_lower_bound_usd` is ALWAYS a float (the priced subtotal)
    """

    def __init__(
        self,
        *,
        unpriced_calls: int | None = 0,
        warnings: list[str] | None = None,
        priced_subtotal_usd: float = 0.01,
    ) -> None:
        # The floor is what we could price. It exists on every real run.
        self.cost_lower_bound_usd = priced_subtotal_usd
        # The total exists ONLY when nothing went unpriced. `unpriced_calls is
        # None` models a pipeline that does not report the field at all: it
        # still reports a total, and the runner must call that "unknown"
        # because it cannot prove the total is complete.
        self.cost_usd: float | None = (
            None if (isinstance(unpriced_calls, int) and unpriced_calls > 0)
            else priced_subtotal_usd
        )
        self.tokens_in = 100
        self.tokens_out = 50
        self.started_at = datetime.now(tz=UTC)
        self.finished_at = datetime.now(tz=UTC)
        self.models_used = ["gpt-4.1-mini", "gpt-5.5"]
        self.warnings = list(warnings or [])
        # D3: the real `GenerationStats` always carries this. `None` here
        # simulates a pipeline that does NOT report it — which must read as
        # "unknown", never as "zero unpriced calls".
        if unpriced_calls is not None:
            self.unpriced_calls = unpriced_calls


class _FakeGenerateResult:
    def __init__(
        self,
        *,
        unpriced_calls: int | None = 0,
        warnings: list[str] | None = None,
        priced_subtotal_usd: float = 0.01,
    ) -> None:
        self.generation = _FakeGeneration(
            unpriced_calls=unpriced_calls,
            warnings=warnings,
            priced_subtotal_usd=priced_subtotal_usd,
        )
        self.init_md_token_count = 512

    def model_dump_json(self, indent: int = 2) -> str:
        return json.dumps({"init_md": "# stub"}, indent=indent)


def _real_corpus(tmp_path: Path, doc_ids: list[str]) -> Path:
    """A corpus `load_dataset` will actually parse (real payload.json)."""
    root = tmp_path / "dataset"
    for d in doc_ids:
        (root / d).mkdir(parents=True, exist_ok=True)
        (root / d / "payload.json").write_text(
            _item(d).payload.model_dump_json(indent=2), encoding="utf-8",
        )
        (root / d / "gold.yaml").write_text(f"doc_id: {d}\n", encoding="utf-8")
    return root


def test_scorecard_json_carries_the_provenance_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The whole point: no scorecard leaves this runner un-provenanced."""
    import asyncio

    from customgpt_indexer.bench.rubric import CriterionResult

    async def _fake_run_one(item, *, skip_judge):  # type: ignore[no-untyped-def]
        return _FakeGenerateResult(), [
            CriterionResult(name="format_compliance", score=1.0, weight=0.10),
        ]

    monkeypatch.setattr(runner_mod, "_run_one", _fake_run_one)
    root = _real_corpus(tmp_path, ["a", "b"])
    runs = tmp_path / "runs"

    sc = asyncio.run(runner_mod.run_dataset(
        root, runs, tag="prov_e2e", skip_judge=True, only_doc_ids=["a"], arm="xhigh",
    ))

    on_disk = json.loads((runs / "prov_e2e" / "scorecard.json").read_text(encoding="utf-8"))
    assert on_disk["provenance"] == sc["provenance"]
    prov = on_disk["provenance"]
    assert prov["arm"]["arm_id"] == "xhigh"
    assert prov["arm"]["cost_tier_resolved"] == "xhigh"
    assert prov["arm"]["cost_tier_by_doc"] == {"a": "xhigh"}
    assert prov["arm"]["observed_models_used"] == ["gpt-4.1-mini", "gpt-5.5"]
    # Scored 1 of the 2 available documents, with the judge off: both traps
    # that made the legacy runs uncitable, both named.
    assert prov["corpus"]["n_scored"] == 1
    assert prov["corpus"]["n_available"] == 2
    assert any(b.startswith("partial_corpus") for b in prov["blockers"])
    assert any(b.startswith("judge_skipped") for b in prov["blockers"])
    assert prov["complete"] is False


def test_arm_forces_the_cost_tier_onto_every_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The arm label on a scorecard must be the arm that ran, so `--arm` has
    to actually override each document's own cost_tier."""
    import asyncio

    from customgpt_indexer.bench.rubric import CriterionResult

    seen: list[object] = []

    async def _fake_run_one(item, *, skip_judge):  # type: ignore[no-untyped-def]
        seen.append(item.payload.cost_tier)
        return _FakeGenerateResult(), [
            CriterionResult(name="format_compliance", score=1.0, weight=0.10),
        ]

    monkeypatch.setattr(runner_mod, "_run_one", _fake_run_one)
    root = _real_corpus(tmp_path, ["a"])
    asyncio.run(runner_mod.run_dataset(
        root, tmp_path / "runs", tag="arm_e2e", skip_judge=True, arm="low",
    ))
    assert [str(getattr(t, "value", t)) for t in seen] == ["low"]


def test_unknown_arm_aborts_before_spending_money(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    async def _explode(item, *, skip_judge):  # type: ignore[no-untyped-def]
        raise AssertionError("must not run the loop for an unknown arm")

    monkeypatch.setattr(runner_mod, "_run_one", _explode)
    monkeypatch.setattr(runner_mod, "_find_config_file", lambda name: None)
    root = _real_corpus(tmp_path, ["a"])
    with pytest.raises(SystemExit):
        asyncio.run(runner_mod.run_dataset(
            root, tmp_path / "runs", tag="bad_arm", skip_judge=True, arm="not_an_arm",
        ))


def test_current_scorecards_render_with_a_verdict(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    _print_provenance({"provenance": _build(tmp_path)})
    out = capsys.readouterr().out
    assert "Provenance (v" in out
    assert ("NOT CITABLE" in out) or ("CITABLE" in out)
    assert "kappa" in out
    assert "corpus" in out


# ===========================================================================
# ROUND 2 — the defects an adversarial audit proved the first pass shipped.
#
# Every test below drives the path the first-pass tests did not: a document
# that RAISES rather than one that was filtered out, a calibration record that
# EXISTS but does not pass, a call that was made but could not be priced.
# ===========================================================================


def _run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    doc_ids: list[str],
    fail: dict[str, str] | None = None,
    unpriced: dict[str, int | None] | None = None,
    warnings: dict[str, list[str]] | None = None,
    priced_subtotals: dict[str, float] | None = None,
    tag: str = "r2",
    **run_kwargs: object,
) -> dict:
    """Drive the real `run_dataset` with a corpus where chosen docs raise."""
    import asyncio

    from customgpt_indexer.bench.rubric import CriterionResult

    fail = fail or {}
    unpriced = unpriced or {}
    warnings = warnings or {}
    priced_subtotals = priced_subtotals or {}

    async def _fake_run_one(item, *, skip_judge):  # type: ignore[no-untyped-def]
        if item.doc_id in fail:
            raise RuntimeError(fail[item.doc_id])
        return (
            _FakeGenerateResult(
                unpriced_calls=unpriced.get(item.doc_id, 0),
                warnings=warnings.get(item.doc_id),
                priced_subtotal_usd=priced_subtotals.get(item.doc_id, 0.01),
            ),
            [CriterionResult(name="format_compliance", score=0.1, weight=1.0)],
        )

    monkeypatch.setattr(runner_mod, "_run_one", _fake_run_one)
    root = _real_corpus(tmp_path, doc_ids)
    kwargs: dict = {"tag": tag, "skip_judge": True}
    kwargs.update(run_kwargs)
    return asyncio.run(
        runner_mod.run_dataset(root, tmp_path / "runs", **kwargs)  # type: ignore[arg-type]
    )


# ---------------------------------------------------------------------------
# 10. D1 — an ERRORED document is not a scored document
#
# Reviewer's probe, reproduced verbatim: three documents, two of which raise.
# Before the fix the aggregate read {n: 3, n_ok: 1, n_error: 2, mean_score:
# 0.1} while provenance.corpus read {n_scored: 3, n_available: 3,
# coverage_fraction: 1.0, doc_ids_excluded: []} and NO blocker fired. On a
# checkout where the git sha, rates and calibration all resolve, `complete`
# and `citable` would have read True for a mean covering a third of the corpus
# — the exact sin this module's own docstring indicts the legacy runs for.
# ---------------------------------------------------------------------------


def test_errored_documents_are_not_counted_as_scored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sc = _run(
        tmp_path, monkeypatch,
        doc_ids=["a", "b", "c"], fail={"b": "boom b", "c": "boom c"},
    )
    corpus = sc["provenance"]["corpus"]
    assert sc["aggregate"] == pytest.approx(sc["aggregate"])  # sanity
    assert (sc["aggregate"]["n"], sc["aggregate"]["n_ok"], sc["aggregate"]["n_error"]) \
        == (3, 1, 2)
    # The mean covers ONE document, and the corpus block now says so.
    assert corpus["n_scored"] == 1
    assert corpus["n_available"] == 3
    assert corpus["coverage_fraction"] == pytest.approx(1 / 3, abs=1e-4)
    assert corpus["doc_ids_scored"] == ["a"]
    assert corpus["n_failed"] == 2
    assert corpus["doc_ids_failed"] == ["b", "c"]


def test_failed_docs_is_its_own_blocker_naming_every_doc_and_its_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`partial_corpus` alone would be ambiguous — it cannot distinguish "we
    chose to score a subset" from "the pipeline lost documents". A document
    that crashes is the document most likely to have scored badly, so its
    absence biases the mean upward and must be called out separately."""
    sc = _run(
        tmp_path, monkeypatch,
        doc_ids=["a", "b", "c"], fail={"b": "boom b", "c": "boom c"},
    )
    prov = sc["provenance"]
    blocker = next(b for b in prov["blockers"] if b.startswith("failed_docs"))
    assert "boom b" in blocker and "boom c" in blocker
    assert prov["complete"] is False
    assert prov["citable"] is False


def test_a_run_where_every_document_errors_reports_zero_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The worst case: mean_score 0.0 over nothing at all. It must not read
    as a corpus that scored zero."""
    sc = _run(
        tmp_path, monkeypatch,
        doc_ids=["a", "b"], fail={"a": "x", "b": "y"},
    )
    corpus = sc["provenance"]["corpus"]
    assert corpus["n_scored"] == 0
    assert corpus["coverage_fraction"] == 0.0
    assert corpus["n_failed"] == 2
    assert any(b.startswith("failed_docs") for b in sc["provenance"]["blockers"])


def test_a_clean_full_run_fires_neither_corpus_blocker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The control. Without this, "n_failed always blocks" would pass too."""
    sc = _run(tmp_path, monkeypatch, doc_ids=["a", "b"])
    prov = sc["provenance"]
    assert prov["corpus"]["n_failed"] == 0
    assert prov["corpus"]["coverage_fraction"] == 1.0
    assert not any(b.startswith("failed_docs") for b in prov["blockers"])
    assert not any(b.startswith("partial_corpus") for b in prov["blockers"])


def test_excluded_and_failed_are_different_words_for_different_things(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`--only a,b` excludes c (never attempted); b raising fails b
    (attempted and lost). Collapsing the two loses the fact that the pipeline
    is broken for b."""
    sc = _run(
        tmp_path, monkeypatch,
        doc_ids=["a", "b", "c"], fail={"b": "boom"}, only_doc_ids=["a", "b"],
    )
    corpus = sc["provenance"]["corpus"]
    assert corpus["doc_ids_scored"] == ["a"]
    assert corpus["doc_ids_failed"] == ["b"]
    assert corpus["doc_ids_excluded"] == ["c"]
    assert corpus["n_scored"] + corpus["n_failed"] + len(corpus["doc_ids_excluded"]) \
        == corpus["n_available"]


def test_build_provenance_rejects_a_failed_doc_claimed_as_scored(
    tmp_path: Path,
) -> None:
    """Defence in depth: even if a caller passes a failed doc id in
    `scored_doc_ids`, it is counted as failed. The pessimistic read is the
    only safe one when the two disagree."""
    p = _build(
        tmp_path, doc_ids=["a", "b"], scored=["a", "b"],
        failed_docs={"b": "boom"},
    )
    assert p["corpus"]["n_scored"] == 1
    assert p["corpus"]["doc_ids_failed"] == ["b"]
    assert any(b.startswith("failed_docs") for b in p["blockers"])


# ---------------------------------------------------------------------------
# 11. D2 — a calibration RECORD is not a calibration PASS
#
# Reviewer's probe: plant a record with kappa 0.05 and watch
# `judge_never_calibrated` disappear, leaving only a warning. `bench
# calibrate` exits 1 on exactly that kappa, and wrote the record anyway.
# ---------------------------------------------------------------------------


def test_kappa_below_the_publishable_gate_blocks(
    tmp_path: Path,
) -> None:
    from customgpt_indexer.bench.calibrate import KAPPA_GATE_PUBLISHABLE

    runs = tmp_path / "runs"
    _plant_calibration(runs, **{c: 0.05 for c in JUDGE_CRITERIA})
    p = _build(tmp_path, runs_root=runs)
    cal = p["judge"]["calibration"]
    assert cal["calibrated"] is False, "a record's existence is not a pass"
    assert cal["status"] == "kappa_below_gate"
    assert cal["kappa"] == 0.05
    assert cal["kappa_gate"] == KAPPA_GATE_PUBLISHABLE
    blocker = next(
        b for b in p["blockers"] if b.startswith("judge_calibration_below_gate")
    )
    assert "0.05" in blocker and str(KAPPA_GATE_PUBLISHABLE) in blocker
    assert p["citable"] is False


def test_a_record_for_one_criterion_does_not_vouch_for_another(
    tmp_path: Path,
) -> None:
    """`faithfulness` and `coverage` are judged by DIFFERENT prompts. A kappa
    for one says nothing about the other, but the first pass let a single
    record clear the blocker for both."""
    runs = tmp_path / "runs"
    _plant_calibration(runs, faithfulness=0.95)
    p = _build(tmp_path, runs_root=runs)
    cal = p["judge"]["calibration"]
    assert cal["calibrated"] is False
    assert cal["status"] == "missing_criteria"
    assert cal["criteria_missing"] == ["coverage"]
    blocker = next(
        b for b in p["blockers"] if b.startswith("judge_calibration_missing_criteria")
    )
    assert "coverage" in blocker


def test_nan_kappa_is_a_blocker_and_never_serialises_as_a_number(
    tmp_path: Path,
) -> None:
    """`calibrate.calibrate()` returns float('nan') for a degenerate set (e.g.
    every human rating identical). `json.dumps` writes that as a bare `NaN`,
    which is invalid strict JSON — and to the parsers that accept it, a float.
    Both ends produce a number nobody can defend."""
    runs = tmp_path / "runs"
    cal_dir = runs / "t" / "calibration"
    cal_dir.mkdir(parents=True)
    for criterion in JUDGE_CRITERIA:
        # Written by hand as a bare NaN, exactly as the un-fixed
        # `bench calibrate` would have serialised it.
        (cal_dir / f"{criterion}.json").write_text(
            '{"criterion": "' + criterion + '", "kappa": NaN, "n_items": 3}',
            encoding="utf-8",
        )
    p = _build(tmp_path, runs_root=runs)
    cal = p["judge"]["calibration"]
    assert cal["calibrated"] is False
    assert cal["status"] == "kappa_not_a_number"
    assert cal["kappa"] is None
    assert all(r["kappa"] is None for r in cal["records"])
    assert all(r["kappa_state"] == "degenerate" for r in cal["records"])
    assert any(b.startswith("judge_calibration_degenerate") for b in p["blockers"])
    # And the whole block must round-trip through STRICT json.
    json.loads(json.dumps(p, allow_nan=False))


def test_a_record_declaring_its_own_failure_is_honoured(tmp_path: Path) -> None:
    """`bench calibrate` now stamps its verdict into the record. A record that
    says it failed must block even if its kappa somehow reads high."""
    runs = tmp_path / "runs"
    _plant_calibration(
        runs, **{c: {"kappa": 0.99, "gate_publishable": False} for c in JUDGE_CRITERIA},
    )
    p = _build(tmp_path, runs_root=runs)
    assert p["judge"]["calibration"]["calibrated"] is False
    assert any(b.startswith("judge_calibration_below_gate") for b in p["blockers"])


def test_a_full_passing_calibration_clears_the_blocker(tmp_path: Path) -> None:
    """The control — otherwise "calibration always blocks" would pass every
    test above and the gate would be useless in the other direction."""
    runs = tmp_path / "runs"
    _fully_calibrated(runs, kappa=0.88, judge_prompt_sha256="f" * 64)
    p = _build(tmp_path, runs_root=runs)
    cal = p["judge"]["calibration"]
    assert cal["calibrated"] is True
    assert cal["kappa"] == 0.88
    assert not any(b.startswith("judge_calibration") for b in p["blockers"])
    assert not any(b.startswith("judge_never_calibrated") for b in p["blockers"])


def test_the_worst_kappa_on_record_is_the_one_reported(tmp_path: Path) -> None:
    """A suite is only as calibrated as its least-calibrated criterion."""
    runs = tmp_path / "runs"
    _plant_calibration(runs, faithfulness=0.95, coverage=0.62)
    p = _build(tmp_path, runs_root=runs)
    assert p["judge"]["calibration"]["kappa"] == 0.62


def test_bench_calibrate_does_not_write_a_pass_shaped_record_when_it_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """`bench calibrate` exits 1 on its own gate but used to write
    `<criterion>.json` regardless — the very filename the runner then read as
    proof of calibration. A failing record must be impossible to mistake for a
    passing one: it is named `.FAILED.json`, it stamps `gate_publishable:
    false`, and a NaN kappa is written as null."""
    from customgpt_indexer.bench import calibrate as cal_mod
    from customgpt_indexer.bench import cli as cli_mod

    runs = tmp_path / "runs"
    (runs / "t").mkdir(parents=True)
    (runs / "t" / "scorecard.json").write_text(json.dumps({
        "tag": "t", "rows": [{
            "doc_id": "a", "status": "ok",
            "criteria": [{"name": "faithfulness", "score": 1.0, "weight": 0.3}],
        }],
    }), encoding="utf-8")
    cal_file = tmp_path / "faithfulness.yaml"
    cal_file.write_text(
        "judge_model: azure:gpt-4.1\njudge_prompt_version: v1\nannotator: me\n"
        "items:\n  - artifact_path: bench/runs/t/outputs/a.json\n"
        "    human_score: 1.0\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(cli_mod, "RUNS_ROOT", runs)

    class _Args:
        criterion = "faithfulness"
        tag = "t"
        calibration_file = str(cal_file)

    rc = cli_mod.cmd_calibrate(_Args())  # type: ignore[arg-type]
    out_dir = runs / "t" / "calibration"
    written = sorted(p.name for p in out_dir.glob("*.json"))
    # A single item makes kappa degenerate -> NaN -> gate fails.
    assert rc == 1
    assert written == ["faithfulness.FAILED.json"], (
        "a failing calibration must not occupy the passing record's filename"
    )
    record = json.loads((out_dir / "faithfulness.FAILED.json").read_text())
    assert record["gate_publishable"] is False
    assert record["kappa"] is None and record["kappa_is_nan"] is True
    assert record["kappa_gate"] == cal_mod.KAPPA_GATE_PUBLISHABLE
    assert "CALIBRATION FAILED" in capsys.readouterr().out


def test_a_failed_calibration_record_still_blocks_the_next_scorecard(
    tmp_path: Path,
) -> None:
    """Even under its `.FAILED.json` name the record is found and read — the
    runner never relies on a filename to tell it a kappa passed."""
    runs = tmp_path / "runs"
    cal_dir = runs / "t" / "calibration"
    cal_dir.mkdir(parents=True)
    for criterion in JUDGE_CRITERIA:
        (cal_dir / f"{criterion}.FAILED.json").write_text(json.dumps({
            "criterion": criterion, "kappa": None, "kappa_is_nan": True,
            "gate_publishable": False,
        }), encoding="utf-8")
    p = _build(tmp_path, runs_root=runs)
    assert p["judge"]["calibration"]["calibrated"] is False
    assert p["citable"] is False


# ---------------------------------------------------------------------------
# 12. D3 — an unpriced call is not a free call
#
# `models.price()` RAISES on an unknown model and the ledger records
# `cost_usd: null, cost_confidence: "unpriced"` rather than inventing a rate.
# But nothing downstream read `GenerationStats.unpriced_calls`: the runner did
# `round(sum(r.get("cost_usd", 0.0) for r in successful), 4)`, so an unpriced
# call contributed $0.00 to a figure that looked like a total.
# `azure:gpt-5.4` — the compose model of the `high` tier — is in the price
# book's `unpriced:` section today, so this is a live path, not a hypothetical.
# ---------------------------------------------------------------------------


def test_an_unpriced_call_nulls_the_quotable_total_and_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sc = _run(
        tmp_path, monkeypatch,
        doc_ids=["a", "b"], unpriced={"b": 2},
        warnings={"b": ["azure:gpt-5.4 is deliberately unpriced"]},
    )
    agg = sc["aggregate"]
    assert agg["total_cost_usd"] is None, "an incomplete total is not a total"
    assert agg["total_cost_usd_lower_bound"] == pytest.approx(0.02)
    assert agg["total_cost_usd_confidence"] == "lower_bound"
    assert agg["n_unpriced_calls"] == 2
    cost = sc["provenance"]["cost"]
    assert cost["confidence"] == "lower_bound"
    assert cost["unpriced_calls"] == 2
    blocker = next(b for b in sc["provenance"]["blockers"] if b.startswith("unpriced_calls"))
    assert "0.02" in blocker
    assert sc["provenance"]["citable"] is False
    # The generation-level warning is carried through, not dropped.
    assert any("gpt-5.4" in w for w in sc["provenance"]["warnings"])


def test_a_fully_priced_run_keeps_its_total(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sc = _run(tmp_path, monkeypatch, doc_ids=["a", "b"])
    agg = sc["aggregate"]
    assert agg["total_cost_usd"] == pytest.approx(0.02)
    assert agg["total_cost_usd_confidence"] == "priced"
    assert agg["n_unpriced_calls"] == 0
    assert not any(
        b.startswith(("unpriced_calls", "cost_confidence")) for b in sc["provenance"]["blockers"]
    )


def test_a_pipeline_that_never_reports_unpriced_calls_reads_as_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Absence of the field is not evidence that every call was priced. The
    tempting `getattr(..., 0)` would have turned "we don't know" into "all
    good" — which is the substitution this whole module exists to block."""
    sc = _run(tmp_path, monkeypatch, doc_ids=["a"], unpriced={"a": None})
    agg = sc["aggregate"]
    assert agg["total_cost_usd"] is None
    assert agg["total_cost_usd_confidence"] == "unknown"
    assert agg["n_unpriced_calls"] is None
    assert any(
        b.startswith("cost_confidence_unknown") for b in sc["provenance"]["blockers"]
    )


def test_each_row_labels_its_own_cost_confidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The suite total is nulled, but per-row numbers survive — so each row
    has to carry its own label or a reader summing the rows by hand rebuilds
    the exact wrong number the aggregate refuses to print."""
    sc = _run(tmp_path, monkeypatch, doc_ids=["a", "b"], unpriced={"b": 1})
    rows = {r["doc_id"]: r for r in sc["rows"]}
    assert rows["a"]["cost_confidence"] == "priced"
    assert rows["a"]["unpriced_calls"] == 0
    assert rows["b"]["cost_confidence"] == "lower_bound"
    assert rows["b"]["unpriced_calls"] == 1


# ---------------------------------------------------------------------------
# 12b. Bake-off, task #7 — the runner must SURVIVE a nullable cost_usd
#
# The D1 cost-ledger rewrite made `GenerationStats.cost_usd` `float | None`:
# None whenever the run held >= 1 unpriceable call, never a partial sum. This
# runner did not get the memo and kept doing, at three sites,
#
#     round(sum(g.generation.cost_usd for g in all_trial_results), 6)
#
# which is `TypeError: unsupported operand type(s) for +: 'float' and
# 'NoneType'` on exactly those runs. The row-level site sits inside a `try`
# whose `except Exception` returns `{"status": "error", "weighted_total":
# 0.0}`, so the TypeError was SWALLOWED and every document in a run using any
# unpriced model became an error row carrying a type error in a string field.
# A benchmark that reports "everything failed" for a pricing-metadata reason
# is worse than one that crashes: it looks like a model result.
#
# The tests below fail loudly if the raw sum is ever restored. They only work
# because `_FakeGeneration` now honours the real invariant (cost_usd is None
# exactly when unpriced_calls > 0) — the old fake reported cost_usd = 0.01
# alongside unpriced_calls = 2, a state the real model REJECTS, which is
# precisely why section 12 above passed against a broken runner.
# ---------------------------------------------------------------------------


def test_an_unpriced_row_still_scores_instead_of_becoming_an_error_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The regression guard. Restore the raw `sum(...cost_usd...)` and this
    fails: the row's status flips to "error", its weighted_total to 0.0, and
    the TypeError shows up in the `error` string."""
    sc = _run(
        tmp_path, monkeypatch, doc_ids=["a", "b"], unpriced={"b": 3},
        tag="t7_row_survives",
    )
    rows = {r["doc_id"]: r for r in sc["rows"]}
    b = rows["b"]

    assert b["status"] == "ok", (
        f"an unpriceable call is a PRICING gap, not a scoring failure; the row "
        f"errored instead: {b.get('error')!r}"
    )
    assert "NoneType" not in str(b.get("error") or ""), (
        "a TypeError was swallowed into an error row — the exact failure mode "
        "this test exists to prevent"
    )
    # The document was really scored, not zeroed by the except-handler.
    assert b["weighted_total"] == pytest.approx(0.1)
    assert b["criteria"], "an error row has no criteria; this row must have them"

    # And the cost fields say the honest thing: no total, a real floor.
    assert b["cost_usd"] is None, "a row with an unpriced call has NO total"
    assert b["cost_lower_bound_usd"] == pytest.approx(0.01)
    assert b["cost_confidence"] == "lower_bound"
    assert b["unpriced_calls"] == 3
    # The fully-priced row is unaffected: a float there still proves pricing.
    assert rows["a"]["cost_usd"] == pytest.approx(0.01)
    assert rows["a"]["cost_lower_bound_usd"] == pytest.approx(0.01)
    assert rows["a"]["cost_confidence"] == "priced"

    # n_error counts real failures only; suite_passed must not be voided by a
    # pricing gap masquerading as two crashed documents.
    assert sc["aggregate"]["n_error"] == 0
    assert sc["aggregate"]["n_ok"] == 2


def test_the_null_row_total_propagates_into_the_citability_blockers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A null total must reach the reader as a blocker, not vanish. The floor
    is the sum of the PRICED portions of every row — including the priced part
    of the unpriced row, which a `r["cost_usd"] or 0.0` would have thrown
    away."""
    sc = _run(
        tmp_path, monkeypatch, doc_ids=["a", "b"], unpriced={"b": 1},
        priced_subtotals={"a": 0.05, "b": 0.07},
        warnings={"b": ["azure:gpt-5.4 is deliberately unpriced"]},
        tag="t7_blockers",
    )
    agg = sc["aggregate"]
    assert agg["total_cost_usd"] is None
    # 0.05 + 0.07 — NOT 0.05. The unpriced row's priced work still happened
    # and still cost money; dropping it understates the floor.
    assert agg["total_cost_usd_lower_bound"] == pytest.approx(0.12)
    assert agg["total_cost_usd_confidence"] == "lower_bound"

    prov = sc["provenance"]
    assert prov["cost"]["total_cost_usd_lower_bound"] == pytest.approx(0.12)
    blocker = next(b for b in prov["blockers"] if b.startswith("unpriced_calls"))
    assert "0.12" in blocker, f"the blocker must quote the floor: {blocker!r}"
    assert prov["citable"] is False


def test_per_trial_costs_render_null_rather_than_crashing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`round(None, 6)` is a TypeError. Multi-trial rows and the multi-trial
    manifest both listed per-trial costs that way, so an unpriced model took
    out the manifest too."""
    sc = _run(
        tmp_path, monkeypatch, doc_ids=["a"], unpriced={"a": 1},
        trials=2, tag="t7_trials",
    )
    row = sc["rows"][0]
    assert row["status"] == "ok"
    assert row["trial_costs"] == [None, None]
    assert row["trial_cost_lower_bounds"] == [
        pytest.approx(0.01), pytest.approx(0.01),
    ]
    assert row["cost_usd"] is None
    assert row["cost_lower_bound_usd"] == pytest.approx(0.02)
    assert row["cost_usd_last_trial"] is None
    assert row["cost_lower_bound_usd_last_trial"] == pytest.approx(0.01)

    manifest = json.loads(
        (tmp_path / "runs" / "t7_trials" / "outputs" / "a.json").read_text(encoding="utf-8")
    )
    assert manifest["trial_costs_usd"] == [None, None]
    assert manifest["total_cost_usd"] is None
    assert manifest["total_cost_usd_lower_bound"] == pytest.approx(0.02)
    # 1 unpriced call per trial x 2 trials: the count is across the row, the
    # same scope as the costs it invalidates.
    assert manifest["unpriced_calls"] == 2
    assert manifest["cost_confidence"] == "lower_bound"


def test_a_multi_trial_priced_run_still_sums_its_trials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The other half of the contract: when everything IS priced, the total is
    a real sum across trials — the fix must not have nulled the happy path."""
    sc = _run(
        tmp_path, monkeypatch, doc_ids=["a"], priced_subtotals={"a": 0.02},
        trials=3, tag="t7_priced_trials",
    )
    row = sc["rows"][0]
    assert row["trial_costs"] == [pytest.approx(0.02)] * 3
    assert row["cost_usd"] == pytest.approx(0.06)
    assert row["cost_lower_bound_usd"] == pytest.approx(0.06)
    assert row["cost_confidence"] == "priced"
    assert sc["aggregate"]["total_cost_usd"] == pytest.approx(0.06)
    assert sc["aggregate"]["total_cost_usd_confidence"] == "priced"


def test_the_suite_total_is_summed_from_row_totals_not_from_the_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`total_cost_usd` used to be the floor variable republished under the
    total's name whenever confidence happened to read "priced". Deriving it
    from the row totals means the published total is null unless every row
    produced one — a floor can never wear a total's name."""
    sc = _run(
        tmp_path, monkeypatch, doc_ids=["a", "b"],
        priced_subtotals={"a": 0.03, "b": 0.04}, tag="t7_total_source",
    )
    agg = sc["aggregate"]
    assert agg["total_cost_usd"] == pytest.approx(0.07)
    assert agg["total_cost_usd_lower_bound"] == pytest.approx(0.07)
    assert agg["total_cost_usd_confidence"] == "priced"
    assert agg["n_unpriced_calls"] == 0
    assert not any(
        b.startswith(("unpriced_calls", "cost_confidence")) for b in sc["provenance"]["blockers"]
    )


def test_summing_helpers_poison_on_unknown_and_floor_on_partial() -> None:
    """Unit-level statement of the two summing rules, so the intent survives
    even if the runner is refactored: a TOTAL is None if any part is unknown;
    a FLOOR is the sum of what IS known and is None only when nothing is."""
    from customgpt_indexer.bench.runner import _sum_lower_bounds, _sum_optional

    assert _sum_optional([0.01, 0.02]) == pytest.approx(0.03)
    assert _sum_optional([0.01, None]) is None, "a partial sum is not a total"
    assert _sum_lower_bounds([0.01, None]) == pytest.approx(0.01)
    assert _sum_lower_bounds([None, None]) is None, "no evidence is not $0.00"


# ---------------------------------------------------------------------------
# 13. D4 — an arm may never publish results for models it did not run
#
# `loop._resolve_deployments` never crashes: an unknown tier falls back to the
# .env default models behind a `log.warning` that vanishes into stderr. In a
# bake-off that means an arm reporting numbers for models it never called.
# ---------------------------------------------------------------------------


def _arms_yaml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: str) -> Path:
    arms = tmp_path / "arms.yaml"
    arms.write_text(body, encoding="utf-8")
    monkeypatch.setattr(
        runner_mod, "_find_config_file",
        lambda name: arms if name == "arms.yaml" else None,
    )
    return arms


def test_arm_with_a_cost_tier_the_loop_cannot_map_is_a_hard_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """This is the whole finding: `cost_tier: gemini_flash` is not in
    COST_TIER_MODELS, so the run would have used the .env defaults under the
    `gemini_flash_lite` label."""
    _arms_yaml(
        tmp_path, monkeypatch,
        "arms:\n  gemini_flash_lite:\n    cost_tier: gemini_flash\n",
    )
    with pytest.raises(SystemExit) as exc:
        _resolve_arm("gemini_flash_lite")
    message = str(exc.value)
    assert "gemini_flash" in message
    assert "COST_TIER_MODELS" in message
    assert "under the" in message and "label" in message


def test_unknown_arm_tier_aborts_before_spending_money(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    async def _explode(item, *, skip_judge):  # type: ignore[no-untyped-def]
        raise AssertionError("must not run the loop for an unmappable arm tier")

    _arms_yaml(tmp_path, monkeypatch, "arms:\n  bad:\n    cost_tier: nope\n")
    monkeypatch.setattr(runner_mod, "_run_one", _explode)
    root = _real_corpus(tmp_path, ["a"])
    with pytest.raises(SystemExit):
        asyncio.run(runner_mod.run_dataset(
            root, tmp_path / "runs", tag="bad_tier", skip_judge=True, arm="bad",
        ))


def test_arm_declaring_no_cost_tier_is_a_citability_blocker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """arms.yaml belongs to a sibling workstream and may grow other ways to
    name models, so this is not a hard error — but a label we cannot tie to a
    model set is still not citable."""
    _arms_yaml(
        tmp_path, monkeypatch,
        "arms:\n  mystery:\n    description: names no tier\n",
    )
    resolved = _resolve_arm("mystery")
    assert resolved["cost_tier"] is None
    assert resolved["arm_tier_declared"] is False
    p = _build(tmp_path, arm="mystery")
    assert any(b.startswith("arm_declares_no_cost_tier") for b in p["blockers"])


def test_an_effective_tier_the_loop_cannot_map_is_a_blocker(
    tmp_path: Path,
) -> None:
    """Covers the other entry point: a bad `DEFAULT_COST_TIER` in .env, or a
    per-document tier the loop does not know. Same silent fallback, same lie."""
    p = _build(tmp_path, effective_tiers={"a": "xhigh", "b": "xhigh", "c": "made_up"})
    blocker = next(b for b in p["blockers"] if b.startswith("unknown_cost_tier"))
    assert "made_up" in blocker
    assert "COST_TIER_MODELS" in blocker


def test_a_mappable_arm_tier_fires_no_arm_blocker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _arms_yaml(tmp_path, monkeypatch, "arms:\n  cheap:\n    cost_tier: low\n")
    resolved = _resolve_arm("cheap")
    assert resolved["cost_tier"] == "low"
    assert resolved["arm_tier_declared"] is True
    p = _build(
        tmp_path, arm="cheap",
        effective_tiers={"a": "low", "b": "low", "c": "low"},
    )
    assert not any(b.startswith(("arm_declares", "unknown_cost_tier")) for b in p["blockers"])


# ---------------------------------------------------------------------------
# 14. D6 — the judge integrity gate, wired to the right call sites
#
# `assert_judge_health()` raises on `n_faith == 0`, so calling it on a
# `--no-judge` run converts a deliberate choice into a spurious integrity
# failure. Calling it on a judged run BEFORE the scorecard is written would
# lose the artefact of a run that cost real money.
# ---------------------------------------------------------------------------


def test_no_judge_runs_never_reach_the_judge_health_assertion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from customgpt_indexer.bench.scorers import llm_judge as judge_mod

    called: list[str] = []
    monkeypatch.setattr(
        judge_mod, "assert_judge_health",
        lambda **kw: called.append("assert") or {},  # type: ignore[func-returns-value]
    )
    sc = _run(tmp_path, monkeypatch, doc_ids=["a"], skip_judge=True)
    assert called == [], "--no-judge must not be assessed for judge health"
    judge = sc["provenance"]["judge"]
    assert judge["health"] is None
    assert judge["health_status"].startswith("not_applicable")
    assert not any(b.startswith("judge_degraded") for b in sc["provenance"]["blockers"])
    assert not any(b.startswith("judge_health_not_collected")
                   for b in sc["provenance"]["blockers"])


def test_a_judged_run_records_health_and_asserts_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from customgpt_indexer.bench.scorers import llm_judge as judge_mod

    healthy = {
        "passed": True, "n_faithfulness_responses": 2,
        "n_faithfulness_schema_complete": 2,
        "faithfulness_schema_complete_fraction": 1.0,
        "min_complete_fraction": 0.95,
    }
    asserted: list[str] = []
    monkeypatch.setattr(judge_mod, "judge_health_report", lambda **kw: healthy)
    monkeypatch.setattr(
        judge_mod, "assert_judge_health",
        lambda **kw: (asserted.append("ok"), healthy)[1],
    )
    sc = _run(tmp_path, monkeypatch, doc_ids=["a"], skip_judge=False)
    assert asserted == ["ok"]
    assert sc["provenance"]["judge"]["health"] == healthy
    assert not any(b.startswith("judge_degraded") for b in sc["provenance"]["blockers"])


def test_a_degraded_judge_blocks_and_the_scorecard_survives_the_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The gate raises — but only after scorecard.json is on disk, so the
    evidence of a paid run is never lost to its own integrity check."""
    from customgpt_indexer.bench.scorers import llm_judge as judge_mod

    degraded = {
        "passed": False, "n_faithfulness_responses": 4,
        "n_faithfulness_schema_complete": 1,
        "faithfulness_schema_complete_fraction": 0.25,
        "min_complete_fraction": 0.95,
    }
    monkeypatch.setattr(judge_mod, "judge_health_report", lambda **kw: degraded)

    def _raise(**kw: object) -> dict:
        raise judge_mod.JudgeIntegrityError("too degraded to cite")

    monkeypatch.setattr(judge_mod, "assert_judge_health", _raise)
    with pytest.raises(judge_mod.JudgeIntegrityError):
        _run(tmp_path, monkeypatch, doc_ids=["a"], skip_judge=False, tag="degraded")

    on_disk = json.loads(
        (tmp_path / "runs" / "degraded" / "scorecard.json").read_text(encoding="utf-8")
    )
    prov = on_disk["provenance"]
    assert prov["judge"]["health"] == degraded
    blocker = next(b for b in prov["blockers"] if b.startswith("judge_degraded"))
    assert "1/4" in blocker
    assert prov["citable"] is False


def test_judge_health_accumulator_is_reset_per_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The accumulator is a module-level singleton. Without a reset, run 2
    would report run 1's responses — a health figure that is not about the
    scorecard it is printed on."""
    from customgpt_indexer.bench.scorers import llm_judge as judge_mod

    resets: list[str] = []
    monkeypatch.setattr(
        judge_mod, "reset_judge_health", lambda: resets.append("reset"),
    )
    monkeypatch.setattr(judge_mod, "judge_health_report", lambda **kw: {"passed": True})
    monkeypatch.setattr(judge_mod, "assert_judge_health", lambda **kw: {"passed": True})
    _run(tmp_path, monkeypatch, doc_ids=["a"], skip_judge=False)
    assert resets == ["reset"]


# ---------------------------------------------------------------------------
# 15. Serialisation — a scorecard that strict JSON cannot read is not a
#     scorecard, and a value erased at write time is a defect, not a detail.
# ---------------------------------------------------------------------------


def test_scorecard_json_is_strict_json_with_no_nan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sc = _run(tmp_path, monkeypatch, doc_ids=["a", "b"], fail={"b": "boom"})
    raw = (tmp_path / "runs" / "r2" / "scorecard.json").read_text(encoding="utf-8")
    json.loads(raw, parse_constant=lambda c: (_ for _ in ()).throw(
        AssertionError(f"non-finite constant {c!r} in scorecard.json")
    ))
    assert sc["provenance"]["provenance_version"] == PROVENANCE_VERSION


def test_a_non_finite_score_is_erased_and_promoted_to_a_blocker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A NaN that had to be erased at serialisation time must not read as a
    clean null."""
    import asyncio

    from customgpt_indexer.bench.rubric import CriterionResult

    async def _fake_run_one(item, *, skip_judge):  # type: ignore[no-untyped-def]
        return _FakeGenerateResult(), [
            CriterionResult(name="format_compliance", score=float("nan"), weight=1.0),
        ]

    monkeypatch.setattr(runner_mod, "_run_one", _fake_run_one)
    root = _real_corpus(tmp_path, ["a"])
    sc = asyncio.run(runner_mod.run_dataset(
        root, tmp_path / "runs", tag="nan_run", skip_judge=True,
    ))
    blockers = [b for b in sc["provenance"]["blockers"] if b.startswith("non_finite_value")]
    assert any("$.aggregate.mean_score" in b for b in blockers), blockers
    assert sc["provenance"]["citable"] is False
    # The file parses under strict JSON (the blocker TEXT mentions "NaN" as
    # prose, so grepping the raw bytes for it is the wrong check — parse it).
    raw = (tmp_path / "runs" / "nan_run" / "scorecard.json").read_text(encoding="utf-8")
    parsed = json.loads(raw, parse_constant=lambda c: (_ for _ in ()).throw(
        AssertionError(f"non-finite constant {c!r} in scorecard.json")
    ))
    assert parsed["aggregate"]["mean_score"] is None


def test_strip_non_finite_reports_the_path_of_every_erasure() -> None:
    cleaned, found = runner_mod._strip_non_finite(
        {"a": [1.0, float("nan")], "b": {"c": float("inf")}, "d": "ok"}
    )
    assert cleaned == {"a": [1.0, None], "b": {"c": None}, "d": "ok"}
    assert sorted(found) == ["$.a[1]=nan", "$.b.c=inf"]
    assert not math.isnan(0.0)  # sanity: the helper leaves finite floats alone
