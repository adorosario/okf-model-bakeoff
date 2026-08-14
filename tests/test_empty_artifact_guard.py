"""An empty init.md is a FAILED generation, never a low-scoring success.

CN1 / kimi-k2.6.

THE DEFECT, REPRODUCED
----------------------
`bench/runs/cn1_a13-kimik26/scorecard.json` reports, for 11 of its 16 rows:

    "status": "ok", "init_md_token_count": 0, "weighted_total": ~0.30

The model returned nothing. The pipeline wrote frontmatter around the nothing,
the runner scored the frontmatter, and eleven contentless documents were
averaged into `mean_score: 0.5259` as though they were merely mediocre
outputs. Any of them would have been INDEXED — a document whose body is
whatever scaffolding this process emits — while the caller was billed for the
tokens that produced nothing. The run cost $0.92 and reported it with
confidence `"priced"`.

This is the house rule in its purest form: *a missing thing must never render
as a good value.* A score of 0.30 is a value. It says "this arm is bad at
summarising". The truth was "this arm returned no summary at all", which is a
different fact, and the one that decides whether the arm is usable.

WHY A SEPARATE FILE
-------------------
The guard landed across FOUR call sites and no test file. Each site is a
different consumer, and closing only some of them leaves the defect live where
it matters most — the shipped product, not the benchmark:

    loop._run_loop          the generator. The authoritative gate.
    bench/runner            the benchmark row.
    tasks._cached_*         the Celery idempotency cache, which can hold
                            entries written BEFORE the gate existed.
    api.get_task            what an HTTP caller actually believes.

THE TRAP THIS FILE EXISTS TO SPRING
-----------------------------------
The guard works by stripping everything the pipeline can emit without the
model producing a token — frontmatter, headings, fences, rules, bare bullets
— and requiring what remains to be non-empty. The obvious way to get that
wrong is to catch the TINY-DOC BYPASS, which deliberately emits a very SHORT
artefact: 4 of the 16 corpus documents (206-332 tokens) skip Compose entirely
and inline their source verbatim. Short is not empty. If the guard ever starts
rejecting those, it has replaced a false success with a false failure, so
`test_the_tiny_doc_bypass_survives_the_guard` runs the REAL renderer over the
REAL corpus payloads rather than a hand-written string that could drift away
from what the bypass actually emits.
"""
from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from customgpt_indexer.agent import loop as loop_mod
from customgpt_indexer.agent.loop import (
    EmptyArtifactError,
    assert_artifact_nonempty,
    init_md_body_text,
)
from customgpt_indexer.bench import runner as runner_mod
from customgpt_indexer.models import (
    DocumentMetadata,
    ExtractionMetadata,
    GenerateRequest,
    SourceDescriptor,
    build_ledger_entry,
    skipped_ledger_entry,
)

DATASET = Path("/app/bench/dataset")


# =====================================================================
# Part 1 — what "empty" means
# =====================================================================


@pytest.mark.parametrize(
    "init_md",
    [
        pytest.param("", id="empty-string"),
        pytest.param("   \n\n  \n", id="whitespace-only"),
        pytest.param(None, id="none"),
        pytest.param('---\n{"a": 1}\n---\n', id="frontmatter-only"),
        pytest.param("---\na: 1\n---\n\n# (compose aborted: budget cap)\n",
                     id="frontmatter-plus-heading"),
        pytest.param("# Title\n\n## Section\n\n### Sub\n", id="headings-only"),
        pytest.param("```json\n```\n", id="empty-fence"),
        pytest.param("---\n***\n___\n", id="rules-only"),
        pytest.param("# T\n\n|---|:--:|\n| |\n", id="table-rule-only"),
        pytest.param("# T\n\n-\n-\n>\n", id="bare-bullets-only"),
    ],
)
def test_scaffolding_without_content_is_empty(init_md: str | None) -> None:
    """Every one of these is something THIS PROCESS can emit with the model
    having produced zero content tokens. That is what makes the remainder
    evidence rather than decoration."""
    assert init_md_body_text(init_md) == ""
    with pytest.raises(EmptyArtifactError) as caught:
        assert_artifact_nonempty(init_md, document_id="doc1")
    assert caught.value.document_id == "doc1"


@pytest.mark.parametrize(
    "init_md",
    [
        pytest.param("---\na: 1\n---\n\n# T\n\nOne real sentence.\n", id="a-sentence"),
        pytest.param("# T\n\nI cannot help with that.\n", id="a-refusal"),
        pytest.param("x", id="a-single-character"),
        pytest.param("# T\n\n| a | b |\n|---|---|\n| 1 | 2 |\n", id="a-real-table-row"),
        pytest.param("# T\n\n- a real bullet\n", id="a-bullet-with-text"),
        pytest.param("```json\n{\"a\": 1}\n```\n", id="fence-with-contents"),
    ],
)
def test_short_but_real_artefacts_pass(init_md: str) -> None:
    """The gate is 'did anything come back', NOT 'is it any good'.

    A refusal is a BAD artefact, not a MISSING one: the rubric already scores
    it near zero and the row still reads as attempted-and-poor. Rejecting it
    here would convert a real measurement into a null one, which is the same
    class of error in the opposite direction."""
    assert init_md_body_text(init_md) != ""
    assert_artifact_nonempty(init_md, document_id="doc1")  # must not raise


def test_the_error_carries_the_spend_not_just_the_failure() -> None:
    """A failure that makes the money disappear is the mirror image of a
    success that makes the emptiness disappear. Both are a wrong number
    presented with confidence."""
    with pytest.raises(EmptyArtifactError) as caught:
        assert_artifact_nonempty(
            "", document_id="doc1", init_md_token_count=0,
            tokens_out=24_000, compose_path="openrouter:moonshotai/kimi-k2.6",
            cost_lower_bound_usd=0.0731,
        )
    exc = caught.value
    assert exc.tokens_out == 24_000
    assert exc.cost_lower_bound_usd == pytest.approx(0.0731)
    assert "0.073100" in str(exc)
    assert "does not refund it" in str(exc)


def test_an_unknown_spend_says_so_rather_than_reading_as_zero() -> None:
    with pytest.raises(EmptyArtifactError) as caught:
        assert_artifact_nonempty("", document_id="doc1", cost_lower_bound_usd=None)
    assert "UNKNOWN (not zero)" in str(caught.value)


# =====================================================================
# Part 2 — THE TRAP: short-but-real must survive
# =====================================================================


def _metadata(doc_id: str, *, title: str, summary: str) -> DocumentMetadata:
    now = datetime.now(tz=UTC)
    return DocumentMetadata(
        document_id=doc_id, project_id=1, page_id=1, pipeline_version="test",
        source_type="md", source_uri="x", source_mimetype="text/markdown",
        source_bytes=10, file_sha256="0" * 64, extraction_tool="raw-md",
        original_format="text/markdown", ingest_timestamp=now,
        title=title, abstract="ab", summary_short=summary, summary_long="sl",
        document_type="blog_post", domain="general",
    )


TINY_DOCS = [
    "adversarial_minimal_globex",
    "support_ticket_001_login_reset",
    "support_ticket_002_bulk_import_stuck",
    "support_ticket_003_webhook_secret",
]


@pytest.mark.skipif(not DATASET.exists(), reason="corpus not mounted")
@pytest.mark.parametrize("doc_id", TINY_DOCS)
def test_the_tiny_doc_bypass_survives_the_guard(doc_id: str) -> None:
    """THE REGRESSION THIS FILE IS MOST FOR.

    These 4 corpus documents are 206-332 tokens, under
    `tiny_doc_inline_threshold`, so Compose is skipped and the source is
    inlined VERBATIM. The artefact is deliberately short. Short is not empty:
    its body IS the document.

    Built with the real `_render_tiny_doc_init_md` over the real payload
    rather than a hand-written sample, so the test cannot keep passing against
    a renderer that has changed."""
    payload = json.loads((DATASET / doc_id / "payload.json").read_text())
    full_text = payload["full_text"]
    init_md = loop_mod._render_tiny_doc_init_md(
        _metadata(doc_id, title="T", summary="a short summary"), full_text,
    )

    body = init_md_body_text(init_md)
    assert body, f"{doc_id}: the tiny-doc bypass was classified as EMPTY"
    # Not merely non-empty — the SOURCE PROSE survived the strip, which is the
    # whole claim the bypass makes about itself.
    #
    # The probe skips the source's own headings on purpose. The strip removes
    # markup wherever it came from, so an inlined `# Support Ticket #20389`
    # is discarded exactly like a generated one — correctly, since a heading
    # is structure in either case. What must survive is the prose underneath;
    # a document consisting of nothing BUT headings genuinely has no content.
    probe = next(
        ln.strip() for ln in full_text.splitlines()
        if len(ln.strip()) > 20 and not ln.lstrip().startswith(("#", "|", ">", "-", "*"))
    )
    assert probe in body, f"{doc_id}: source prose did not survive the strip"

    assert_artifact_nonempty(
        init_md, document_id=doc_id, compose_path="(skipped: tiny-doc-inline)",
    )


@pytest.mark.skipif(not DATASET.exists(), reason="corpus not mounted")
def test_no_corpus_document_is_terse_enough_to_be_mistaken_for_empty() -> None:
    """The other half of the false-positive question: a legitimately terse
    document must not trip the guard just by being short. Runs every document
    in the corpus through the strip as if it had been inlined."""
    checked = 0
    for doc_dir in sorted(DATASET.iterdir()):
        payload_path = doc_dir / "payload.json"
        if not payload_path.is_file():
            continue
        full_text = json.loads(payload_path.read_text())["full_text"]
        init_md = loop_mod._render_tiny_doc_init_md(
            _metadata(doc_dir.name, title="T", summary="s"), full_text,
        )
        assert init_md_body_text(init_md), f"{doc_dir.name} read as empty"
        checked += 1
    assert checked >= 16, f"expected the 16-doc corpus, saw {checked}"


# =====================================================================
# Part 3 — the bench runner: an empty artefact is an ERROR ROW
# =====================================================================


def _request(doc_id: str) -> GenerateRequest:
    return GenerateRequest(
        document_id=doc_id, project_id=1, page_id=1,
        source=SourceDescriptor(
            type="md", filename=f"{doc_id}.md", mimetype="text/markdown",
            bytes=10, sha256="0" * 64,
        ),
        full_text="# H\n\nbody body body",
        extraction_metadata=ExtractionMetadata(
            tool="raw-md", confidence=1.0, warnings=[],
        ),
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


def _paid_ledger() -> list[Any]:
    """Two billed calls plus the deterministic steps, as a real run leaves."""
    return [
        skipped_ledger_entry(step="survey", reason="deterministic (no LLM)"),
        *[
            build_ledger_entry(
                step=step, provider="openrouter", model="moonshotai/kimi-k2.6",
                tokens_in=12_000, tokens_out=12_000,
            )
            for step in ("extract", "compose")
        ],
    ]


class _Gen:
    def __init__(self, ledger: list[Any]) -> None:
        from customgpt_indexer.models import (
            ledger_cost_usd,
            ledger_priced_subtotal_usd,
        )
        self.ledger = ledger
        self.cost_usd = ledger_cost_usd(ledger)
        self.cost_lower_bound_usd = ledger_priced_subtotal_usd(ledger)
        self.unpriced_calls = 0
        self.warnings: list[str] = []
        self.tokens_in = sum(e.tokens_in for e in ledger)
        self.tokens_out = sum(e.tokens_out for e in ledger)
        self.models_used = ["moonshotai/kimi-k2.6"]
        self.started_at = self.finished_at = datetime.now(tz=UTC)


class _Result:
    """Stands in for the kimi-k2.6 rows: paid for, and contentless."""

    def __init__(self, init_md: str, ledger: list[Any]) -> None:
        self.document_id = "empty_doc"
        self.init_md = init_md
        self.init_md_token_count = len(init_md) // 4
        self.generation = _Gen(ledger)

    def model_dump_json(self, indent: int = 2) -> str:
        return json.dumps({"init_md": self.init_md}, indent=indent)


def _run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    from customgpt_indexer.bench.rubric import CriterionResult

    good_ledger = [
        build_ledger_entry(
            step="compose", provider="openrouter",
            model="moonshotai/kimi-k2.6", tokens_in=100, tokens_out=100,
        ),
    ]

    async def _fake_run_one(item, *, skip_judge, with_hhem=False):  # type: ignore[no-untyped-def]
        if item.doc_id == "empty_doc":
            # Exactly the cn1 shape: frontmatter + a heading, nothing else,
            # after two fully-billed calls.
            return (
                _Result("---\nx: 1\n---\n# Title\n", _paid_ledger()),
                [CriterionResult(name="format_compliance", score=1.0, weight=1.0)],
            )
        return (
            _Result("---\nx: 1\n---\n# T\n\nreal content here\n", good_ledger),
            [CriterionResult(name="format_compliance", score=1.0, weight=1.0)],
        )

    monkeypatch.setattr(runner_mod, "_run_one", _fake_run_one)
    root = _corpus(tmp_path, ["ok_doc", "empty_doc"])
    return asyncio.run(runner_mod.run_dataset(
        root, tmp_path / "runs", tag="empty", skip_judge=True,
    ))


def test_an_empty_artefact_is_an_error_row_not_a_scored_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """THE HEADLINE. In cn1 this row was `status: "ok"` with a weighted_total
    around 0.30, and it was averaged in."""
    sc = _run(tmp_path, monkeypatch)
    row = next(r for r in sc["rows"] if r["doc_id"] == "empty_doc")

    assert row["status"] == "error"
    assert row["passed_doc_gate"] is False
    assert "empty artefact" in row["error"]
    # The reason is legible without opening a log.
    assert "no content was returned" in row["error"]


def test_the_empty_row_is_excluded_from_the_mean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`mean_score` must describe the documents that produced artefacts. An
    empty document is not a 0.30-quality document, and it is not safe to
    assume it would have scored like the rest."""
    sc = _run(tmp_path, monkeypatch)
    agg = sc["aggregate"]

    assert agg["n"] == 2
    assert agg["n_ok"] == 1
    assert agg["n_error"] == 1
    # The one surviving row scored 1.0; had the empty row been averaged in at
    # its `weighted_total: 0.0`, this would read 0.5.
    assert agg["mean_score"] == 1.0
    corpus = sc["provenance"]["corpus"]
    assert "empty_doc" in corpus["doc_ids_failed"]
    assert "empty_doc" not in corpus["doc_ids_scored"]
    # Attempted-and-lost, NOT never-attempted. `mean_score` describes 1 of 2
    # documents and the scorecard has to say so out loud.
    assert corpus["n_failed"] == 1
    assert corpus["coverage_fraction"] == 0.5


def test_the_empty_rows_spend_is_still_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B5, applied to this failure mode. The 24,000 tokens were really billed.
    A benchmark that drops them makes the emptiest arm look like the cheapest
    one — the bias whose sign always favours the worse model."""
    sc = _run(tmp_path, monkeypatch)
    row = next(r for r in sc["rows"] if r["doc_id"] == "empty_doc")
    agg = sc["aggregate"]

    # The document did not finish, so its total does not exist...
    assert row["cost_usd"] is None
    # ...but the floor is real, published, and non-zero.
    assert row["cost_lower_bound_usd"] > 0
    assert agg["total_cost_usd"] is None, "an error row must poison the total"
    assert agg["total_cost_usd_confidence"] == "lower_bound"
    assert agg["total_cost_usd_lower_bound"] >= row["cost_lower_bound_usd"]
    assert sc["provenance"]["citable"] is False


# =====================================================================
# Part 4 — the SERVICE paths. A bench-only fix leaves the product broken.
# =====================================================================


def test_the_idempotency_cache_refuses_to_serve_an_empty_artefact() -> None:
    """The cache can hold entries written before the gate existed. Replaying
    one would resurrect the defect after the generator was fixed."""
    from customgpt_indexer.tasks import _cached_artifact_is_empty

    assert _cached_artifact_is_empty(
        {"init_md": "---\nx: 1\n---\n# Title\n", "init_md_token_count": 0}, "d1",
    ) is True
    assert _cached_artifact_is_empty(
        {"init_md": "---\nx: 1\n---\n# T\n\nreal body\n"}, "d1",
    ) is False


def test_a_cache_entry_with_no_init_md_is_treated_as_empty() -> None:
    """A dict we CAN read that simply has no `init_md` is empty, not
    unfamiliar — `.get` returns None and None is the defect. The cost of
    being wrong here is one regeneration; the cost of the other answer is
    serving a contentless document."""
    from customgpt_indexer.tasks import _cached_artifact_is_empty

    assert _cached_artifact_is_empty({"unexpected": "shape"}, "d1") is True
    assert _cached_artifact_is_empty({}, "d1") is True


def test_a_cache_payload_of_the_wrong_TYPE_fails_open() -> None:
    """The genuine fail-open branch, which the case above is often mistaken
    for. A payload that is not a mapping at all cannot be inspected — `.get`
    raises — and an unreadable entry is NOT evidence of emptiness. Refusing
    every shape we do not recognize would be its own outage, so this one is
    served and the surprise is logged."""
    from customgpt_indexer.tasks import _cached_artifact_is_empty

    assert _cached_artifact_is_empty(["not", "a", "mapping"], "d1") is False  # type: ignore[arg-type]


def test_result_level_guard_fails_open_on_a_foreign_object() -> None:
    """`assert_result_artifact_nonempty` is defense in depth, not the
    authoritative gate. An object with no `init_md` AT ALL is not a
    GenerateResult, and an unrecognized shape is not evidence of emptiness."""
    from customgpt_indexer.agent.loop import assert_result_artifact_nonempty

    class _NotAResult:
        pass

    assert_result_artifact_nonempty(_NotAResult())  # must not raise

    class _Empty:
        init_md = "---\nx: 1\n---\n# T\n"
        document_id = "d1"

    with pytest.raises(EmptyArtifactError):
        assert_result_artifact_nonempty(_Empty())


def test_http_never_serves_an_empty_artefact_as_succeeded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The original defect, served over HTTP: `status: "succeeded"`, an empty
    `init_md`, and no error at all. This is what a caller BELIEVES, so it is
    the last place the lie can be told."""
    from fastapi.testclient import TestClient

    from customgpt_indexer.api import app
    from customgpt_indexer.settings import settings as _s

    monkeypatch.setattr(_s, "indexer_api_keys", "")

    payload = json.loads(_request("01HXAPI0000000000000000").model_dump_json())

    async def empty_run_loop(req):  # type: ignore[no-untyped-def]
        raise EmptyArtifactError(
            document_id=req.document_id,
            reason="the model returned an empty response body",
            init_md_token_count=0, tokens_out=24_000,
            compose_path="openrouter:moonshotai/kimi-k2.6",
            cost_lower_bound_usd=0.0731,
        )

    client = TestClient(app)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("customgpt_indexer.tasks.run_loop", empty_run_loop)
        r = client.post("/tasks", json=payload)
    assert r.status_code == 202
    task_id = r.json()["task_id"]

    poll = client.get(f"/tasks/{task_id}")
    assert poll.status_code == 200
    body = poll.json()
    assert body["status"] == "failed", (
        "an empty artefact served as 'succeeded' IS the defect"
    )
    assert body["result"] is None, "the empty artefact must never be handed back"
    assert body["error"]
