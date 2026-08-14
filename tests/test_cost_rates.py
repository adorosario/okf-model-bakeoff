"""Cost-rate correctness.

Part 1 (original, reviewer P0): the meta-eval judge's own rates dict.

Part 2 (Stage 0): the real cost instrument — `config/model_rates.yaml` +
`models.price()` + the per-call ledger. These tests exist because the previous
instrument understated the as-built pipeline by ~2.9x through four
simultaneous defects, and the point of Stage 0 is that the numbers this repo
publishes are TRUE, not that they look good. The tests below are therefore
written to FAIL LOUDLY rather than to pass conveniently:

  * every model any tier can select is either priced or explicitly, reasonably
    acknowledged as unpriced (no third state);
  * `verified_on` cannot silently rot past 180 days;
  * there is provably no fallback rate — an unknown model raises;
  * the gpt-5.5 272,000-token context boundary is exercised on both sides;
  * a stubbed 3-call run produces exactly 3 priced ledger entries whose sum IS
    `GenerationStats.cost_usd` — i.e. the classify pass can no longer vanish.
"""
from __future__ import annotations

import datetime as _dt
import logging
import os
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from customgpt_indexer.meta_eval.judge import (
    _AZURE_RATES_PER_M,
    _estimate_cost_usd,
)
from customgpt_indexer.models import (
    ExtractionMetadata,
    GenerateRequest,
    GenerationStats,
    PriceBookUnavailableError,
    PricingError,
    SourceDescriptor,
    UnknownModelError,
    UnpricedModelError,
    build_ledger_entry,
    format_cost_usd,
    ledger_cost_usd,
    ledger_priced_subtotal_usd,
    namespaced_model_id,
    packaged_rate_book_path,
    price,
    rate_book,
    skipped_ledger_entry,
    unaccounted_ledger_entry,
)

# =====================================================================
# Part 1 — meta_eval.judge rates (pre-existing; judge.py is hardened
# separately in Stage 0.6, at which point it should migrate onto
# models.price() and these three tests should be deleted with it).
# =====================================================================


def test_rates_cover_settings_defaults() -> None:
    """Both gpt-4o* (settings.py defaults) and gpt-4.1* (project .env values)
    must have rates declared."""
    for required in ("gpt-4o", "gpt-4o-mini", "gpt-4.1", "gpt-4.1-mini"):
        assert required in _AZURE_RATES_PER_M, f"missing cost rate for {required!r}"


@pytest.mark.parametrize("deployment,tokens_in,tokens_out,expected", [
    ("gpt-4o-mini", 1_000_000, 1_000_000, 0.15 + 0.60),
    ("gpt-4o",      1_000_000, 1_000_000, 2.50 + 10.00),
    ("gpt-4.1",     1_000_000, 1_000_000, 2.00 + 8.00),
    ("gpt-4.1-mini", 1_000_000, 1_000_000, 0.40 + 1.60),
])
def test_estimate_cost_per_million(
    deployment: str, tokens_in: int, tokens_out: int, expected: float,
) -> None:
    cost = _estimate_cost_usd(deployment, tokens_in, tokens_out)
    assert cost == pytest.approx(expected, rel=1e-9)


def test_unknown_deployment_warns_and_falls_back(caplog: pytest.LogCaptureFixture) -> None:
    """Unknown deployment must log a warning AND use the conservative
    (worst-case) gpt-4o rate, NOT a silent (1.0, 4.0) average."""
    with caplog.at_level(logging.WARNING, logger="customgpt_indexer.meta_eval.judge"):
        cost = _estimate_cost_usd("imaginary-model-v99", 1_000_000, 1_000_000)
    assert cost == pytest.approx(2.50 + 10.00)
    assert any("no cost rate for deployment" in r.message for r in caplog.records)


def test_zero_tokens_zero_cost() -> None:
    assert _estimate_cost_usd("gpt-4o", 0, 0) == 0.0


# =====================================================================
# Part 2 — the Stage 0 price book
# =====================================================================

_MAX_RATE_AGE_DAYS = 180


def _config_symlink_path() -> Path | None:
    """`config/model_rates.yaml` if this environment can see it at all."""
    for parent in Path(__file__).resolve().parents[:4]:
        candidate = parent / "config" / "model_rates.yaml"
        if candidate.exists() or candidate.is_symlink():
            return candidate
    return None


def test_rate_book_loads_and_is_nonempty() -> None:
    book = rate_book()
    assert book.schema_version == 1
    assert book.models, "price book has no rate rows"
    assert book.azure_billing_tier in book.azure_tier_multipliers


# ---------- D2: the price book cannot rot behind a skipped guard ----------
#
# These four tests are the replacement for `test_embedded_rate_book_matches_
# disk`, which a reviewer proved SKIPPED inside the container — the only place
# tests are ever run here — because ./config is not bind-mounted. A guard that
# is inert in the environment that runs it guards nothing.
#
# The fix is structural rather than procedural: there is now ONE file, inside
# the package, at a path that is always mounted and always installed. These
# tests are therefore all FATAL from inside the container.


def test_price_book_is_loaded_from_the_packaged_file_not_a_copy() -> None:
    """The rates that price real calls must come from a real file on disk.

    If this ever reports an `embedded:` / synthesized origin again, the
    container is pricing calls from something a human cannot edit and CI
    cannot diff."""
    book = rate_book()
    packaged = packaged_rate_book_path()
    assert packaged.is_file(), (
        f"packaged price book missing at {packaged}; costs would be UNKNOWN "
        "for every call in this environment"
    )
    assert book.origin == "src/customgpt_indexer/model_rates.yaml", book.origin
    assert Path(book.source_path).resolve() == packaged.resolve()
    assert not book.origin.startswith("embedded"), (
        "the hand-copied embedded price book has come back; delete it"
    )


def test_no_embedded_price_book_constant_survives_in_models() -> None:
    """Structural lock. The hand-copied constant is the defect, not the fix.

    It existed because ./config was unreachable in the container; the file now
    lives inside the package, so nothing justifies a second copy. A future
    edit that reintroduces one reintroduces a book that CI diffs and the
    container ignores."""
    from customgpt_indexer import models as models_module

    for banned in ("_EMBEDDED_MODEL_RATES_YAML", "_EMBEDDED_MODEL_RATES_YAML_RAW"):
        assert not hasattr(models_module, banned), (
            f"models.{banned} is back — the price book must have exactly one copy"
        )
    source = Path(models_module.__file__).read_text(encoding="utf-8")
    assert "context_tiers:" not in source, (
        "models.py contains inline YAML rate rows again — the price book must "
        "live only in src/customgpt_indexer/model_rates.yaml"
    )


def test_config_path_is_the_same_file_not_a_second_copy() -> None:
    """`config/model_rates.yaml` must be a symlink to the packaged book.

    Two files that are supposed to agree is the arrangement that just failed.
    Where `config/` is visible (host, CI, and the container once ./config is
    mounted) this asserts they are literally the same inode, so 'drift' is not
    a state the repo can be in."""
    config_path = _config_symlink_path()
    if config_path is None:
        pytest.skip("config/ is not visible from this environment")
    packaged = packaged_rate_book_path()
    assert config_path.is_symlink(), (
        f"{config_path} is a regular file — it must be a symlink to {packaged}, "
        "not a second copy of the rates"
    )
    assert config_path.resolve() == packaged.resolve(), (
        f"{config_path} resolves to {config_path.resolve()}, not the packaged "
        f"price book {packaged}"
    )
    assert os.path.samefile(config_path, packaged)


def test_repo_contains_no_second_rates_file() -> None:
    """Nobody has quietly re-added a parallel price book.

    Scans every directory this process can see (in the container that is the
    mounted source tree; on the host it is the whole repo) for a second
    regular file named `model_rates.yaml`."""
    packaged = packaged_rate_book_path().resolve()
    # The repo/app root: /app in the container, the checkout on the host.
    # Deliberately NOT `parents[:3]`, which would include `/` and send rglob
    # walking the whole filesystem.
    root = Path(__file__).resolve().parents[1]
    duplicates: list[str] = []
    for found in root.rglob("model_rates.yaml"):
        if ".git" in found.parts or found.is_symlink():
            continue
        if found.resolve() != packaged:
            duplicates.append(str(found))
    assert not duplicates, (
        f"second copy/copies of the price book found: {sorted(set(duplicates))}. "
        "There must be exactly one file; symlink to it instead."
    )


def test_missing_price_book_makes_costs_unknown_never_free(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The failure mode when the book is gone must be UNKNOWN, not $0.00.

    This is the D1 rule applied to the book itself: an instrument that cannot
    read its rate table must not report cheap runs."""
    monkeypatch.setenv("CUSTOMGPT_MODEL_RATES_PATH", str(tmp_path / "nope.yaml"))
    rate_book.cache_clear()
    try:
        with pytest.raises(PriceBookUnavailableError):
            price("azure:gpt-4.1-mini", tokens_in=1_000, tokens_out=1_000)
        entry = build_ledger_entry(
            step="extract", provider="azure", model="gpt-4.1-mini",
            tokens_in=1_000_000, tokens_out=1_000_000,
        )
        assert entry.cost_usd is None
        assert entry.cost_confidence == "unpriced"
        assert ledger_cost_usd([entry]) is None
    finally:
        monkeypatch.delenv("CUSTOMGPT_MODEL_RATES_PATH", raising=False)
        rate_book.cache_clear()


# ---------- Coverage: nothing the config can select may be a surprise ----------


def _referenced_model_ids() -> set[str]:
    """Every model id any tier or .env default can put in front of the pricer."""
    from customgpt_indexer.agent.loop import COST_TIER_MODELS
    from customgpt_indexer.settings import settings

    referenced: set[str] = set()
    for extract, compose in COST_TIER_MODELS.values():
        referenced.add(namespaced_model_id("azure", extract))
        referenced.add(namespaced_model_id("azure", compose))
    referenced.add(namespaced_model_id("azure", settings.azure_openai_deployment_extract))
    referenced.add(namespaced_model_id("azure", settings.azure_openai_deployment_compose))
    return referenced


def test_every_referenced_model_is_priced_or_explicitly_unpriced() -> None:
    """No third state.

    A referenced model is either priced from a verified source, or listed in
    `unpriced:` with a reason. What killed the old instrument was the third
    state — referenced, unlisted, and silently given a made-up rate."""
    book = rate_book()
    known = set(book.models) | set(book.unpriced)
    missing = sorted(_referenced_model_ids() - known)
    assert not missing, (
        f"model(s) reachable from the tier/.env config with no price-book entry: "
        f"{missing}. Add a verified row to config/model_rates.yaml, or add it to "
        "`unpriced:` with a reason. Do NOT add a fallback rate."
    )


def test_unpriced_entries_carry_a_real_reason() -> None:
    """`unpriced:` must not become a dumping ground.

    Every entry needs a substantive reason, so 'we didn't get round to it'
    stays visible instead of hiding behind an empty acknowledgement."""
    book = rate_book()
    assert book.unpriced, (
        "expected at least gpt-5.4 to be acknowledged as unpriced; if every "
        "model is now priced, delete this assertion along with the section"
    )
    for model_id, entry in book.unpriced.items():
        reason = str(entry.get("reason", "")).strip()
        assert len(reason) >= 40, f"{model_id} unpriced with a non-reason: {reason!r}"


def test_priced_rows_carry_provenance_and_are_not_stale() -> None:
    """Every rate row cites a source and a verification date <= 180 days old.

    This is the guard that stops this file rotting into the state loop.py's
    dict was in — where 'placeholder, refine when published' sat in the
    shipped default for months."""
    book = rate_book()
    today = _dt.date.today()
    for model_id, row in book.models.items():
        assert row.get("source_url", "").startswith("http"), f"{model_id}: no source_url"
        verified = _dt.date.fromisoformat(str(row["verified_on"]))
        age = (today - verified).days
        assert age <= _MAX_RATE_AGE_DAYS, (
            f"{model_id} rate was verified {age} days ago (max {_MAX_RATE_AGE_DAYS}). "
            "Re-verify against source_url and bump verified_on."
        )
        assert age >= 0, f"{model_id} verified_on is in the future: {verified}"


def test_every_row_has_a_complete_rate_pair() -> None:
    """A row must price BOTH directions, or be context-tiered and price both
    in every tier. A half-populated row is how an input-only understatement
    hides."""
    for model_id, row in rate_book().models.items():
        if "context_tiers" in row:
            for tier in row["context_tiers"]:
                assert "in" in tier and "out" in tier, f"{model_id}: incomplete tier {tier}"
        else:
            assert "in" in row and "out" in row, f"{model_id}: missing in/out"


# ---------- The core contract: NO FALLBACK PATH EXISTS ----------


def test_price_raises_on_unknown_model() -> None:
    """The single most important test in this file.

    `_estimate_cost` used to answer for a model it had never heard of, using a
    gpt-4o-class rate. That is how gpt-5-nano shipped at a 50x overstatement.
    `price()` must have no such path."""
    with pytest.raises(UnknownModelError):
        price("azure:definitely-not-a-real-deployment-v99",
              tokens_in=1_000_000, tokens_out=1_000_000)


def test_price_raises_on_unnamespaced_id() -> None:
    """Bare names must not match by luck — ids are namespaced on purpose."""
    with pytest.raises(UnknownModelError):
        price("gpt-4.1-mini", tokens_in=1000, tokens_out=1000)


def test_price_raises_on_deliberately_unpriced_model() -> None:
    """An acknowledged-but-unpriced model still raises; it does not get a
    borrowed rate from a same-family model.

    Bake-off 2026-08-06: gpt-5.4 now HAS a published rate (2.50/15.00, with
    the same >272K tier rule as gpt-5.5), so the original reason — "no
    verified list price, and gpt-5.4-nano is not a proxy" — is no longer the
    truth. It was not promoted to `models:` in that pass because doing so
    flips `high`-tier runs from null to a number and four tests across three
    concurrently-edited files assert the opposite. The acknowledgement was
    rewritten to say exactly that, so this test now asserts the honest
    property: whatever the reason says, it must disclose that a verified rate
    exists rather than continue to claim none does."""
    with pytest.raises(UnpricedModelError) as exc:
        price("azure:gpt-5.4", tokens_in=1000, tokens_out=1000)
    reason = exc.value.reason
    assert "STALE ACKNOWLEDGEMENT" in reason, (
        "gpt-5.4's unpriced reason must disclose that a verified rate now "
        "exists; a stale 'we could not find a price' is itself a false claim"
    )
    entry = rate_book().unpriced["azure:gpt-5.4"]
    assert entry.get("verified_rate_available_since"), (
        "promote it to `models:` or record when the rate became available"
    )
    assert isinstance(exc.value, PricingError)


def test_no_fallback_rate_literal_survives_in_the_loop() -> None:
    """Structural guard: the old fallback constants must stay deleted.

    A future edit that reintroduces `_RATES_PER_M_TOKENS` or `_estimate_cost`
    in the agent loop would resurrect the exact bug class Stage 0 removed."""
    from customgpt_indexer.agent import loop as loop_module

    assert not hasattr(loop_module, "_RATES_PER_M_TOKENS")
    assert not hasattr(loop_module, "_estimate_cost")


def test_batch_rate_is_never_guessed_from_standard_rate() -> None:
    """gpt-5.5 publishes no batch rate; asking for one must raise, not
    apply a 50%-off assumption."""
    with pytest.raises(UnknownModelError):
        price("azure:gpt-5.5", tokens_in=1000, tokens_out=1000, batch=True)


# ---------- gpt-5.5 context-tier boundary (defect 1) ----------

_GPT55_BOUNDARY = 272_000


@pytest.mark.parametrize("tokens_in,expected_in_rate,expected_out_rate", [
    (1,                       5.00, 30.00),
    (_GPT55_BOUNDARY - 1,     5.00, 30.00),
    (_GPT55_BOUNDARY,         5.00, 30.00),   # <= 272000 is the SHORT tier
    (_GPT55_BOUNDARY + 1,    10.00, 45.00),   # > 272000 flips to LONG
    (1_000_000,              10.00, 45.00),
])
def test_gpt55_context_tier_boundary(
    tokens_in: int, expected_in_rate: float, expected_out_rate: float,
) -> None:
    """Both sides of the 272,000-token boundary, including the boundary itself.

    The boundary is inclusive-low: exactly 272,000 input tokens is still the
    $5/$30 tier. An off-by-one here silently doubles input cost on the
    shipped-default compose model."""
    tokens_out = 1_000
    result = price("azure:gpt-5.5", tokens_in=tokens_in, tokens_out=tokens_out)
    expected = (tokens_in * expected_in_rate + tokens_out * expected_out_rate) / 1e6
    assert result.cost_usd == pytest.approx(expected, rel=1e-9)
    assert "context_tier" in result.rate_source


def test_gpt55_crossing_the_boundary_costs_strictly_more() -> None:
    """Monotonicity across the tier flip — one more input token must never
    make a call cheaper."""
    lo = price("azure:gpt-5.5", tokens_in=_GPT55_BOUNDARY, tokens_out=0).cost_usd
    hi = price("azure:gpt-5.5", tokens_in=_GPT55_BOUNDARY + 1, tokens_out=0).cost_usd
    assert hi > lo


def test_gpt55_is_not_the_old_placeholder() -> None:
    """Regression lock on defect 1.

    The old dict priced gpt-5.5 at $1.50/$12.00 — a 3.33x input and 2.5x
    output understatement on the SHIPPED DEFAULT tier (DEFAULT_COST_TIER=xhigh
    -> compose=gpt-5.5). Measured inside the short-context tier, which is
    where essentially every document in this benchmark lands."""
    n = 200_000  # comfortably inside the <=272,000 short-context tier
    got = price("azure:gpt-5.5", tokens_in=n, tokens_out=n).cost_usd
    old_placeholder = n * (1.50 + 12.00) / 1e6
    assert got == pytest.approx(n * (5.00 + 30.00) / 1e6)
    assert got > old_placeholder * 2.5


def test_gpt5_nano_is_not_the_old_fallback() -> None:
    """Regression lock on defect 2, which pointed the OTHER way.

    gpt-5-nano had no row and fell through to $2.50/$10.00 — a 50x input /
    25x output OVERstatement. Errors did not all point the same direction,
    which is why 'the fallback errs conservative' was never a defence."""
    got = price("azure:gpt-5-nano", tokens_in=1_000_000, tokens_out=1_000_000).cost_usd
    assert got == pytest.approx(0.05 + 0.40)
    assert got < (2.50 + 10.00) / 20


# ---------- Cached tokens ----------


def test_cached_tokens_use_the_published_cached_rate() -> None:
    """cached_tokens are a SUBSET of tokens_in and bill at `cached_in`."""
    result = price(
        "azure:gpt-4.1-mini", tokens_in=1_000_000, tokens_out=0, cached_tokens=400_000,
    )
    expected = (600_000 * 0.40 + 400_000 * 0.10) / 1e6
    assert result.cost_usd == pytest.approx(expected)
    assert "cached@published-cached-rate" in result.rate_source


def test_cached_tokens_without_a_published_rate_overcharge_visibly() -> None:
    """A row with no `cached_in` charges cached tokens at the FULL input rate
    and stamps the decision into rate_source — a visible over-estimate, never
    a silent discount we cannot substantiate.

    Bake-off 2026-08-06: this test used to assert the behaviour on
    `azure:gpt-5.5`, on the belief that OpenAI published no cached rate for
    the context-tiered SKUs. That belief was WRONG (it publishes $0.50 short /
    $1.00 long), so gpt-5.5 now has one and this test moved to
    gemini-2.5-flash-lite — where `cached_in` is omitted DELIBERATELY, because
    Gemini's discount requires explicit context caching and carries an hourly
    storage leg the ledger cannot express. See the block comment on those rows.
    """
    result = price(
        "gemini:gemini-2.5-flash-lite",
        tokens_in=1_000, tokens_out=0, cached_tokens=1_000,
    )
    assert result.cost_usd == pytest.approx(1_000 * 0.10 / 1e6)
    assert "no-published-cached-rate" in result.rate_source


def test_gpt55_cached_tokens_bill_at_the_published_tier_cached_rate() -> None:
    """Regression lock on the correction above.

    While gpt-5.5's `context_tiers` carried no `cached_in`, every cache hit on
    the SHIPPED DEFAULT compose model was charged at $5.00/MTok instead of
    $0.50 — a silent 10x over-charge, pointing the opposite way to defect 1's
    understatement. Both tiers must now use their own published cached rate."""
    short = price("azure:gpt-5.5", tokens_in=1_000, tokens_out=0, cached_tokens=1_000)
    assert short.cost_usd == pytest.approx(1_000 * 0.50 / 1e6)
    assert "cached@published-cached-rate" in short.rate_source

    n = _GPT55_BOUNDARY + 1
    long = price("azure:gpt-5.5", tokens_in=n, tokens_out=0, cached_tokens=n)
    assert long.cost_usd == pytest.approx(n * 1.00 / 1e6)


def test_cached_tokens_cannot_exceed_input_tokens() -> None:
    with pytest.raises(ValueError):
        price("azure:gpt-4.1-mini", tokens_in=10, tokens_out=0, cached_tokens=11)


def test_zero_tokens_cost_zero() -> None:
    assert price("azure:gpt-4.1-mini", tokens_in=0, tokens_out=0).cost_usd == 0.0


def test_rate_source_names_its_origin_and_verification_date() -> None:
    """Every priced call carries provenance, so a scorecard reader can tell
    which book (and which revision of it) produced the number."""
    src = price("azure:gpt-4.1-mini", tokens_in=10, tokens_out=10).rate_source
    assert "model_rates.yaml" in src
    assert "verified=" in src
    assert "azure:gpt-4.1-mini" in src


# ---------- Ledger entries ----------


def test_build_ledger_entry_degrades_to_unpriced_without_inventing_a_number() -> None:
    """The production escape hatch. An unpriced model must yield
    cost_usd=None + cost_confidence='unpriced' — never a plausible number."""
    entry = build_ledger_entry(
        step="compose", provider="azure", model="gpt-5.4",
        tokens_in=10_000, tokens_out=2_000,
    )
    assert entry.cost_usd is None
    assert entry.cost_confidence == "unpriced"
    assert entry.unpriced_reason
    assert entry.rate_source is None


# =====================================================================
# D1 — an unpriced call must NOT be summable as zero
# =====================================================================
#
# Reviewer probe that produced this section: the `high` cost tier composes
# with `gpt-5.4`, which the price book deliberately leaves unpriced. A
# representative high-tier document reported `cost_usd = 0.00552` — extract +
# classify only, with the DOMINANT call (~11k in / 4.5k out) contributing
# exactly zero. Before the price-book rewrite gpt-5.4 had a wrong-but-nonzero
# placeholder; a confident-looking zero is strictly worse, because only the
# nonzero number invites the question "is that right?".
#
# The mechanism chosen is None-propagation, for three reasons:
#   1. It cannot be summed, formatted, or compared by accident. `sum()` and
#      `%.4f` raise TypeError, which is the loudest possible non-crash-loop
#      signal and lands at the exact line that was about to publish a lie.
#   2. It survives serialization as JSON `null`, so a scorecard, a Redis
#      payload and a dashboard all inherit the hole rather than a zero.
#   3. It does not depend on any consumer reading a flag. `unpriced_calls`,
#      `cost_confidence` and `warnings` are all still there and still better
#      to read — but a consumer that ignores every one of them still cannot
#      print a wrong number, because there is no number to print.
#
# The rejected alternatives, for the record: keeping a float and trusting
# `unpriced_calls` (that is the defect); a hard raise at call time (destroys
# the QUALITY measurement over a pricing gap, and pressures the next engineer
# into inventing a rate row to get the run to finish — the original sin);
# NaN (propagates through sums but silently answers False to every comparison,
# which would re-break the budget gate this same change fixes in D5).


def test_ledger_total_is_none_when_any_call_is_unpriced() -> None:
    """THE D1 ASSERTION. A ledger containing an unpriceable call has no total.

    Note the arithmetic being refused: the priced subtotal here is $0.40 and
    the unpriced call is a 1M-in/1M-out compose. Reporting $0.40 would be a
    confident number that omits the largest call in the run."""
    priced = build_ledger_entry(
        step="extract", provider="azure", model="gpt-4.1-mini",
        tokens_in=1_000_000, tokens_out=0,
    )
    unpriced = build_ledger_entry(
        step="compose", provider="azure", model="gpt-5.4",
        tokens_in=1_000_000, tokens_out=1_000_000,
    )
    assert ledger_cost_usd([priced, unpriced]) is None
    # the partial information is NOT lost — it is just not called a total
    assert ledger_priced_subtotal_usd([priced, unpriced]) == pytest.approx(0.40)
    # a fully-priced ledger still returns a real number
    assert ledger_cost_usd([priced]) == pytest.approx(0.40)


def test_unpriced_total_cannot_be_summed_or_formatted_by_accident() -> None:
    """The mechanism, not just the value: naive downstream arithmetic must
    raise rather than silently treat the hole as zero."""
    entries = [
        build_ledger_entry(step="extract", provider="azure", model="gpt-4.1-mini",
                           tokens_in=1_000, tokens_out=100),
        build_ledger_entry(step="compose", provider="azure", model="gpt-5.4",
                           tokens_in=11_000, tokens_out=4_500),
    ]
    total = ledger_cost_usd(entries)
    with pytest.raises(TypeError):
        _ = total + 1.0  # type: ignore[operator]
    with pytest.raises(TypeError):
        _ = f"{total:.4f}"  # type: ignore[str-format]
    # ...and the human-facing renderer says UNKNOWN instead of a number
    assert "UNKNOWN" in format_cost_usd(total, unpriced_calls=1)
    assert format_cost_usd(0.00552) == "$0.0055"


def test_generation_stats_refuses_a_total_alongside_unpriced_calls() -> None:
    """The flag and the value can never disagree, ledger or no ledger.

    This is what makes `cost_usd: float` self-certifying: if it is a number,
    every call in the run was priced from a verified rate row."""
    with pytest.raises(ValueError, match=r"has NO total"):
        GenerationStats(
            started_at="2026-08-04T00:00:00Z",  # type: ignore[arg-type]
            finished_at="2026-08-04T00:01:00Z",  # type: ignore[arg-type]
            models_used=["gpt-5.4"],
            tokens_in=11_000, tokens_out=4_500,
            cost_usd=0.00552,          # the reviewer's number
            unpriced_calls=1,          # ...with the hole declared
        )


def test_generation_stats_refuses_a_none_total_with_nothing_to_blame() -> None:
    """The other direction: an unknown total must name an unpriceable call,
    so `None` can never become a lazy way to avoid reporting a real cost."""
    with pytest.raises(ValueError, match="must name at least one"):
        GenerationStats(
            started_at="2026-08-04T00:00:00Z",  # type: ignore[arg-type]
            finished_at="2026-08-04T00:01:00Z",  # type: ignore[arg-type]
            models_used=["gpt-4.1-mini"],
            tokens_in=10, tokens_out=10,
            cost_usd=None,
            unpriced_calls=0,
        )


def test_generation_stats_from_a_mixed_ledger_reports_null_plus_lower_bound() -> None:
    """End-to-end shape of an unpriced run: null total, honest lower bound,
    counted holes — and JSON that carries the hole rather than a zero."""
    entries = [
        skipped_ledger_entry(step="survey", reason="deterministic"),
        build_ledger_entry(step="extract", provider="azure", model="gpt-4.1-mini",
                           tokens_in=11_000, tokens_out=900),
        build_ledger_entry(step="compose", provider="azure", model="gpt-5.4",
                           tokens_in=11_000, tokens_out=4_500),
    ]
    stats = GenerationStats(
        started_at="2026-08-04T00:00:00Z",  # type: ignore[arg-type]
        finished_at="2026-08-04T00:01:00Z",  # type: ignore[arg-type]
        models_used=["gpt-4.1-mini", "gpt-5.4"],
        tokens_in=22_000, tokens_out=5_400,
        cost_usd=None, billable_cost_usd=None,
        ledger=entries, unpriced_calls=1,
    )
    assert stats.cost_usd is None
    assert stats.cost_lower_bound_usd == pytest.approx(
        ledger_priced_subtotal_usd(entries)
    )
    assert stats.cost_lower_bound_usd > 0.0
    dumped = stats.model_dump(mode="json")
    assert dumped["cost_usd"] is None
    assert dumped["unpriced_calls"] == 1


def test_unaccounted_entry_poisons_the_total_like_a_missing_rate_does() -> None:
    """A call whose usage we never saw is UNKNOWN, not free — the D3 shape."""
    entries = [
        build_ledger_entry(step="extract", provider="azure", model="gpt-4.1-mini",
                           tokens_in=1_000, tokens_out=100),
        unaccounted_ledger_entry(step="classify", reason="no usage reported"),
    ]
    assert ledger_cost_usd(entries) is None
    assert ledger_priced_subtotal_usd(entries) > 0.0


# =====================================================================
# The 3-call pipeline (defect 4)
# =====================================================================


def _long_request() -> GenerateRequest:
    """A document long enough to clear `tiny_doc_inline_threshold`, so the
    Compose call actually happens and the run really is 3 LLM calls."""
    body = "\n\n".join(
        f"## Section {i}\n\n" + ("Acme Corp reported steady operating results. " * 20)
        for i in range(12)
    )
    return GenerateRequest(
        document_id="01HXLEDGER000000000000",
        project_id=1,
        page_id=1,
        source=SourceDescriptor(
            type="md", filename="ledger.md", mimetype="text/markdown",
            bytes=len(body), sha256="0" * 64,
        ),
        full_text=f"# Quarterly Operating Review\n\n{body}\n",
        extraction_metadata=ExtractionMetadata(tool="raw-md"),
    )


def _extract_payload() -> dict:
    return {
        "title": "Quarterly Operating Review",
        "language": "en",
        "abstract": "abstract",
        "summary_short": "short",
        "summary_long": "long",
        "document_type": "report",
        "domain": "finance",
        "topics": ["ops"],
        "keywords": ["ops"],
        "entities": [],
        "audience": "executive",
        "intent": "inform",
        "quality_tier": "high",
        "completeness": 1.0,
        "reasoning_complexity": "moderate",
        "do_not_chunk": False,
        "freshness_horizon": "evergreen",
        "read_priority": 0.5,
        "access_level": "internal",
        "noise_signals": [],
        "safety_flags": [],
    }


@pytest.mark.asyncio
async def test_three_call_run_produces_three_priced_ledger_entries() -> None:
    """The headline Stage 0 assertion.

    The pipeline makes THREE LLM calls per document — extract, compose, AND
    the independent classify pass. The classify call previously contributed
    nothing to tokens_in / tokens_out / cost_usd, so every per-document cost
    this repo published described a 2-call pipeline that does not exist.

    Here all three are stubbed with known token counts; the test asserts that
    exactly three PRICED entries appear, that classify is one of them, and
    that their sum IS `GenerationStats.cost_usd`.
    """
    from customgpt_indexer.agent import classify as classify_module
    from customgpt_indexer.agent import loop as loop_module

    classify_entry = build_ledger_entry(
        step="classify", provider="azure", model="gpt-4.1-mini",
        tokens_in=400, tokens_out=30, duration_ms=7,
    )
    outcome = classify_module.ClassifyOutcome(
        hit=("report", "title indicates a financial report"), entry=classify_entry,
    )

    with (
        patch.object(
            loop_module, "_call_extract",
            new=AsyncMock(return_value=(
                _extract_payload(),
                {"tokens_in": 12_000, "tokens_out": 900, "duration_ms": 11,
                 "input_chars_seen": 4321, "input_tokens_dropped": 0},
            )),
        ),
        patch.object(
            loop_module, "_call_compose",
            new=AsyncMock(return_value=(
                "---\ndocument_id: x\n---\n# H\n\n## TL;DR\nshort\n",
                {"tokens_in": 13_000, "tokens_out": 2_500, "duration_ms": 42,
                 "input_chars_seen": 4321, "input_tokens_dropped": 0},
                "gpt-5.5-2026-04-24",
            )),
        ),
        patch.object(
            loop_module, "classify_via_separate_pass",
            new=AsyncMock(return_value=outcome),
        ),
    ):
        result = await loop_module.run_loop(_long_request())

    gen = result.generation
    llm_entries = [e for e in gen.ledger if e.cost_confidence == "priced"]

    assert len(llm_entries) == 3, (
        "expected exactly 3 priced LLM calls (extract, compose, classify); got "
        f"{[(e.step, e.model) for e in llm_entries]}"
    )
    assert {e.step for e in llm_entries} == {"extract", "compose", "classify"}

    # classify is present BY CONSTRUCTION, not by remembering to add it
    (classify_row,) = [e for e in llm_entries if e.step == "classify"]
    assert classify_row.tokens_in == 400
    assert classify_row.cost_usd is not None and classify_row.cost_usd > 0

    # cost_usd IS the ledger sum, not a re-derivation
    assert gen.cost_usd == pytest.approx(sum(e.cost_usd or 0.0 for e in llm_entries))
    assert gen.cost_usd == pytest.approx(ledger_cost_usd(gen.ledger))
    assert gen.billable_cost_usd == gen.cost_usd
    assert gen.unpriced_calls == 0

    # tokens are ledger-derived too, so classify's tokens are counted
    assert gen.tokens_in == 12_000 + 13_000 + 400
    assert gen.tokens_out == 900 + 2_500 + 30

    # deterministic steps are asserted, not merely absent
    assert {e.step for e in gen.ledger if e.cost_confidence == "not_billable"} == {
        "survey", "relate",
    }

    # GenerateResult exposes the ledger; DocumentMetadata must NOT carry it
    assert result.ledger is gen.ledger
    assert "cost_usd" not in result.metadata.model_dump()


@pytest.mark.asyncio
async def test_classify_omission_is_visible_not_silent() -> None:
    """When the classify call fails, its cost is 0 because it did not happen —
    and the ledger says so by containing no classify row at all. The old code
    was indistinguishable from this case even when the call DID happen."""
    from customgpt_indexer.agent import loop as loop_module

    with (
        patch.object(
            loop_module, "_call_extract",
            new=AsyncMock(return_value=(
                _extract_payload(), {"tokens_in": 500, "tokens_out": 50},
            )),
        ),
        patch.object(
            loop_module, "_call_compose",
            new=AsyncMock(return_value=(
                "---\ndocument_id: x\n---\n# H\n\n## TL;DR\nshort\n",
                {"tokens_in": 600, "tokens_out": 100},
                "gpt-5.5",
            )),
        ),
        patch.object(
            loop_module, "classify_via_separate_pass", new=AsyncMock(return_value=None),
        ),
    ):
        result = await loop_module.run_loop(_long_request())

    assert not [e for e in result.ledger if e.step == "classify"]
    assert result.generation.cost_usd == pytest.approx(
        ledger_cost_usd(result.generation.ledger)
    )


def test_generation_stats_rejects_a_cost_that_disagrees_with_its_ledger() -> None:
    """The structural invariant. If someone makes an LLM call outside
    `build_ledger_entry` and hand-adds its cost to the total, this fails."""
    from customgpt_indexer.models import GenerationStats

    entry = build_ledger_entry(
        step="extract", provider="azure", model="gpt-4.1-mini",
        tokens_in=1_000_000, tokens_out=0,
    )
    with pytest.raises(ValueError, match="does not equal the ledger sum"):
        GenerationStats(
            started_at="2026-08-04T00:00:00Z",  # type: ignore[arg-type]
            finished_at="2026-08-04T00:01:00Z",  # type: ignore[arg-type]
            models_used=["gpt-4.1-mini"],
            tokens_in=1_000_000, tokens_out=0,
            cost_usd=0.99,  # a number nobody can point at a call for
            ledger=[entry],
        )


# =====================================================================
# D3 — a classification whose cost we cannot see is UNKNOWN, not free
# =====================================================================


@pytest.mark.asyncio
async def test_legacy_classify_tuple_is_recorded_as_unaccounted_not_dropped() -> None:
    """The fix's own defect, closed.

    `_normalize_classify_result` accepted the legacy bare `(doctype, reason)`
    tuple and returned `entry=None`: the caller USED the classification while
    its cost silently vanished — which is verbatim the defect the ledger was
    built to eliminate, re-created inside the ledger. A tuple carries no token
    usage, so the honest answer is UNKNOWN, and unknown poisons the total."""
    from customgpt_indexer.agent import loop as loop_module

    with (
        patch.object(
            loop_module, "_call_extract",
            new=AsyncMock(return_value=(
                _extract_payload(), {"tokens_in": 12_000, "tokens_out": 900},
            )),
        ),
        patch.object(
            loop_module, "_call_compose",
            new=AsyncMock(return_value=(
                "---\ndocument_id: x\n---\n# H\n\n## TL;DR\nshort\n",
                {"tokens_in": 13_000, "tokens_out": 2_500},
                "gpt-5.5-2026-04-24",
            )),
        ),
        patch.object(
            loop_module, "classify_via_separate_pass",
            new=AsyncMock(return_value=("contract", "legacy shape")),
        ),
    ):
        result = await loop_module.run_loop(_long_request())

    gen = result.generation
    (classify_row,) = [e for e in gen.ledger if e.step == "classify"]
    assert classify_row.cost_confidence == "unpriced"
    assert classify_row.cost_usd is None
    assert "legacy" in (classify_row.unpriced_reason or "")
    # ...and the document therefore has NO total, only a lower bound
    assert gen.cost_usd is None
    assert gen.unpriced_calls == 1
    assert gen.cost_lower_bound_usd is not None and gen.cost_lower_bound_usd > 0
    assert any("cost_usd is NULL" in w for w in gen.warnings)


@pytest.mark.asyncio
async def test_unrecognized_classify_shape_is_also_unaccounted() -> None:
    """An unrecognized return shape means a call MAY have been billed. The
    classification is discarded (we cannot read it) but the unknown cost is
    still recorded, because discarding it would be indistinguishable from the
    call never happening."""
    from customgpt_indexer.agent import loop as loop_module

    with (
        patch.object(
            loop_module, "_call_extract",
            new=AsyncMock(return_value=(
                _extract_payload(), {"tokens_in": 500, "tokens_out": 50},
            )),
        ),
        patch.object(
            loop_module, "_call_compose",
            new=AsyncMock(return_value=(
                "---\ndocument_id: x\n---\n# H\n\n## TL;DR\nshort\n",
                {"tokens_in": 600, "tokens_out": 100}, "gpt-5.5",
            )),
        ),
        patch.object(
            loop_module, "classify_via_separate_pass",
            new=AsyncMock(return_value={"document_type": "contract"}),  # dict, not Outcome
        ),
    ):
        result = await loop_module.run_loop(_long_request())

    (classify_row,) = [e for e in result.ledger if e.step == "classify"]
    assert classify_row.cost_confidence == "unpriced"
    assert result.generation.cost_usd is None


# =====================================================================
# D5 — the per-task budget gate must not be disabled by an unknown cost
#
# CN1 UPDATE (2026-08-10). Both tests below used to end by inspecting the
# `GenerateResult` a budget abort returned. There is no longer a result to
# inspect: the abort builds frontmatter plus the single heading
# `# (compose aborted: budget cap)` and nothing else, and
# `loop.assert_artifact_nonempty` now REFUSES to return that as a successful
# generation. This is the correct reading of a budget abort — Compose never
# ran (its ledger row is `skipped`, its usage is 0 in / 0 out), so there is no
# model-produced content in the artefact at all, and shipping it would index a
# document whose body is a heading this process wrote itself.
#
# So the tests below assert the raise. What they must NOT do is lose the
# budget-gate facts they were built to protect, because those facts are the
# whole of D5. Every one of them is still asserted; they are read off the
# partial ledger that `run_loop` attaches to the exception (the B5 channel)
# instead of off a result:
#
#     result.generation.ledger          -> partial_ledger_of(exc)
#     result.generation.cost_usd        -> ledger_cost_usd(entries)
#     noise_signals / gen.warnings      -> the compose row's `model` string,
#                                          which carries the gate's verbatim
#                                          reason, including which of the two
#                                          reasons it was
#
# That last substitution is the one to check rather than trust: the D5 point
# is that "measured and too expensive" and "could not measure" must never
# render identically, so each test below asserts BOTH that its own reason is
# present AND that the other one is absent.
# =====================================================================


@pytest.mark.asyncio
async def test_budget_gate_fails_closed_when_extract_cost_is_unknown() -> None:
    """`extract_cost_so_far = extract_entry.cost_usd or 0.0` silently turned
    an unmeasurable spend into a passing one, disabling the wallet gate for
    exactly the models whose spend nobody can bound.

    A gate that cannot measure has not passed; it has failed to run. So an
    unpriced extract now aborts Compose, and says which of the two reasons it
    aborted for — 'measured and too expensive' and 'could not measure' are
    different facts and must not render identically.

    The abort is now also a FAILURE, not a degraded success: see the header
    above."""
    from customgpt_indexer.agent import loop as loop_module
    from customgpt_indexer.models import ledger_cost_usd

    with (
        patch.object(
            loop_module, "_resolve_deployments",
            return_value=("gpt-5.4", "gpt-5.5"),  # gpt-5.4 == deliberately unpriced
        ),
        patch.object(
            loop_module, "_call_extract",
            new=AsyncMock(return_value=(
                _extract_payload(), {"tokens_in": 11_000, "tokens_out": 900},
            )),
        ),
        patch.object(
            loop_module, "_call_compose",
            new=AsyncMock(side_effect=AssertionError(
                "Compose ran despite an unmeasurable extract spend — the budget "
                "gate was silently disabled"
            )),
        ),
        patch.object(
            loop_module, "classify_via_separate_pass", new=AsyncMock(return_value=None),
        ),
        pytest.raises(loop_module.EmptyArtifactError) as caught,
    ):
        await loop_module.run_loop(_long_request())

    exc = caught.value
    # The abort is attributed to the budget gate, not to a model that returned
    # nothing — the two produce the same empty body and must not be confused.
    assert exc.compose_path == "(skipped: budget)"

    # B5: the spend travels WITH the failure. 11,000 extract tokens were
    # really billed; a failure that reports them as zero is the mirror of a
    # success that reports the emptiness as content.
    assert loop_module.has_partial_ledger(exc)
    ledger = loop_module.partial_ledger_of(exc)
    assert exc.tokens_out == 900

    (compose_row,) = [e for e in ledger if e.step == "compose"]
    assert compose_row.cost_confidence == "not_billable"
    # Was `"budget_gate_unmeasurable" in metadata.noise_signals` and
    # `in gen.warnings`: this is the same fact on the surviving channel.
    assert "UNPRICED" in compose_row.model
    assert "fails CLOSED" in compose_row.model
    # ...and NOT the other reason. D5 is precisely that these differ.
    assert "exceeds 60% of budget" not in compose_row.model
    # An unmeasurable leg makes the total unknown, never zero.
    assert ledger_cost_usd(ledger) is None


@pytest.mark.asyncio
async def test_budget_gate_still_fires_on_a_measured_overspend() -> None:
    """The original G3 behaviour is intact: a priced extract that burns >60%
    of the per-task budget still aborts Compose.

    Guards the other half of D5 against over-correction. A MEASURED overspend
    must keep reporting a real number: if this test could pass with a null
    total it would no longer distinguish 'too expensive' from 'unmeasurable',
    which is the distinction D5 exists to preserve."""
    from customgpt_indexer.agent import loop as loop_module
    from customgpt_indexer.models import ledger_cost_usd
    from customgpt_indexer.settings import settings as live_settings

    with (
        patch.object(live_settings, "per_task_budget_usd", 0.001),
        patch.object(
            loop_module, "_call_extract",
            new=AsyncMock(return_value=(
                _extract_payload(),
                {"tokens_in": 1_000_000, "tokens_out": 0},  # $0.40 on gpt-4.1-mini
            )),
        ),
        patch.object(
            loop_module, "_call_compose",
            new=AsyncMock(side_effect=AssertionError("Compose ran over budget")),
        ),
        patch.object(
            loop_module, "classify_via_separate_pass", new=AsyncMock(return_value=None),
        ),
        pytest.raises(loop_module.EmptyArtifactError) as caught,
    ):
        await loop_module.run_loop(_long_request())

    exc = caught.value
    assert exc.compose_path == "(skipped: budget)"

    ledger = loop_module.partial_ledger_of(exc)
    (compose_row,) = [e for e in ledger if e.step == "compose"]
    assert compose_row.cost_confidence == "not_billable"
    # Was `"budget_aborted" in noise_signals` / `"budget_gate_unmeasurable"
    # not in noise_signals`.
    assert "exceeds 60% of budget" in compose_row.model
    assert "UNPRICED" not in compose_row.model

    # Measured, therefore quotable — as a real float, on the exception too.
    assert ledger_cost_usd(ledger) == pytest.approx(0.40)
    assert exc.cost_lower_bound_usd == pytest.approx(0.40)


@pytest.mark.asyncio
async def test_priced_run_still_reports_a_real_total() -> None:
    """Guard against over-correction: a fully-priced run must still produce a
    plain float, or the None-propagation would just be a different lie."""
    from customgpt_indexer.agent import loop as loop_module

    with (
        patch.object(
            loop_module, "_call_extract",
            new=AsyncMock(return_value=(
                _extract_payload(), {"tokens_in": 12_000, "tokens_out": 900},
            )),
        ),
        patch.object(
            loop_module, "_call_compose",
            new=AsyncMock(return_value=(
                "---\ndocument_id: x\n---\n# H\n\n## TL;DR\nshort\n",
                {"tokens_in": 13_000, "tokens_out": 2_500}, "gpt-5.5",
            )),
        ),
        patch.object(
            loop_module, "classify_via_separate_pass", new=AsyncMock(return_value=None),
        ),
    ):
        result = await loop_module.run_loop(_long_request())

    gen = result.generation
    assert isinstance(gen.cost_usd, float) and gen.cost_usd > 0
    assert gen.cost_usd == gen.cost_lower_bound_usd
    assert gen.unpriced_calls == 0
    assert gen.warnings == []


# =====================================================================
# Part 3 — the bake-off (added 2026-08-06)
#
# We are choosing the production model for the per-document init.md
# generator. That decision is made from two artefacts: `config/arms.yaml`
# (what ran) and `model_rates.yaml` (what it cost). These tests exist so that
# neither artefact can quietly stop describing reality:
#
#   * every model an arm names must be priced — an arm whose cost column is
#     null is comparable to nothing, so it must fail in CI, not at 3am;
#   * an arm's `cost_tier` must map to the arm's OWN models, because two
#     sources of truth for "which models did a1 run" is one too many;
#   * a model with a shutdown date must carry it, so a retiring model cannot
#     win a bake-off and be discovered in October;
#   * the 272,000-token price boundary is exercised on BOTH sides for every
#     context-tiered model, not just the one that had defect 1;
#   * `--arm` cannot resolve to the .env defaults under someone else's label.
# =====================================================================

import yaml as _yaml  # noqa: E402

from customgpt_indexer.bench import cli as _bench_cli  # noqa: E402

_LONG_CONTEXT_BOUNDARY = 272_000


def _arms() -> dict:
    arms, _path = _bench_cli.load_arms()
    return arms


def _arm_model_ids() -> set[str]:
    out: set[str] = set()
    for spec in _arms().values():
        if isinstance(spec, dict):
            out.update(str(spec[r]) for r in ("extract", "compose") if spec.get(r))
    return out


# ---------- arms.yaml is real, and says what it means ----------


def test_arms_config_exists_and_is_findable_from_the_container() -> None:
    """`config/` is mounted into `dev`, `api` and `worker`. If that mount is
    ever dropped the arms file becomes inert exactly the way the price book
    once did, so assert we can actually reach it from where tests run."""
    path = _bench_cli.find_arms_config()
    assert path is not None and path.is_file(), (
        "config/arms.yaml not reachable; looked in "
        f"{[str(p) for p in _bench_cli._config_dir_candidates()]}"
    )


def test_every_arm_declares_its_own_id_models_and_mode() -> None:
    """An arm that does not name its models cannot be shown to have run them.
    The `id` field duplicating the key is deliberate: the key is what the CLI
    matches, the field is what a human reads in a diff, and they must agree."""
    arms, path = _bench_cli.load_arms()
    supported = set(
        (_yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get(
            "supported_modes", ["two_pass"]
        )
    )
    for arm_id, spec in arms.items():
        assert isinstance(spec, dict), f"{arm_id}: arms must be mappings"
        assert spec.get("id") == arm_id, f"{arm_id}: id field disagrees with its key"
        for role in ("extract", "compose"):
            model = spec.get(role)
            assert isinstance(model, str) and ":" in model, (
                f"{arm_id}: {role} must be a namespaced '<provider>:<model>' id, "
                f"got {model!r}"
            )
        assert spec.get("mode") in supported, (
            f"{arm_id}: mode {spec.get('mode')!r} not in supported_modes {supported}"
        )
        assert str(spec.get("notes", "")).strip(), f"{arm_id}: no notes"


def test_the_seeded_bake_off_arms_are_all_present() -> None:
    """Lock the field. Silently dropping an arm changes the answer to "which
    model should we ship" without changing anything a reader would notice."""
    expected = {
        "a0-gpt41mini-gpt41", "a1-shipped-xhigh", "a2-4o-mini", "a3-5nano",
        "a4-41nano", "a5-luna", "a6-54nano", "a7-gemini25fl", "a8-gemini31fl",
    }
    assert expected <= set(_arms()), f"missing arms: {sorted(expected - set(_arms()))}"


# ---------- (c) every model in arms.yaml has a rate row ----------


def test_every_arm_model_has_a_rate_row() -> None:
    """THE gate this whole file exists for, applied to the bake-off.

    `price()` raises on a missing row, so an arm naming an unpriced model
    produces a scorecard whose cost column is null — which cannot be compared
    against a priced arm, which means the bake-off cannot conclude anything.
    Catch it in CI, not after paying for the run."""
    book = rate_book()
    missing = sorted(m for m in _arm_model_ids() if m not in book.models)
    assert not missing, (
        f"config/arms.yaml names model(s) with no rate row: {missing}. Add a "
        "verified row to src/customgpt_indexer/model_rates.yaml (source_url + "
        "verified_on). Do NOT add a fallback rate, and do NOT settle for an "
        "`unpriced:` acknowledgement — a bake-off arm must be priceable."
    )


def test_no_arm_model_is_merely_acknowledged_as_unpriced() -> None:
    """`unpriced:` is an honest answer for a model nobody is benchmarking. It
    is NOT an acceptable state for an arm: the arm would run, cost real money,
    and report `cost_usd: null` against rivals that report a number."""
    book = rate_book()
    acknowledged = sorted(m for m in _arm_model_ids() if m in book.unpriced)
    assert not acknowledged, (
        f"arm model(s) are in the price book's `unpriced:` section: {acknowledged}"
    )


def test_arm_models_are_priceable_end_to_end() -> None:
    """Belt and braces: don't just look the row up, actually price a call
    through `price()` for every arm model, both sides of 272,000 tokens. A row
    that exists but is malformed (missing `out`, a tier table with no
    open-ended top tier) would pass the lookup test and fail here."""
    for model_id in sorted(_arm_model_ids()):
        for tokens_in in (1_000, _LONG_CONTEXT_BOUNDARY + 1):
            result = price(model_id, tokens_in=tokens_in, tokens_out=1_000)
            assert result.cost_usd > 0, f"{model_id} priced a real call at 0"


# ---------- (c) verified_on freshness, including the file header ----------


def test_price_book_header_verified_on_is_fresh() -> None:
    """Rows are checked individually elsewhere; the file-level `verified_on`
    is what a reader sees first, so it must not be the stale one."""
    text = packaged_rate_book_path().read_text(encoding="utf-8")
    header = _yaml.safe_load(text) or {}
    age = (_dt.date.today() - _dt.date.fromisoformat(str(header["verified_on"]))).days
    assert 0 <= age <= _MAX_RATE_AGE_DAYS, (
        f"model_rates.yaml header verified_on is {age} days old "
        f"(max {_MAX_RATE_AGE_DAYS})"
    )


def test_every_arm_model_rate_was_verified_recently() -> None:
    """Same 180-day rule as every other row, asserted specifically for the
    models the bake-off's conclusion will rest on."""
    book = rate_book()
    today = _dt.date.today()
    for model_id in sorted(_arm_model_ids()):
        row = book.models[model_id]
        age = (today - _dt.date.fromisoformat(str(row["verified_on"]))).days
        assert 0 <= age <= _MAX_RATE_AGE_DAYS, (
            f"{model_id}: verified {age} days ago; re-check {row.get('source_url')}"
        )


# ---------- (c) unknown model raises ----------


def test_unknown_bake_off_model_raises_rather_than_guessing() -> None:
    """The candidate models are new (GPT-5.6 GA'd 2026-07-09). A typo in an
    arm — `gpt-5.6-lunar`, `gemini-3.1-flash` — must raise, not resolve to a
    neighbouring model's rate."""
    for typo in (
        "openai:gpt-5.6-lunar",
        "openai:gpt-5.6",
        "gemini:gemini-3.1-flash",
        "azure:gpt-5.6-luna",   # Azure availability deliberately unverified
    ):
        with pytest.raises(UnknownModelError):
            price(typo, tokens_in=1_000, tokens_out=1_000)


def test_validate_arm_rejects_an_unknown_arm_id() -> None:
    with pytest.raises(SystemExit) as exc:
        _bench_cli.validate_arm("a99-does-not-exist")
    assert "unknown --arm" in str(exc.value)


def test_validate_arm_never_falls_back_to_env_defaults() -> None:
    """D4, closed. An arm this build cannot route must REFUSE, not run the
    `.env` deployments under the arm's label — that publishes results for
    models that never ran, which is worse than publishing nothing."""
    arms, _ = _bench_cli.load_arms()
    unroutable = [
        a for a, s in arms.items()
        if isinstance(s, dict) and s.get("cost_tier") is None and s.get("ship") is not False
    ]
    assert unroutable, "expected at least one explicit-model arm (e.g. a5-luna)"
    if _bench_cli._explicit_routing_available():
        pytest.skip("explicit per-arm routing has landed; the fallback path is gone")
    for arm_id in unroutable:
        with pytest.raises(SystemExit) as exc:
            _bench_cli.validate_arm(arm_id)
        msg = str(exc.value)
        assert "CANNOT DO" in msg and "ARM_EXPLICIT_MODEL_ROUTING" in msg


def test_validate_arm_rejects_a_cost_tier_the_loop_cannot_map(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unknown cost_tier is the D4 trigger: `loop._resolve_deployments`
    logs a warning and returns the .env defaults instead of crashing."""
    (tmp_path / "arms.yaml").write_text(
        "supported_modes: [two_pass]\n"
        "arms:\n"
        "  bogus:\n"
        "    id: bogus\n"
        "    extract: 'azure:gpt-4.1-mini'\n"
        "    compose: 'azure:gpt-5.5'\n"
        "    mode: two_pass\n"
        "    cost_tier: nonexistent-tier\n"
        "    notes: synthetic\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("BENCH_CONFIG_DIR", str(tmp_path))
    with pytest.raises(SystemExit) as exc:
        _bench_cli.validate_arm("bogus")
    assert "COST_TIER_MODELS does not define" in str(exc.value)


def test_validate_arm_rejects_a_cost_tier_that_disagrees_with_its_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The subtle version, and the one a human would actually ship: the tier
    is real, the models are real, and they are not the same models. The run
    would use the tier's pair; the scorecard would print the arm's."""
    (tmp_path / "arms.yaml").write_text(
        "supported_modes: [two_pass]\n"
        "arms:\n"
        "  mislabelled:\n"
        "    id: mislabelled\n"
        "    extract: 'azure:gpt-4o-mini'\n"     # tier `low` is gpt-5-nano/gpt-5-nano
        "    compose: 'azure:gpt-4o-mini'\n"
        "    mode: two_pass\n"
        "    cost_tier: low\n"
        "    notes: synthetic\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("BENCH_CONFIG_DIR", str(tmp_path))
    with pytest.raises(SystemExit) as exc:
        _bench_cli.validate_arm("mislabelled")
    assert "names models" in str(exc.value)


def test_validate_arm_rejects_a_model_with_no_rate_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "arms.yaml").write_text(
        "supported_modes: [two_pass]\n"
        "arms:\n"
        "  ghost:\n"
        "    id: ghost\n"
        "    extract: 'openai:gpt-9000-imaginary'\n"
        "    compose: 'openai:gpt-9000-imaginary'\n"
        "    mode: two_pass\n"
        "    notes: synthetic\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("BENCH_CONFIG_DIR", str(tmp_path))
    with pytest.raises(SystemExit) as exc:
        _bench_cli.validate_arm("ghost")
    assert "NO rate row" in str(exc.value)


def test_validate_arm_accepts_the_shipped_default_arm() -> None:
    """The positive control. Without this the suite could pass by refusing
    everything, which is not the property we want."""
    resolved = _bench_cli.validate_arm("a1-shipped-xhigh")
    assert resolved["cost_tier"] == "xhigh"
    assert resolved["extract"] == "azure:gpt-4.1-mini"
    assert resolved["compose"] == "azure:gpt-5.5"
    assert resolved["routing"] == "cost_tier:xhigh"


# ---------- (c) a deprecated model is flagged ----------


def test_deprecated_rows_carry_a_real_shutdown_date() -> None:
    """A `deprecation` block that does not say WHEN is decoration."""
    book = rate_book()
    flagged = {m: r["deprecation"] for m, r in book.models.items() if "deprecation" in r}
    assert flagged, (
        "expected at least gpt-4.1-nano to be deprecation-flagged; if every "
        "model is current again, delete this assertion with the field"
    )
    for model_id, dep in flagged.items():
        shutdown = _dt.date.fromisoformat(str(dep["shutdown_on"]))
        assert shutdown > _dt.date(2026, 1, 1), f"{model_id}: implausible shutdown date"
        assert str(dep.get("source_url", "")).startswith("http"), (
            f"{model_id}: deprecation with no source"
        )
        assert str(dep.get("replacement", "")).strip(), f"{model_id}: no replacement"


def test_gpt_41_nano_is_flagged_as_reference_only_and_cannot_ship() -> None:
    """The brief's explicit requirement: gpt-4.1-nano is a price/context
    reference point, NOT a candidate. Two independent guards, because one of
    them being edited away must not silently promote it."""
    book = rate_book()
    for model_id in ("azure:gpt-4.1-nano", "openai:gpt-4.1-nano"):
        dep = book.models[model_id].get("deprecation")
        assert dep, f"{model_id} must be deprecation-flagged"
        assert str(dep["shutdown_on"]) == "2026-10-23"

    arm = _arms()["a4-41nano"]
    assert arm["ship"] is False
    assert len(str(arm.get("ship_blocked_reason", "")).strip()) >= 40


def test_an_unshippable_arm_cannot_be_run_by_accident() -> None:
    """It may be benchmarked as a reference point — but only when a human
    says so on the command line, so it can never be benchmarked and then
    quietly treated as a candidate."""
    with pytest.raises(SystemExit) as exc:
        _bench_cli.validate_arm("a4-41nano")
    assert "ship: false" in str(exc.value)


def test_gpt5_nano_the_low_tier_is_known_to_be_retiring() -> None:
    """Found by the bake-off, not by the brief: gpt-5-nano — the whole `low`
    cost tier and half of `medium` — shuts down 2026-12-11. A shipped default
    with a shutdown date must be visible in the price book."""
    dep = rate_book().models["azure:gpt-5-nano"].get("deprecation")
    assert dep and str(dep["shutdown_on"]) == "2026-12-11"


# ---------- Context-tier boundaries for every tiered model ----------


@pytest.mark.parametrize("model_id,short_in,short_out,long_in,long_out", [
    ("openai:gpt-5.6-luna", 0.20, 1.20, 0.40, 1.80),
    ("openai:gpt-5.6-terra", 2.00, 12.00, 4.00, 18.00),
    ("openai:gpt-5.6-sol", 5.00, 30.00, 10.00, 45.00),
    ("openai:gpt-5.5", 5.00, 30.00, 10.00, 45.00),
])
def test_context_tier_boundary_is_exercised_on_both_sides(
    model_id: str, short_in: float, short_out: float,
    long_in: float, long_out: float,
) -> None:
    """OpenAI documents one rule for all of these: "prompts with >272K input
    tokens are priced at 2x input and 1.5x output for the full request".
    Inclusive-low, exactly like gpt-5.5's Azure row: 272,000 is still SHORT.

    An off-by-one here doubles the input cost of the bake-off's headline
    candidate on precisely the long documents its 922K window exists for."""
    tokens_out = 1_000
    for tokens_in, r_in, r_out in (
        (1, short_in, short_out),
        (_LONG_CONTEXT_BOUNDARY - 1, short_in, short_out),
        (_LONG_CONTEXT_BOUNDARY, short_in, short_out),
        (_LONG_CONTEXT_BOUNDARY + 1, long_in, long_out),
        (900_000, long_in, long_out),
    ):
        got = price(model_id, tokens_in=tokens_in, tokens_out=tokens_out).cost_usd
        expected = (tokens_in * r_in + tokens_out * r_out) / 1e6
        assert got == pytest.approx(expected, rel=1e-9), (
            f"{model_id} at tokens_in={tokens_in}"
        )


def test_luna_is_not_modelled_as_a_flat_rate() -> None:
    """Regression lock on a conflict resolved against the brief.

    The bake-off brief supplied gpt-5.6-luna as a FLAT $0.20/$1.20. The
    official model page says it is context-tiered like gpt-5.5. Modelling it
    flat would understate long-document cost by ~2x on the very documents
    luna is a candidate for."""
    n = _LONG_CONTEXT_BOUNDARY + 1
    tiered = price("openai:gpt-5.6-luna", tokens_in=n, tokens_out=0).cost_usd
    flat = n * 0.20 / 1e6
    assert tiered == pytest.approx(flat * 2, rel=1e-9)


def test_crossing_the_boundary_never_gets_cheaper() -> None:
    """Monotonicity across every tier flip — one more input token must never
    reduce the bill."""
    for model_id, row in rate_book().models.items():
        if "context_tiers" not in row:
            continue
        lo = price(model_id, tokens_in=_LONG_CONTEXT_BOUNDARY, tokens_out=0).cost_usd
        hi = price(model_id, tokens_in=_LONG_CONTEXT_BOUNDARY + 1, tokens_out=0).cost_usd
        assert hi > lo, f"{model_id}: crossing the tier boundary got cheaper"


def test_context_tiered_rows_refuse_to_guess_a_batch_rate() -> None:
    """Published batch rates for these models are quoted against the SHORT
    tier only, and `price()` reads batch from the ROW, not the tier — so a
    row-level batch key would under-charge long-context batch calls ~2x.
    Those rows carry none, and `price(batch=True)` must raise."""
    for model_id, row in rate_book().models.items():
        if "context_tiers" not in row:
            continue
        with pytest.raises(UnknownModelError):
            price(model_id, tokens_in=1_000, tokens_out=1_000, batch=True)


# ---------- The documented Azure == OpenAI-direct assumption ----------

_RATE_KEYS = ("in", "out", "cached_in", "batch_in", "batch_out", "context_tiers")


def test_azure_and_openai_rows_agree() -> None:
    """The price book documents Azure Global == 1.00x OpenAI direct and
    models the deviation as a single `azure_billing_tier` knob. If a model
    exists in BOTH namespaces at different numbers that assumption has been
    silently broken, and the multiplier is no longer the only thing standing
    between the two figures."""
    book = rate_book()
    for key, row in book.models.items():
        provider, _, bare = key.partition(":")
        if provider != "azure":
            continue
        twin = book.models.get(f"openai:{bare}")
        if twin is None:
            continue
        for field in _RATE_KEYS:
            assert row.get(field) == twin.get(field), (
                f"azure:{bare} and openai:{bare} disagree on {field!r}: "
                f"{row.get(field)!r} vs {twin.get(field)!r}. Either the "
                "1.00x Global assumption is wrong (fix azure_billing_tier / "
                "azure_tier_multipliers, not the rows) or one row is stale."
            )


def test_context_blocks_are_well_formed_and_not_price_boundaries() -> None:
    """`context.max_input_tokens` is a HARD MODEL LIMIT;
    `context_tiers[].max_input_tokens` is a PRICE BOUNDARY. They are different
    numbers for the same model and conflating them is a plausible, invisible
    error — gpt-5.5 accepts 1,050,000 input tokens but its rate doubles at
    272,000."""
    book = rate_book()
    tiered_with_context = 0
    for model_id, row in book.models.items():
        ctx = row.get("context")
        if ctx is None:
            continue
        assert int(ctx["max_input_tokens"]) > 0, f"{model_id}: bad max_input_tokens"
        assert int(ctx["max_output_tokens"]) > 0, f"{model_id}: bad max_output_tokens"
        if "context_tiers" in row:
            tiered_with_context += 1
            boundary = next(
                t["max_input_tokens"] for t in row["context_tiers"]
                if t.get("max_input_tokens") is not None
            )
            assert int(ctx["max_input_tokens"]) > int(boundary), (
                f"{model_id}: context.max_input_tokens ({ctx['max_input_tokens']}) "
                f"is not above the price boundary ({boundary}) — these two fields "
                "have probably been conflated"
            )
    assert tiered_with_context >= 3, (
        "expected the GPT-5.6 family to carry both a context envelope and a "
        "price boundary"
    )


def test_luna_context_window_is_recorded() -> None:
    """Capability is half the bake-off. A 922,000-token input window is the
    reason luna is a candidate for long documents at all, and a model that
    cannot ingest the document is not cheap — it is unusable."""
    ctx = rate_book().models["openai:gpt-5.6-luna"]["context"]
    assert ctx["max_input_tokens"] == 922_000
    assert ctx["max_output_tokens"] == 128_000
