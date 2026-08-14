"""Bench CLI: run / show / diff / gate / calibrate / template.

Examples:
    docker compose run --rm dev python -m customgpt_indexer.bench.cli run --tag v0.1.0
    docker compose run --rm dev python -m customgpt_indexer.bench.cli run --tag flash_lite \\
        --arm single_pass_flash_lite --dataset /app/bench/dataset_stage4
    docker compose run --rm dev python -m customgpt_indexer.bench.cli show --tag v0.1.0
    docker compose run --rm dev python -m customgpt_indexer.bench.cli diff --a v0.1.0 --b v0.1.1
    docker compose run --rm dev python -m customgpt_indexer.bench.cli gate --tag v0.1.1 --min-mean 0.85
    docker compose run --rm dev python -m customgpt_indexer.bench.cli calibrate-template \\
        --criterion faithfulness --out bench/calibration/faithfulness.yaml
    docker compose run --rm dev python -m customgpt_indexer.bench.cli calibrate \\
        --criterion faithfulness --tag v0.1.0
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

from customgpt_indexer.bench.runner import run_dataset

DATASET_ROOT = Path("/app/bench/dataset")
RUNS_ROOT = Path("/app/bench/runs")


def _is_nan(value: Any) -> bool:
    """True for a float NaN (or anything else that is not a finite number).

    A degenerate calibration set makes `calibrate()` return `float('nan')`.
    Serialising that writes a bare `NaN`, which is not valid strict JSON."""
    try:
        return not math.isfinite(float(value))
    except (TypeError, ValueError):
        return True


def _resolve_dataset(spec: str | None) -> Path:
    """Resolve `--dataset` to a corpus root.

    Stage 4 needs a second corpus, and `DATASET_ROOT` was hardcoded. Accepts
    an absolute path, a path relative to cwd, or a bare corpus name resolved
    under `DATASET_ROOT`'s parent (`/app/bench/<name>`). Fails loudly rather
    than silently benchmarking the default corpus under another name."""
    if not spec:
        return DATASET_ROOT
    candidates = [Path(spec), DATASET_ROOT.parent / spec]
    for c in candidates:
        if c.is_dir():
            return c
    raise SystemExit(
        f"--dataset {spec!r} not found (tried: {', '.join(str(c) for c in candidates)})"
    )


# ---------------------------------------------------------------------------
# Experiment arms (Bake-off, 2026-08-06)
#
# `--arm` and `--dataset` were both advertised on this parser, but only
# `--dataset` resolved to anything: `config/arms.yaml` did not exist, so an
# arm id fell through `runner._resolve_arm` to a cost-tier lookup and, failing
# that, to the `.env` default deployments behind a `log.warning`. A bake-off
# run tagged `a5-luna` would then publish gpt-4.1-mini's numbers under luna's
# name. Nothing downstream could detect it, because the label is the only
# record of intent.
#
# So this module now REFUSES to start a run whose models it cannot prove.
# Every gate below fails the process before any money is spent, and every
# failure message names the exact file and key to fix. There is deliberately
# no `--force`-shaped escape that keeps the arm label: the two escapes that
# exist (`--allow-unshippable-arm`, and the routing flag) each require an
# explicit human claim about something the machine cannot check.
# ---------------------------------------------------------------------------

ARMS_FILENAME = "arms.yaml"

# The single greppable capability flag the routing workstream sets when the
# loop can be pointed at explicit per-arm model ids instead of only at a
# `cost_tier`. Named here and in config/arms.yaml, nowhere else, so the gate
# and the capability cannot drift apart.
_EXPLICIT_ROUTING_ATTR = "ARM_EXPLICIT_MODEL_ROUTING"


class ArmConfigError(SystemExit):
    """An arm cannot be proven to run the models it claims.

    Subclasses SystemExit so it exits non-zero with the message intact and
    can never be mistaken for a benchmark result."""

    def __init__(self, message: str) -> None:
        super().__init__(f"✗ ARM REFUSED — {message}")


def _config_dir_candidates() -> list[Path]:
    """Where `config/` might be, most specific first.

    `BENCH_CONFIG_DIR` wins (same override `runner._find_config_file` honours,
    so the two readers can never be pointed at different files)."""
    roots: list[Path] = []
    env_dir = os.environ.get("BENCH_CONFIG_DIR")
    if env_dir:
        roots.append(Path(env_dir))
    roots.append(Path("/app/config"))
    here = Path(__file__).resolve()
    roots.append(here.parents[3] / "config")   # /app or the host checkout root
    cwd_config = Path.cwd() / "config"
    if cwd_config not in roots:
        roots.append(cwd_config)
    return roots


def find_arms_config() -> Path | None:
    for root in _config_dir_candidates():
        candidate = root / ARMS_FILENAME
        try:
            if candidate.is_file():
                return candidate
        except OSError:  # pragma: no cover - exotic mount errors
            continue
    return None


def load_arms() -> tuple[dict[str, Any], Path]:
    """Read `config/arms.yaml`. Raises `ArmConfigError` rather than returning
    an empty mapping — "no arms file" and "an arm that is not in it" must not
    look the same to a caller."""
    import yaml

    path = find_arms_config()
    if path is None:
        raise ArmConfigError(
            f"config/{ARMS_FILENAME} not found. Looked in: "
            + ", ".join(str(r) for r in _config_dir_candidates())
            + ". Inside a container this file arrives via the `./config:/app/config`"
            " mount; set BENCH_CONFIG_DIR to override."
        )
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception as exc:
        raise ArmConfigError(f"{path} could not be parsed: {exc}") from exc
    arms = raw.get("arms")
    if not isinstance(arms, dict) or not arms:
        raise ArmConfigError(
            f"{path} has no non-empty top-level `arms:` mapping (got "
            f"{type(arms).__name__})"
        )
    supported = raw.get("supported_modes") or ["two_pass"]
    for spec in arms.values():
        if isinstance(spec, dict):
            spec.setdefault("_supported_modes", list(supported))
    return arms, path


def _explicit_routing_available() -> bool:
    """True once the loop can be pointed at per-arm model ids directly."""
    try:
        from customgpt_indexer.agent import loop as loop_mod
    except Exception:  # pragma: no cover - import-time failure is its own error
        return False
    return bool(getattr(loop_mod, _EXPLICIT_ROUTING_ATTR, False))


def validate_arm(arm_id: str, *, allow_unshippable: bool = False) -> dict[str, Any]:
    """Prove an arm before the run. Returns the resolved spec, or raises.

    The gates, in the order a mistake is most likely to be made:

      1. the arm exists in `config/arms.yaml`;
      2. it names an `extract` and a `compose` model, both NAMESPACED;
      3. every model it names has a rate row in the price book — an arm whose
         cost column would be null is comparable to nothing, and an unpriced
         acknowledgement is not good enough for a bake-off arm;
      4. its `mode` is one this build implements;
      5. `ship: false` arms need an explicit `--allow-unshippable-arm`. This
         gate runs BEFORE the routing gate on purpose: "this model retires in
         October" is the more important thing to learn, and a routing message
         would otherwise mask it;
      6. if it declares a `cost_tier`, that tier exists in
         `loop.COST_TIER_MODELS` AND maps to exactly these two models;
      7. if it declares no `cost_tier`, this build must be able to route
         explicit model ids — otherwise the run would execute the `.env`
         defaults under the arm's label, which is the whole bug.
    """
    from customgpt_indexer.agent import loop as loop_mod
    from customgpt_indexer.models import rate_book

    arms, arms_path = load_arms()

    # --- 1. known id ---
    if arm_id not in arms:
        raise ArmConfigError(
            f"unknown --arm {arm_id!r}. {arms_path} defines: {sorted(arms)}"
        )
    spec = arms[arm_id]
    if not isinstance(spec, dict):
        raise ArmConfigError(
            f"--arm {arm_id!r} in {arms_path} is a {type(spec).__name__}, not a "
            "mapping. Every arm must name its extract and compose models "
            "explicitly; a bare string cannot."
        )

    # --- 2. explicit, namespaced models ---
    models: dict[str, str] = {}
    for role in ("extract", "compose"):
        value = spec.get(role)
        if not value or not isinstance(value, str):
            raise ArmConfigError(
                f"--arm {arm_id!r} declares no {role} model. An arm that does not "
                "name its models cannot be proven to have run them."
            )
        if ":" not in value:
            raise ArmConfigError(
                f"--arm {arm_id!r} {role}={value!r} is not namespaced. Use "
                f"'<provider>:<model>' (e.g. 'openai:{value}') so an Azure "
                "deployment and a same-named OpenAI/Gemini model can never be "
                "confused for one another in the price book."
            )
        models[role] = value

    # --- 3. every model is priced ---
    book = rate_book()
    for role, model_id in models.items():
        if model_id in book.models:
            continue
        if model_id in book.unpriced:
            reason = str(book.unpriced[model_id].get("reason", "")).strip()
            raise ArmConfigError(
                f"--arm {arm_id!r} {role}={model_id!r} is DELIBERATELY UNPRICED in "
                f"{book.origin}: {reason[:200]}. A bake-off arm whose cost column "
                "would be null cannot be compared against a priced one — price it "
                "or drop the arm."
            )
        raise ArmConfigError(
            f"--arm {arm_id!r} {role}={model_id!r} has NO rate row in "
            f"{book.origin}. Add a verified row (with source_url + verified_on) "
            "before running it. Do NOT add a fallback rate. Known ids: "
            f"{sorted(book.models)}"
        )

    # --- 4. implemented mode ---
    supported = spec.get("_supported_modes") or ["two_pass"]
    mode = spec.get("mode")
    if mode not in supported:
        raise ArmConfigError(
            f"--arm {arm_id!r} mode={mode!r} is not implemented by this build "
            f"(supported: {supported}). An unrecognised mode would be ignored, "
            "and the arm would silently run the default pipeline shape."
        )

    # --- 5. shippability (before routing: the expiry date matters more) ---
    ship = spec.get("ship", True)
    if ship is False and not allow_unshippable:
        raise ArmConfigError(
            f"--arm {arm_id!r} is marked `ship: false` in {arms_path}: "
            f"{str(spec.get('ship_blocked_reason', '')).strip()[:300]} "
            "It may be benchmarked as a reference point, but never chosen. "
            "Re-run with --allow-unshippable-arm to acknowledge that."
        )

    # --- 6/7. routing ---
    tier_models: dict[str, tuple[str, str]] = getattr(
        loop_mod, "COST_TIER_MODELS", {}
    ) or {}
    tier = spec.get("cost_tier")
    if tier is not None:
        if str(tier) not in tier_models:
            raise ArmConfigError(
                f"--arm {arm_id!r} declares cost_tier {tier!r}, which "
                f"loop.COST_TIER_MODELS does not define (known: {sorted(tier_models)}). "
                "`loop._resolve_deployments` never crashes on an unknown tier — it "
                "falls back to the .env defaults behind a log.warning — so running "
                "this would publish other models' numbers under this arm's label."
            )
        # The tier's models must BE the arm's models. Two sources of truth for
        # "which models does a1 run" is one too many; this is the reconciliation.
        tier_pair = tuple(tier_models[str(tier)])
        arm_pair = tuple(models[r].split(":", 1)[1] for r in ("extract", "compose"))
        if tier_pair != arm_pair:
            raise ArmConfigError(
                f"--arm {arm_id!r} declares cost_tier {tier!r} -> {tier_pair}, but "
                f"names models {arm_pair}. The run would use the TIER's models and "
                f"the scorecard would name the ARM's. Fix one of them."
            )
        routing = f"cost_tier:{tier}"
    else:
        if not _explicit_routing_available():
            raise ArmConfigError(
                f"--arm {arm_id!r} routes by explicit model ids "
                f"({models['extract']} / {models['compose']}), which THIS BUILD "
                f"CANNOT DO. `loop.{_EXPLICIT_ROUTING_ATTR}` is not set, so the run "
                "would execute the .env default deployments and label the "
                f"scorecard {arm_id!r} — results for models that never ran. "
                "Refusing. Either land explicit per-arm routing and set "
                f"loop.{_EXPLICIT_ROUTING_ATTR} = True, or give the arm a "
                f"cost_tier from {sorted(tier_models)} that maps to exactly these "
                "models."
            )
        routing = "explicit_models"

    return {
        "arm_id": arm_id,
        "arms_path": str(arms_path),
        "extract": models["extract"],
        "compose": models["compose"],
        "mode": mode,
        "cost_tier": tier,
        "routing": routing,
        "ship": bool(ship),
        "ship_blocked_reason": spec.get("ship_blocked_reason"),
        "notes": spec.get("notes"),
    }


def _print_arm_card(resolved: dict[str, Any]) -> None:
    """Print what this arm will actually run, ABOVE the run, plus every
    disqualifying fact about its models. Ordering is the point: a reader who
    sees the score has already been told the model retires in October."""
    from customgpt_indexer.models import rate_book

    print(f"ARM: {resolved['arm_id']}   mode={resolved['mode']}   "
          f"routing={resolved['routing']}")
    print(f"  extract : {resolved['extract']}")
    print(f"  compose : {resolved['compose']}")
    print(f"  source  : {resolved['arms_path']}")

    if not resolved["ship"]:
        print("  ⚠ NOT SHIPPABLE — benchmark reference only. This arm can never be "
              "the production answer:")
        print(f"    {str(resolved['ship_blocked_reason'] or '').strip()}")

    book = rate_book()
    seen: set[str] = set()
    for model_id in (resolved["extract"], resolved["compose"]):
        if model_id in seen:
            continue
        seen.add(model_id)
        dep = (book.models.get(model_id) or {}).get("deprecation")
        if dep:
            print(f"  ⚠ DEPRECATED MODEL {model_id}: shutdown "
                  f"{dep.get('shutdown_on')} (deprecated {dep.get('deprecated_on')}), "
                  f"replacement {dep.get('replacement')}. A win here has an expiry "
                  "date.")
        row = book.models.get(model_id) or {}
        if "context_tiers" in row:
            caps = [t.get("max_input_tokens") for t in row["context_tiers"]]
            boundary = next((c for c in caps if c is not None), None)
            print(f"  ⓘ {model_id} is CONTEXT-TIERED: its rate changes above "
                  f"{boundary} input tokens. Cost is per-document, not a flat "
                  "per-token constant.")
    print()


def cmd_arms(args: argparse.Namespace) -> int:
    """List the arms, their models, and their disqualifying facts."""
    from customgpt_indexer.models import rate_book

    arms, path = load_arms()
    book = rate_book()
    print(f"arms: {path}\n")
    for arm_id in sorted(arms):
        spec = arms[arm_id] if isinstance(arms[arm_id], dict) else {}
        extract, compose = spec.get("extract"), spec.get("compose")
        flags: list[str] = []
        if spec.get("ship") is False:
            flags.append("NOT-SHIPPABLE")
        for m in {extract, compose}:
            if m and m not in book.models and m not in book.unpriced:
                flags.append(f"NO-RATE-ROW:{m}")
            elif m and m in book.unpriced:
                flags.append(f"UNPRICED:{m}")
            elif m and (book.models.get(m) or {}).get("deprecation"):
                shutdown = book.models[m]["deprecation"].get("shutdown_on")
                flags.append(f"RETIRES:{m}@{shutdown}")
        suffix = ("  [" + " ".join(flags) + "]") if flags else ""
        print(f"  {arm_id:24s} {extract} -> {compose}"
              f"  tier={spec.get('cost_tier') or '-'}{suffix}")
    print(f"\nexplicit-model routing available: {_explicit_routing_available()} "
          f"(loop.{_EXPLICIT_ROUTING_ATTR})")
    return 0


def _load_scorecard(tag: str) -> dict:
    p = RUNS_ROOT / tag / "scorecard.json"
    if not p.exists():
        raise SystemExit(f"no scorecard at {p}")
    return json.loads(p.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Provenance rendering (Stage 0)
#
# The point of printing this ABOVE the numbers is ordering: a reader who
# scrolls to `mean_score` has already been told what the number does and does
# not cover. The six pre-Stage-0 scorecards have no `provenance` key at all,
# and must render as loudly un-citable rather than as merely terse.
# ---------------------------------------------------------------------------

LEGACY_BANNER = (
    "⚠ UN-PROVENANCED LEGACY RUN — NOT CITABLE\n"
    "  This scorecard predates the Stage 0 provenance schema. It does not\n"
    "  record: git sha / worktree cleanliness, the models actually used, the\n"
    "  judge model or judge-prompt hash, judge calibration, the rate table it\n"
    "  was priced against, the truncation budgets in force, or which subset of\n"
    "  the corpus it scored. Every number below is uninterpretable without\n"
    "  that context. Re-run with the current CLI to obtain a citable one."
)


def _print_provenance(sc: dict) -> None:
    prov = sc.get("provenance")
    if not prov:
        print(LEGACY_BANNER)
        print()
        return

    code = prov.get("code", {})
    arm = prov.get("arm", {})
    judge = prov.get("judge", {})
    cal = judge.get("calibration", {})
    corpus = prov.get("corpus", {})
    rates = prov.get("rates", {})
    trunc = prov.get("truncation", {})
    cost = prov.get("cost") or {}

    verdict = "CITABLE" if prov.get("complete") else "NOT CITABLE"
    print(f"Provenance (v{prov.get('provenance_version')}): {verdict}")
    dirty = code.get("git_dirty")
    dirty_s = {True: "DIRTY", False: "clean", None: "UNKNOWN"}[dirty]
    print(f"  code      : {code.get('git_sha_short') or 'unknown-sha'} ({dirty_s})"
          f"  pipeline={code.get('pipeline_version')} schema={code.get('schema_version')}")
    print(f"  arm       : {arm.get('arm_id') or '(none)'}"
          f"  tier={arm.get('cost_tier_resolved') or 'mixed'}"
          f"  extract={arm.get('extract_model')}  compose={arm.get('compose_model')}")
    if arm.get("observed_models_used"):
        print(f"  observed  : {', '.join(arm['observed_models_used'])}")
    # B1/B4. The gate's scorecards printed a provenance `arm` line that
    # disagreed with the `observed` line directly beneath it, and nothing said
    # so. These two lines are the reconciliation, printed even when they
    # agree: "the arm ran what it declared" is the claim a bake-off rests on,
    # and a claim that is only visible when it FAILS is one nobody checks.
    for label, key in (
        ("arm==observed", "arm_models_match_observed"),
        ("prov==observed", "provenance_matches_observed"),
    ):
        verdict = arm.get(key)
        if verdict is None:
            continue
        print(f"  {label:10s}: {'✓ agree' if verdict else '✗ CONTRADICTION'}")
    if judge.get("skipped"):
        print(f"  judge     : SKIPPED — {judge.get('rubric_weight_judged')} of 1.00 "
              f"rubric weight NOT scored")
    else:
        prompt_sha = (judge.get("prompt_sha256") or {}).get("combined") or "?"
        print(f"  judge     : {judge.get('model')}  prompt_sha={prompt_sha[:12]}")
    # A kappa is only meaningful next to the gate it did or did not clear, and
    # only when every judged criterion has one. Printing the number alone is
    # how 0.05 got read as "calibrated".
    print(f"  kappa     : {cal.get('kappa') if cal.get('kappa') is not None else 'null'}"
          f"  (gate {cal.get('kappa_gate')}; {cal.get('status')};"
          f" calibrated={cal.get('calibrated')})")
    if cal.get("criteria_missing"):
        print(f"              no calibration record at all for: "
              f"{', '.join(cal['criteria_missing'])}")
    if not judge.get("skipped"):
        health = judge.get("health") or {}
        print(f"  judge_hlth: {judge.get('health_status')}"
              f"  passed={health.get('passed')}"
              f"  faithfulness_schema_complete="
              f"{health.get('n_faithfulness_schema_complete')}/"
              f"{health.get('n_faithfulness_responses')}")
    print(f"  rates     : {rates.get('status')}  verified_on={rates.get('verified_on')}"
          f" (oldest row)  origin={rates.get('origin')}")
    # The dollar figure. `null` here is the point: an unpriced call has no
    # total, only a floor, and the floor is labelled as one.
    if cost:
        print(f"  cost      : confidence={cost.get('confidence')}"
              f"  unpriced_calls={cost.get('unpriced_calls')}"
              f"  lower_bound_usd={cost.get('total_cost_usd_lower_bound')}")
    # The judge budget may legitimately be per-document; render the observed
    # range rather than printing a bare `None` that reads as "not recorded".
    judge_budget = trunc.get("judge_source_budget_tokens")
    observed = trunc.get("judge_source_budget_observed")
    if judge_budget is not None:
        judge_budget_s = str(judge_budget)
    elif observed:
        judge_budget_s = f"{observed['min']}-{observed['max']} (per-doc, n={observed['n']})"
    else:
        judge_budget_s = str(trunc.get("judge_source_budget_source"))
    print(f"  truncation: extract={trunc.get('extract_body_budget_tokens')} "
          f"compose={trunc.get('compose_body_budget_tokens')} "
          f"judge_src={judge_budget_s} "
          f"init_md_cap={trunc.get('init_md_token_cap')}")
    print(f"  corpus    : {corpus.get('dataset_id')} scored={corpus.get('n_scored')}"
          f"/{corpus.get('n_available')} "
          f"({(corpus.get('coverage_fraction') or 0) * 100:.0f}%)"
          f"  failed={corpus.get('n_failed', '?')}"
          f"  excluded={len(corpus.get('doc_ids_excluded') or [])}"
          f"  manifest={str(corpus.get('manifest_sha256'))[:12]}")
    for doc_id, err in (corpus.get("docs_failed") or {}).items():
        print(f"              ✗ FAILED {doc_id}: {str(err)[:90]}")
    print(f"  trials    : {(prov.get('execution') or {}).get('trials')}")
    for b in prov.get("blockers", []):
        print(f"  ✗ BLOCKER : {b}")
    for w in prov.get("warnings", []):
        print(f"  ! warning : {w}")
    print()


def _print_provenance_mismatches(a: dict, b: dict, a_tag: str, b_tag: str) -> None:
    """Name the axes on which two runs differ, so a delta is never read as an
    effect when it is a confound. Silent when both runs are un-provenanced —
    there the legacy banner has already said everything we can honestly say."""
    pa, pb = a.get("provenance"), b.get("provenance")
    if not pa or not pb:
        return
    axes = [
        ("corpus", lambda p: (p.get("corpus") or {}).get("manifest_sha256")),
        ("corpus subset (n)", lambda p: (p.get("corpus") or {}).get("n_scored")),
        # A run that lost documents to errors is not comparable to one that
        # did not: the two means are over different document sets.
        ("failed docs", lambda p: sorted((p.get("corpus") or {}).get("doc_ids_failed") or [])),
        ("cost confidence", lambda p: (p.get("cost") or {}).get("confidence")),
        ("rate book", lambda p: (p.get("rates") or {}).get("sha256")),
        ("extract model", lambda p: (p.get("arm") or {}).get("extract_model")),
        ("compose model", lambda p: (p.get("arm") or {}).get("compose_model")),
        ("judge model", lambda p: (p.get("judge") or {}).get("model")),
        ("judge prompt", lambda p: ((p.get("judge") or {}).get("prompt_sha256") or {}).get("combined")),
        ("judge skipped", lambda p: (p.get("judge") or {}).get("skipped")),
        ("schema version", lambda p: (p.get("code") or {}).get("schema_version")),
        ("truncation", lambda p: p.get("truncation")),
    ]
    diffs = [(name, fn(pa), fn(pb)) for name, fn in axes if fn(pa) != fn(pb)]
    if not diffs:
        return
    print("⚠ CONFOUNDED DIFF — these runs differ on more than the code under test:")
    for name, va, vb in diffs:
        sa, sb = str(va), str(vb)
        print(f"    {name:20s} {a_tag}={sa[:40]}  {b_tag}={sb[:40]}")
    print()


def cmd_run(args: argparse.Namespace) -> int:
    import contextlib

    from customgpt_indexer.agent import loop as loop_mod
    from customgpt_indexer.bench.scorers.llm_judge import JudgeIntegrityError

    only = args.only.split(",") if args.only else None
    dataset_root = _resolve_dataset(args.dataset)

    # Bake-off: prove the arm BEFORE spending money. `validate_arm` raises
    # ArmConfigError (a SystemExit) on anything it cannot substantiate, so an
    # unprovable arm costs one API call's worth of nothing instead of a full
    # corpus priced under the wrong label.
    #
    # B1. Validation is only half the job, and shipping the other half LATE is
    # what makes the routing flag a trap. `validate_arm` proving that an arm
    # names `openai:gpt-5.6-luna` does not make the run use it — nothing here
    # used to copy an arm's models anywhere, and line 367 read them for
    # display only. Turning the capability flag on without this block would
    # have converted a loud refusal into a silent lie: the arm validates, the
    # run executes the tier/.env defaults, and the scorecard wears the arm's
    # label. So the spec is APPLIED here, in the same statement that proved
    # it, for the duration of the run and no longer.
    routing = contextlib.nullcontext()
    if args.arm:
        resolved = validate_arm(
            args.arm,
            allow_unshippable=getattr(args, "allow_unshippable_arm", False),
        )
        _print_arm_card(resolved)
        routing = loop_mod.explicit_model_routing(
            resolved["extract"], resolved["compose"],
        )
        print(f"ROUTING: extract_model_id={resolved['extract']}  "
              f"compose_model_id={resolved['compose']}  "
              f"(applied for this run only; the scorecard's "
              f"provenance.arm.observed_models_used must come back equal to "
              f"these, or the run is blocked as `arm_model_mismatch`)\n")

    try:
        with routing:
            scorecard = asyncio.run(
                run_dataset(
                    dataset_root,
                    RUNS_ROOT,
                    tag=args.tag,
                    skip_judge=args.no_judge,
                    only_doc_ids=only,
                    concurrency=args.concurrency,
                    trials=args.trials,
                    arm=args.arm,
                    hhem=getattr(args, "hhem", False),
                )
            )
    except JudgeIntegrityError as e:
        # D6: `run_dataset` writes scorecard.json (with the `judge_degraded`
        # blocker and citable: False) BEFORE the integrity gate fires, so the
        # artefact of a paid run always survives. Report it as a failure with
        # a pointer to the evidence rather than a bare traceback.
        path = RUNS_ROOT / args.tag / "scorecard.json"
        print("✗ JUDGE INTEGRITY GATE FAILED — this run's judged criteria are "
              "NOT citable.")
        print(f"  {e}")
        print(f"  The scorecard was still written (with blockers): {path}")
        return 1
    _print_provenance(scorecard)
    print(json.dumps(scorecard["aggregate"], indent=2))
    print(f"\nsuite_passed: {scorecard['suite_passed']}")
    print(f"scorecard: {RUNS_ROOT / args.tag / 'scorecard.json'}")
    return 0 if scorecard["suite_passed"] else 1


def cmd_hhem(args: argparse.Namespace) -> int:
    """Score the `hhem_faithfulness` diagnostic over a FINISHED run.

    B3. HHEM was built and never called. Calling it inline is not an option at
    bake-off scale — ~6 minutes per document is ~14 hours for a 9-arm x 16-doc
    sweep — but it is deterministic and needs only (source_text, init_md),
    both of which every run already persists. So the sweep stays fast and the
    diagnostic is computed once, afterwards, from the artefacts. `bench run
    --hhem` still exists for a single-document debug loop.
    """
    from customgpt_indexer.bench.runner import score_hhem_posthoc

    run_dir = RUNS_ROOT / args.tag
    summary = score_hhem_posthoc(
        run_dir,
        dataset_root=_resolve_dataset(args.dataset) if args.dataset else None,
        only_doc_ids=args.only.split(",") if args.only else None,
    )
    print(f"HHEM ({summary.get('model')}) — {summary['status']}")
    if summary["status"] == "unavailable":
        print(f"  ✗ NOT MEASURED: {summary.get('reason')}")
        print(f"  {summary.get('note')}")
        return 1
    print(f"  scored   : {summary['n_scored']}  unscored: {summary['n_unscored']}")
    print(f"  mean     : {summary['mean']}  (min {summary['min']}, max {summary['max']})")
    for doc_id, value in sorted(summary["per_doc"].items()):
        print(f"    {doc_id:40s} {value['score']:.4f}")
    for doc_id, why in sorted(summary["unscored"].items()):
        # An unscored document is NOT a passing one. It gets a line of its own
        # so a reader cannot mistake the mean for corpus-wide.
        print(f"    {doc_id:40s} NOT MEASURED — {str(why)[:100]}")
    print(f"\n  {summary['note']}")
    print(f"  detail: {run_dir / 'hhem.json'}")
    return 0 if summary["n_scored"] else 1


def cmd_show(args: argparse.Namespace) -> int:
    sc = _load_scorecard(args.tag)
    print(f"=== Scorecard: {sc['tag']} ===")
    _print_provenance(sc)
    print(f"  models: extract={sc.get('extract_deployment')}  "
          f"compose={sc.get('compose_deployment')}  (.env defaults, not necessarily what ran)")
    print(f"  judge_skipped: {sc.get('judge_skipped')}")
    print(f"  finished: {sc.get('finished_at')}")
    print()
    print("Aggregate:")
    for k, v in sc["aggregate"].items():
        print(f"  {k:30s}: {v}")
    print()
    print(f"  suite_passed: {sc['suite_passed']}")
    print()
    print(f"{'doc_id':40s} {'diff':6s} {'total':>6s}  per-criterion")
    for r in sc["rows"]:
        if r["status"] != "ok":
            print(f"{r['doc_id']:40s} {r.get('difficulty','?'):6s} ERROR  {r.get('error', '')[:80]}")
            continue
        crit_summary = " ".join(
            f"{c['name'][:4]}={c['score']:.2f}" for c in r["criteria"] if c["weight"] > 0
        )
        gate = "✓" if r["passed_doc_gate"] else "✗"
        print(f"{r['doc_id']:40s} {r.get('difficulty','?'):6s} {r['weighted_total']:.3f}{gate}  {crit_summary}")
    return 0


def cmd_diff(args: argparse.Namespace) -> int:
    """Regression-detection diff between two scorecards.

    Threshold default is 0.10 per-doc and 0.04 suite-mean — set above the
    LLM-as-judge noise floor we measured between identical re-runs (≈0.067
    p99 per-doc, ≈0.022 suite mean). With multi-trial averaging in `bench
    run --trials N` this can be tightened. Use --threshold to override.
    """
    a = _load_scorecard(args.a)
    b = _load_scorecard(args.b)

    # Stage 0: a diff is only meaningful between two runs whose provenance
    # matches. Comparing an un-provenanced legacy run to a current one — the
    # thing every reader will try first, since all six existing runs are
    # legacy — compares different models on different corpora under different
    # prompts, and the delta means nothing. Say so before the table.
    for label, sc in ((args.a, a), (args.b, b)):
        if not sc.get("provenance"):
            print(f"⚠ {label}: UN-PROVENANCED LEGACY RUN — deltas against it are not "
                  f"interpretable (unknown models / corpus subset / judge / prompt).")
    _print_provenance_mismatches(a, b, args.a, args.b)

    a_rows = {r["doc_id"]: r for r in a["rows"]}
    b_rows = {r["doc_id"]: r for r in b["rows"]}
    docs = sorted(set(a_rows) | set(b_rows))
    print(f"{'doc_id':40s} {args.a:>10s} {args.b:>10s} {'delta':>10s}")
    regressions = 0
    for d in docs:
        sa = a_rows.get(d, {}).get("weighted_total")
        sb = b_rows.get(d, {}).get("weighted_total")
        delta = (sb or 0) - (sa or 0) if (sa is not None and sb is not None) else None
        flag = ""
        if delta is not None and delta < -args.threshold:
            flag = f" ⚠ REGRESSION (>{args.threshold:.3f})"
            regressions += 1
        elif delta is not None and delta > args.threshold:
            flag = " ✓ improved"
        print(
            f"{d:40s} {sa if sa is not None else '?':>10} "
            f"{sb if sb is not None else '?':>10} "
            f"{delta if delta is not None else '?':>10}{flag}"
        )
    am = a["aggregate"]["mean_score"]
    bm = b["aggregate"]["mean_score"]
    suite_delta = bm - am
    suite_regression = suite_delta < -args.suite_threshold
    print()
    print(f"Suite mean: {args.a}={am:.4f}  {args.b}={bm:.4f}  delta={suite_delta:+.4f}")
    print(f"  per-doc threshold      : {args.threshold} (LLM-judge noise floor ≈ 0.067)")
    print(f"  suite-mean threshold   : {args.suite_threshold} (measured noise ≈ 0.022)")
    print(f"  per-doc regressions    : {regressions}")
    print(f"  suite-mean regression  : {'YES' if suite_regression else 'no'}")
    return 0 if (regressions == 0 and not suite_regression) else 2


def cmd_calibrate_template(args: argparse.Namespace) -> int:
    """Author-aid: emit a starter calibration YAML for hand-rating."""
    from customgpt_indexer.bench.calibrate import write_calibration_template
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_calibration_template(criterion=args.criterion, out_path=out)
    print(f"wrote {out}")
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    """Compute kappa between LLM-judge scores and human ratings.

    Reads `bench/calibration/<criterion>.yaml`, looks up each artefact's
    judge score in the named bench run (`--tag`), computes kappa, prints
    a report. Exit non-zero if kappa < gate."""
    from customgpt_indexer.bench.calibrate import (
        KAPPA_GATE_PUBLISHABLE,
        calibrate,
        load_calibration_set,
        render_calibration_report,
    )

    cal_path = Path(args.calibration_file or f"bench/calibration/{args.criterion}.yaml")
    if not cal_path.exists():
        raise SystemExit(
            f"no calibration file at {cal_path}. "
            f"Run `calibrate-template --criterion {args.criterion} --out {cal_path}` first."
        )
    judge_model, prompt_version, annotator, items = load_calibration_set(cal_path)
    if not items:
        raise SystemExit(f"calibration file {cal_path} has no items — author it first")

    # Look up judge scores from the named bench run.
    sc = _load_scorecard(args.tag)
    rows_by_doc = {r.get("doc_id"): r for r in sc["rows"] if r.get("status") == "ok"}
    judge_scores: list[float] = []
    used_items = []
    skipped: list[str] = []
    for it in items:
        # artifact_path may be `bench/runs/<tag>/outputs/<doc_id>.json` —
        # extract doc_id from the path.
        doc_id = Path(it.artifact_path).stem
        row = rows_by_doc.get(doc_id)
        if row is None:
            skipped.append(doc_id)
            continue
        crit = next((c for c in row["criteria"] if c["name"] == args.criterion), None)
        if crit is None:
            skipped.append(f"{doc_id}:no-criterion-{args.criterion}")
            continue
        judge_scores.append(float(crit["score"]))
        used_items.append(it)

    if not used_items:
        raise SystemExit(
            f"no calibration items matched scorecard {args.tag!r}. Skipped: {skipped}"
        )

    result = calibrate(
        criterion=args.criterion,
        items=used_items,
        judge_scores=judge_scores,
        judge_model=judge_model,
        judge_prompt_version=prompt_version,
        annotator=annotator,
    )
    print(render_calibration_report(result))
    if skipped:
        print(f"\nSkipped {len(skipped)} item(s) not in run {args.tag!r}: {skipped[:5]}...")

    # Save the result for audit.
    #
    # D2. This command used to write `<criterion>.json` unconditionally — the
    # same filename on a pass and on a fail — and the runner's provenance
    # collector treated the mere existence of that file as calibration having
    # PASSED. So `bench calibrate` exiting 1 on its own gate still cleared the
    # `judge_never_calibrated` blocker on every subsequent scorecard. Three
    # things close that:
    #
    #   1. the record states its own verdict (`gate_publishable`, `kappa_gate`)
    #      instead of leaving the reader to infer one from its existence;
    #   2. a NaN kappa (degenerate calibration set) is written as `null` plus
    #      `kappa_is_nan: true`, never as a bare `NaN` — which is not valid
    #      strict JSON and, worse, reads as a number to the parsers that do
    #      accept it;
    #   3. a FAILING record goes to `<criterion>.FAILED.json`, so it cannot be
    #      mistaken for a passing one by a glob, by `ls`, or by a human.
    #
    # It is still written, not suppressed: a failed calibration is evidence,
    # and deleting it would hide the fact that anyone tried. The runner
    # additionally re-derives the verdict from `kappa` vs the gate, so a
    # hand-planted record with no verdict at all is caught there too.
    kappa_is_nan = _is_nan(result.quadratic_kappa)
    out_dir = RUNS_ROOT / args.tag / "calibration"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if result.gate_publishable else ".FAILED"
    out_file = out_dir / f"{args.criterion}{suffix}.json"
    out_file.write_text(json.dumps({
        "criterion": result.criterion,
        # null, never NaN. `kappa_is_nan` keeps the distinction between "a
        # degenerate set produced no kappa" and "nobody recorded one".
        "kappa": None if kappa_is_nan else result.quadratic_kappa,
        "kappa_is_nan": kappa_is_nan,
        "kappa_gate": KAPPA_GATE_PUBLISHABLE,
        "gate_publishable": bool(result.gate_publishable),
        "mae": None if _is_nan(result.mean_abs_error) else result.mean_abs_error,
        "n_items": result.n_items,
        "judge_model": result.judge_model,
        "judge_prompt_version": prompt_version,
        "annotator": result.annotator,
        "items": result.items,
    }, indent=2, default=str, allow_nan=False), encoding="utf-8")
    print(f"\nSaved: {out_file}")
    if not result.gate_publishable:
        print(
            f"\n✗ CALIBRATION FAILED its own gate "
            f"(kappa={'nan' if kappa_is_nan else result.quadratic_kappa} < "
            f"{KAPPA_GATE_PUBLISHABLE}). This record is stamped "
            f"gate_publishable: false and named .FAILED.json so no scorecard "
            f"can read it as calibration having passed. Criterion "
            f"{args.criterion!r} remains uncalibrated, and every scorecard "
            f"that judges it stays NOT CITABLE."
        )
    return 0 if result.gate_publishable else 1


def cmd_gate(args: argparse.Namespace) -> int:
    sc = _load_scorecard(args.tag)
    mean = sc["aggregate"]["mean_score"]
    pass_rate = sc["aggregate"]["doc_gate_pass_rate"]
    n_err = sc["aggregate"]["n_error"]
    ok = (mean >= args.min_mean) and (pass_rate >= args.min_pass_rate) and (n_err == 0)

    # Stage 0: a gate PASS on an un-provenanced or blocker-carrying run is
    # exactly how an uncitable number gets promoted into a slide. Warn always;
    # fail only under --require-provenance so existing callers keep working.
    prov = sc.get("provenance")
    blockers: list[str] = (
        ["no provenance block (pre-Stage-0 legacy scorecard)"] if not prov
        else list(prov.get("blockers", []))
    )
    print(f"mean={mean:.4f} (need ≥{args.min_mean})")
    print(f"pass_rate={pass_rate:.4f} (need ≥{args.min_pass_rate})")
    print(f"errors={n_err} (need 0)")
    if blockers:
        print(f"PROVENANCE: INCOMPLETE — {len(blockers)} blocker(s); this run's numbers "
              f"are NOT citable"
              + ("" if args.require_provenance else " (advisory; use --require-provenance "
                                                    "to make this fail the gate)"))
        for b in blockers:
            print(f"  ✗ {b}")
        if args.require_provenance:
            ok = False
    else:
        print("PROVENANCE: complete")
    print(f"GATE: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="customgpt-indexer-bench")
    sp = p.add_subparsers(dest="cmd", required=True)

    p_run = sp.add_parser("run", help="run benchmark and score it")
    p_run.add_argument("--tag", required=True)
    p_run.add_argument("--no-judge", action="store_true", help="skip LLM-as-judge")
    p_run.add_argument("--only", help="comma-separated doc_ids")
    p_run.add_argument("--concurrency", type=int, default=2)
    p_run.add_argument(
        "--trials", type=int, default=1,
        help="Run each doc N times and aggregate mean+std per criterion. "
             "Default 1 (fast dev). Use 3-5 for noise-tolerant baselines.",
    )
    p_run.add_argument(
        "--arm",
        help="Experiment arm id from config/arms.yaml (see `bench arms`). The "
             "arm is validated before the run starts: unknown id, a model with "
             "no rate row, an unknown cost_tier, a cost_tier that disagrees "
             "with the arm's own models, or an arm this build cannot route are "
             "all hard errors — never a silent fallback to the .env defaults "
             "under the arm's label.",
    )
    p_run.add_argument(
        "--allow-unshippable-arm", action="store_true",
        help="Acknowledge that the named arm is marked `ship: false` (a "
             "retiring model kept as a price/context reference). Required to "
             "run such an arm at all, so it can never be benchmarked and then "
             "quietly treated as a candidate.",
    )
    p_run.add_argument(
        "--dataset",
        help="Corpus root: absolute path, cwd-relative path, or a bare name "
             f"resolved under {DATASET_ROOT.parent}. Default: {DATASET_ROOT}.",
    )
    p_run.add_argument(
        "--hhem", action="store_true",
        help="Score the zero-weight `hhem_faithfulness` diagnostic INLINE. "
             "Costs minutes per document (~14h for a 9-arm x 16-doc sweep), so "
             "this is for a single-document debug loop. For a sweep, run "
             "without it and use `bench hhem --tag <tag>` afterwards — HHEM is "
             "deterministic and needs only the source text and the saved "
             "init.md, both of which every run persists.",
    )
    p_run.set_defaults(func=cmd_run)

    p_hhem = sp.add_parser(
        "hhem",
        help="score hhem_faithfulness post-hoc over a finished run's outputs "
             "(deterministic; no API calls; does not change any gate)",
    )
    p_hhem.add_argument("--tag", required=True)
    p_hhem.add_argument("--only", help="comma-separated doc_ids")
    p_hhem.add_argument(
        "--dataset",
        help="Corpus root. Default: the dataset_root recorded in the run's "
             "provenance. Documents whose input bytes have changed since the "
             "run are refused rather than scored against the wrong source.",
    )
    p_hhem.set_defaults(func=cmd_hhem)

    p_arms = sp.add_parser(
        "arms",
        help="list the experiment arms in config/arms.yaml with their models, "
             "rate-row status and retirement dates",
    )
    p_arms.set_defaults(func=cmd_arms)

    p_show = sp.add_parser("show", help="print scorecard")
    p_show.add_argument("--tag", required=True)
    p_show.set_defaults(func=cmd_show)

    p_diff = sp.add_parser("diff", help="regression report between two tags")
    p_diff.add_argument("--a", required=True)
    p_diff.add_argument("--b", required=True)
    p_diff.add_argument("--threshold", type=float, default=0.10,
                        help="per-doc regression threshold (default 0.10, > LLM-judge noise floor)")
    p_diff.add_argument("--suite-threshold", type=float, default=0.04,
                        help="suite-mean regression threshold (default 0.04)")
    p_diff.set_defaults(func=cmd_diff)

    p_gate = sp.add_parser("gate", help="exit non-zero on regression")
    p_gate.add_argument("--tag", required=True)
    p_gate.add_argument("--min-mean", type=float, default=0.85)
    p_gate.add_argument("--min-pass-rate", type=float, default=0.90)
    p_gate.add_argument(
        "--require-provenance", action="store_true",
        help="Fail the gate when the scorecard has provenance blockers (or no "
             "provenance block at all). Off by default so existing callers "
             "keep their exit codes; on for anything whose number gets quoted.",
    )
    p_gate.set_defaults(func=cmd_gate)

    # F4 fix: calibrate subcommand was advertised in module docstrings but
    # never registered. Now wired up so `kappa < 0.6` exits non-zero.
    p_tmpl = sp.add_parser("calibrate-template", help="emit a starter calibration YAML for hand-rating")
    p_tmpl.add_argument("--criterion", required=True)
    p_tmpl.add_argument("--out", required=True)
    p_tmpl.set_defaults(func=cmd_calibrate_template)

    p_cal = sp.add_parser("calibrate", help="compute kappa between LLM-judge and human ratings")
    p_cal.add_argument("--criterion", required=True,
                       help="rubric criterion name (e.g. faithfulness, coverage)")
    p_cal.add_argument("--tag", required=True,
                       help="bench run tag whose judge scores to compare against")
    p_cal.add_argument("--calibration-file",
                       help="override path; default bench/calibration/<criterion>.yaml")
    p_cal.set_defaults(func=cmd_calibrate)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
