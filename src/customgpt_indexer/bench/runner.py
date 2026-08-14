"""Bench runner: takes a dataset, runs the agent loop, applies scorers, writes scorecards.

Stage 0: every scorecard now carries a `provenance` block. The six scorecards
that predate this module were all produced on 2026-04-27, on `gpt-4.1-mini` /
`gpt-4.1` (never the shipped `xhigh` default), on 5-6 of 16 dataset documents,
before the 903e7dd acid-test changed both the schema and the prompt, with
gpt-4.1 judging gpt-4.1, and with a judge that has never been calibrated
against a human. *Nothing in those JSON files says any of that.* A reader sees
`mean_score: 0.9336` and quotes it.

The rule this module enforces in code: **a number without a complete
provenance block is not citable**. `provenance.complete` is False whenever any
blocker is present, and the blockers are enumerated by name so the fix is
obvious. Absence of evidence is never rendered as evidence of absence — an
uncomputed judge kappa is `null` plus an explicit `"never_calibrated"` status,
never a silently missing key.

Stage 0 review round 2. An adversarial audit proved the first pass committed
the sin this module exists to prevent — it stamped completeness certificates on
incomplete work. Each of the following is now closed, and each has a named
blocker so the same hole cannot reopen quietly:

  D1  Documents that ERRORED were counted as scored. Three docs, two raising,
      reported `coverage_fraction: 1.0` with no blocker while the mean covered
      one document. `scored_doc_ids` is now the OK rows only, and
      `failed_docs` is its own blocker naming every doc id and its error.
  D2  The mere EXISTENCE of a calibration record read as calibration PASSING.
      A planted kappa of 0.05 cleared the blocker. Kappa is now compared to
      `KAPPA_GATE_PUBLISHABLE`, NaN is a blocker (and never serialises as bare
      `NaN`), and a record is required for EVERY criterion in `JUDGE_CRITERIA`
      — one for `faithfulness` no longer vouches for `coverage`.
  D3  An unpriced call contributed $0.00 to `total_cost_usd` and nothing read
      `GenerationStats.unpriced_calls`. `total_cost_usd` is now `null`
      whenever any call was unpriced — the lower bound moves to
      `total_cost_usd_lower_bound` — and `unpriced_calls` is a blocker.
  D4  An arm whose `cost_tier` is unknown to `loop.COST_TIER_MODELS` ran the
      `.env` default models under the arm's label behind a `log.warning`. That
      is now a hard failure before any money is spent, and any effective tier
      the loop cannot map is a blocker.
  D5  `_rate_table_provenance` re-implemented its own `config/` search and so
      described a table that priced nothing — reporting `absent` in the dev
      container while `models.price()` was happily pricing off the embedded
      book. It now reads `models.rate_book()`: the same source the pricer uses.
  D6  `assert_judge_health()` was never called. It is now called on judged
      runs only (it raises on `n_faith == 0`, so a `--no-judge` run must not
      reach it), and only AFTER the scorecard is on disk so a paid run is
      never lost to its own integrity gate.

Bake-off, task #7 — the half of the D1 cost-ledger handoff this file missed.
`GenerationStats.cost_usd` became `float | None`, where None is mandatory
whenever the run held >= 1 unpriceable call (a float there PROVES full
pricing), with the floor in `cost_lower_bound_usd` and the count in
`unpriced_calls`. This runner kept summing `cost_usd` raw at three sites. The
row-level one sat inside the per-document `try`, whose `except Exception`
turns any raise into `{"status": "error", "weighted_total": 0.0}` — so on any
run with an unpriced model, `sum([0.0123, None])` raised
`TypeError: unsupported operand type(s) for +: 'float' and 'NoneType'`, was
swallowed, and EVERY document became an error row carrying a type error in a
string field. A benchmark that reports "everything failed" for a pricing
metadata reason is worse than one that crashes. Now: floors sum floors, totals
sum totals and go null the instant any part is unknown, per-trial costs render
null instead of raising, and the resulting null total reaches
`provenance.blockers` via `cost_confidence` instead of vanishing.
"""
from __future__ import annotations

import ast
import asyncio
import hashlib
import inspect
import json
import logging
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import textwrap
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from customgpt_indexer.agent.loop import assert_result_artifact_nonempty, run_loop
from customgpt_indexer.bench.dataset import DatasetItem, load_dataset
from customgpt_indexer.bench.rubric import (
    DOC_GATE,
    SUITE_MEAN_GATE,
    WEIGHTS,
    CriterionResult,
    aggregate,
)
from customgpt_indexer.bench.scorers.deterministic import all_deterministic, score_schema_validity
from customgpt_indexer.bench.scorers.llm_judge import all_judged
from customgpt_indexer.models import GenerateResult
from customgpt_indexer.settings import settings

log = logging.getLogger(__name__)

# Bump when the provenance schema changes shape. Readers key off this to know
# which fields they may rely on; scorecards without it are pre-Stage-0 legacy.
PROVENANCE_VERSION = "1"

# The criteria that only exist when the LLM judge runs. `--no-judge` drops
# them, which silently removes their combined rubric weight (0.50 today) from
# the headline score — the single worst trap in the existing run set.
JUDGE_CRITERIA: tuple[str, ...] = ("faithfulness", "coverage")


# =============================================================================
# Provenance (Stage 0)
# =============================================================================
#
# Design notes for the next reader:
#
#  * Every sub-block reports WHERE its value came from (`*_source`) and, when
#    it could not be determined, WHY (`*_unavailable_reason`). "I don't know"
#    is a first-class answer here; a fix that papers over a gap is worse than
#    no fix, because it converts an obvious hole into a plausible lie.
#  * Nothing in here may raise. A provenance bug must never lose a bench run
#    that cost real money — every collector is wrapped and degrades to a
#    status string.
#  * Two sibling Stage-0 workstreams are landing `config/model_rates.yaml`
#    and `config/arms.yaml` concurrently. Both are read opportunistically and
#    both are optional; if they are not there yet we say so rather than crash.


def _sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _repo_root_candidates() -> list[Path]:
    """Plausible repo roots, most specific first.

    In the dev container `__file__` is `/app/src/customgpt_indexer/bench/
    runner.py`, so `parents[3]` is `/app`. On the host it is the checkout
    root. `cwd` covers `python -m` from an arbitrary directory."""
    here = Path(__file__).resolve()
    out = [here.parents[3]]
    cwd = Path.cwd()
    if cwd not in out:
        out.append(cwd)
    return out


def _find_config_file(filename: str) -> Path | None:
    """Locate `config/<filename>` without assuming a layout.

    `BENCH_CONFIG_DIR` wins so the container (which does not mount `config/`
    today) can be pointed at one without a code change."""
    roots: list[Path] = []
    env_dir = os.environ.get("BENCH_CONFIG_DIR")
    if env_dir:
        roots.append(Path(env_dir))
    roots.append(Path("/app/config"))
    roots.extend(r / "config" for r in _repo_root_candidates())
    for root in roots:
        candidate = root / filename
        try:
            if candidate.is_file():
                return candidate
        except OSError:  # pragma: no cover - exotic mount errors
            continue
    return None


def _git_provenance() -> dict[str, Any]:
    """git sha + dirty-worktree flag.

    A scorecard produced from uncommitted code MUST say so, so `dirty` has
    three states, not two:
      True  → the worktree had modifications; the sha does NOT describe the
              code that produced these numbers.
      False → verified clean.
      None  → could not be determined. Treated as a blocker, exactly like
              True, because an unverified sha is not a citable one. The dev
              container mounts neither `.git` nor a `git` binary, so this is
              the common case there — pass `BENCH_GIT_SHA` / `BENCH_GIT_DIRTY`
              from the host, or mount `.git:ro`.
    """
    prov: dict[str, Any] = {
        "sha": None,
        "sha_short": None,
        "dirty": None,
        "source": "unavailable",
        "unavailable_reason": None,
    }

    # 1. Explicit override — how CI and `docker compose run` should supply it.
    env_sha = os.environ.get("BENCH_GIT_SHA")
    if env_sha:
        prov["sha"] = env_sha.strip()
        prov["sha_short"] = env_sha.strip()[:7]
        env_dirty = os.environ.get("BENCH_GIT_DIRTY")
        if env_dirty is not None:
            prov["dirty"] = env_dirty.strip().lower() in {"1", "true", "yes", "dirty"}
        else:
            prov["unavailable_reason"] = (
                "BENCH_GIT_SHA set but BENCH_GIT_DIRTY not set — cannot prove the "
                "worktree was clean"
            )
        prov["source"] = "env:BENCH_GIT_SHA"
        return prov

    # 2. Real git, if the binary and a repo are both reachable.
    if shutil.which("git"):
        for root in _repo_root_candidates():
            try:
                # Fixed argv, no shell: nothing user-controlled reaches it.
                sha = subprocess.run(
                    ["git", "rev-parse", "HEAD"],
                    cwd=root, capture_output=True, text=True, timeout=10, check=False,
                )
                if sha.returncode != 0:
                    continue
                status = subprocess.run(
                    ["git", "status", "--porcelain"],
                    cwd=root, capture_output=True, text=True, timeout=20, check=False,
                )
                prov["sha"] = sha.stdout.strip()
                prov["sha_short"] = prov["sha"][:7]
                if status.returncode == 0:
                    prov["dirty"] = bool(status.stdout.strip())
                else:
                    prov["unavailable_reason"] = "git status failed; dirty state unknown"
                prov["source"] = f"git-cli:{root}"
                return prov
            except (OSError, subprocess.SubprocessError) as e:  # pragma: no cover
                prov["unavailable_reason"] = f"git invocation failed: {e}"
    else:
        prov["unavailable_reason"] = "no `git` binary on PATH"

    # 3. No git binary — parse `.git` by hand. Gets us a sha but there is no
    #    honest way to compute dirtiness without an index walk, so it stays
    #    None and the run stays non-citable.
    for root in _repo_root_candidates():
        head = root / ".git" / "HEAD"
        try:
            if not head.is_file():
                continue
            raw = head.read_text(encoding="utf-8").strip()
            sha: str | None = None
            if raw.startswith("ref:"):
                ref = raw.split(":", 1)[1].strip()
                ref_file = root / ".git" / ref
                if ref_file.is_file():
                    sha = ref_file.read_text(encoding="utf-8").strip()
                else:
                    packed = root / ".git" / "packed-refs"
                    if packed.is_file():
                        for line in packed.read_text(encoding="utf-8").splitlines():
                            if line.endswith(f" {ref}"):
                                sha = line.split(" ", 1)[0].strip()
                                break
            elif len(raw) >= 40:
                sha = raw
            if sha:
                prov["sha"] = sha
                prov["sha_short"] = sha[:7]
                prov["source"] = f"dot-git-file:{root}"
                prov["unavailable_reason"] = (
                    "read .git/HEAD directly (no git binary) — dirty-worktree state "
                    "cannot be verified this way"
                )
                return prov
        except OSError:  # pragma: no cover
            continue

    if not prov["unavailable_reason"]:
        prov["unavailable_reason"] = "no .git directory reachable from the runtime"
    return prov


def _load_arms_config() -> tuple[dict[str, Any] | None, Path | None, str | None]:
    """Read `config/arms.yaml` if a sibling Stage-0 agent has landed it.

    Returns (arms_mapping, path, error). Accepts either a top-level `arms:`
    mapping or a bare `<arm_id>: {...}` mapping, because the file does not
    exist yet and its exact shape is not ours to dictate."""
    path = _find_config_file("arms.yaml")
    if path is None:
        return None, None, None
    try:
        import yaml
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception as e:  # never lose a paid run over a config parse error
        log.warning("could not parse %s: %s", path, e)
        return None, path, f"unreadable: {e}"
    if isinstance(data, dict):
        arms = data.get("arms") if isinstance(data.get("arms"), dict) else data
        if isinstance(arms, dict):
            return arms, path, None
    return None, path, "unexpected shape (expected a mapping of arm_id → spec)"


def _resolve_arm(arm_id: str | None) -> dict[str, Any]:
    """Resolve `--arm` to a cost tier + model pair.

    Forward-compatible by construction: if `config/arms.yaml` exists the arm
    is looked up there; if it does not, an arm id that happens to name a cost
    tier (`low`/`medium`/`high`/`xhigh`/`ultrahigh`) falls back to today's
    cost-tier behaviour. Anything else is a hard error — silently running the
    default arm under someone else's arm label is precisely the kind of
    mislabelled number this whole block exists to prevent."""
    from customgpt_indexer.agent import loop as loop_mod

    tier_models: dict[str, tuple[str, str]] = getattr(loop_mod, "COST_TIER_MODELS", {}) or {}
    arms, arms_path, arms_error = _load_arms_config()

    out: dict[str, Any] = {
        "arm_id": arm_id,
        "arm_source": None,
        "arms_config_path": str(arms_path) if arms_path else None,
        "arms_config_status": (
            arms_error if arms_error else ("loaded" if arms else "absent")
        ),
        "cost_tier": None,
        "spec": None,
        # D4: True only when the resolved arm names a cost tier the loop can
        # actually map. False means "we do not know which models this label
        # ran", which `build_provenance` turns into a blocker.
        "arm_tier_declared": arm_id is None,
        # B8. The OTHER way an arm can prove its models, and the way every
        # challenger arm in config/arms.yaml uses: it names them outright,
        # namespaced. 7 of the 9 arms declare no `cost_tier` (there is no tier
        # row for `openai:gpt-5.6-luna` and there must not be one — the tier
        # table is Azure deployments), so requiring a tier made every
        # challenger non-citable BY CONSTRUCTION, which would have voided the
        # bake-off's entire result set. An explicitly-routed arm is proven by
        # its explicit ids: they are what `bench run --arm` feeds to
        # `loop.explicit_model_routing`, and the `arm_model_mismatch` check
        # below re-verifies them against the models the loop reports having
        # actually called. That is a STRONGER proof than a tier label, not a
        # weaker one.
        "arm_models_declared": False,
        "declared_extract": None,
        "declared_compose": None,
        "known_cost_tiers": sorted(tier_models),
    }

    if arm_id is None:
        out["arm_source"] = "none (per-document cost_tier / settings default)"
        return out

    if arms and arm_id in arms:
        spec = arms[arm_id]
        out["spec"] = spec
        out["arm_source"] = f"config/arms.yaml:{arms_path}"
        if isinstance(spec, str):
            out["cost_tier"] = spec
        elif isinstance(spec, dict):
            out["cost_tier"] = spec.get("cost_tier") or spec.get("tier")
            # B8: explicit, NAMESPACED model ids are a declaration of what the
            # arm runs. Bare ids are deliberately not accepted as proof here:
            # `gpt-4o-mini` on Azure and on OpenAI-direct are different rate
            # rows with different prices, and an arm that cannot say which one
            # it means has not said which models it runs.
            declared: dict[str, str] = {}
            for role in ("extract", "compose"):
                value = spec.get(role)
                if isinstance(value, str) and ":" in value.strip():
                    declared[role] = value.strip()
            out["declared_extract"] = declared.get("extract")
            out["declared_compose"] = declared.get("compose")
            out["arm_models_declared"] = len(declared) == 2
        # D4. `loop._resolve_deployments` NEVER crashes: an unknown tier falls
        # back to the .env default models behind a `log.warning` that vanishes
        # into stderr. In a bake-off that means an arm publishing results for
        # models it never ran — a mislabelled number, which is the exact thing
        # this module exists to prevent. So an arms.yaml tier the loop cannot
        # map is a hard failure here, BEFORE any money is spent.
        tier = out["cost_tier"]
        if tier is not None and str(tier) not in tier_models:
            raise SystemExit(
                f"--arm {arm_id!r} (from {arms_path}) declares cost_tier {tier!r}, "
                f"which loop.COST_TIER_MODELS does not define. Running it would "
                f"silently use the .env default models "
                f"({settings.azure_openai_deployment_extract} / "
                f"{settings.azure_openai_deployment_compose}) under the {arm_id!r} "
                f"label. Known cost tiers: {sorted(tier_models)}. Either add the "
                f"tier to loop.COST_TIER_MODELS (requires a deployment probe) or "
                f"fix the arm."
            )
        # An arm that declares no tier at all is not a hard error — arms.yaml is
        # a sibling workstream's file and may grow other ways to name models —
        # but we cannot prove which models it ran, so it is not citable either.
        # `build_provenance` turns this into an `arm_declares_no_cost_tier`
        # blocker; see `arm_tier_declared`.
        out["arm_tier_declared"] = tier is not None
        return out

    if arm_id in tier_models:
        out["arm_source"] = (
            "cost-tier fallback (no config/arms.yaml entry; arm id names a "
            "cost tier in loop.COST_TIER_MODELS)"
        )
        out["cost_tier"] = arm_id
        out["arm_tier_declared"] = True
        return out

    known = sorted(set(arms or {}) | set(tier_models))
    raise SystemExit(
        f"unknown --arm {arm_id!r}. config/arms.yaml is "
        f"{'absent' if arms_path is None else str(arms_path)}; known ids: {known}"
    )


def namespace_model_id(raw: Any) -> str | None:
    """`<provider>:<model>` for a possibly-already-namespaced id.

    B4, the silent-false-provenance defect. This module used to build the
    scorecard's provenance line as `f"azure:{extract}"` unconditionally. That
    was true while the only way to name a model was a bare Azure deployment
    name, and became a lie the moment `EXTRACT_MODEL_ID` could carry a
    namespaced id: the bake-off gate's scorecards published

        arm : extract=azure:openai:gpt-5.6-luna  compose=azure:openai:gpt-5.6-luna
        arm : extract=azure:gemini:gemini-2.5-flash-lite

    — ids that match NO key in the rate book, on the one line a reader quotes
    as "what ran", while `observed_models_used` two lines below said the
    truth. A scorecard that contradicts itself and flags nothing is worse than
    one that admits it does not know.

    So: an id that already carries a KNOWN provider prefix is returned
    verbatim, and only a bare name gets the `azure:` prefix that bare names
    have always meant. An unknown prefix (`nonsense:x`) is NOT prefixed
    either — inventing `azure:nonsense:x` would manufacture exactly the
    double-namespaced garbage this function exists to delete; it comes back
    verbatim and fails to match anything, loudly.
    """
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    prefix, sep, rest = text.partition(":")
    if sep:
        # Already namespaced (known provider), or something we must not touch.
        return text
    return f"azure:{text}"


def _requested_model_id(label: Any) -> str | None:
    """The model that was ASKED FOR, from a `GenerationStats.models_used` label.

    The loop records compose as `"<requested>-><actual>"` so a vendor-side
    alias swap stays visible. Provenance compares against what was requested,
    because that is what an arm declares; the actual half is preserved
    verbatim in `observed_models_used` and is never discarded here."""
    if not isinstance(label, str):
        return None
    return namespace_model_id(label.split("->", 1)[0])


def _model_ids_for_tier(tier: str | None) -> dict[str, str | None]:
    """Namespaced (provider-qualified) model ids for a resolved cost tier.

    Reads `loop._resolve_deployments`, which honours the explicit-routing
    overrides (`settings.extract_model_id` / `compose_model_id`) that
    `bench run --arm` sets — so on an explicitly-routed arm this reports the
    arm's own ids rather than the tier's, which is the point."""
    from customgpt_indexer.agent import loop as loop_mod

    resolver = getattr(loop_mod, "_resolve_deployments", None)
    if resolver is None:  # pragma: no cover - only if loop.py is restructured
        return {
            "extract_model": None,
            "compose_model": None,
            "model_resolution": "unavailable (loop._resolve_deployments missing)",
        }
    try:
        extract, compose = resolver(tier)
    except Exception as e:
        return {
            "extract_model": None,
            "compose_model": None,
            "model_resolution": f"unavailable ({e})",
        }
    return {
        "extract_model": namespace_model_id(extract),
        "compose_model": namespace_model_id(compose),
        "model_resolution": "loop._resolve_deployments",
    }


def _judge_prompt_hashes() -> dict[str, Any]:
    """Hash the judge's system prompts.

    A prompt edit invalidates any calibration that was measured against the
    old text. Nobody remembers to re-run calibration; the hash is how the
    next reader finds out that the kappa they are citing was computed against
    a prompt that no longer exists."""
    from customgpt_indexer.bench.scorers import llm_judge as judge_mod

    names = {
        "faithfulness": "_FAITHFULNESS_SYSTEM",
        "coverage": "_COVERAGE_SYSTEM",
    }
    hashes: dict[str, Any] = {}
    parts: list[str] = []
    for criterion, attr in names.items():
        text = getattr(judge_mod, attr, None)
        if isinstance(text, str):
            hashes[criterion] = _sha256_text(text)
            parts.append(f"{criterion}:{text}")
        else:
            hashes[criterion] = None
    hashes["combined"] = _sha256_text("\n\x00\n".join(parts)) if parts else None
    hashes["_source"] = "customgpt_indexer.bench.scorers.llm_judge"
    return hashes


def _judge_model_id() -> dict[str, Any]:
    """Which judge would/did run, namespaced by provider.

    Mirrors `llm_judge._resolve_provider()` rather than re-deciding, so the
    scorecard cannot disagree with the code that made the calls."""
    from customgpt_indexer.bench.scorers import llm_judge as judge_mod

    resolver = getattr(judge_mod, "_resolve_provider", None)
    provider: str | None
    try:
        provider = resolver() if resolver else None
    except Exception:  # pragma: no cover
        provider = None
    if provider == "anthropic":
        return {"provider": provider, "model": f"anthropic:{settings.anthropic_judge_model}"}
    if provider == "azure":
        deployment = getattr(judge_mod, "JUDGE_DEPLOYMENT", None) or \
            settings.azure_openai_deployment_compose
        return {"provider": provider, "model": f"azure:{deployment}"}
    return {"provider": None, "model": None}


def _kappa_value(raw: Any) -> tuple[float | None, str]:
    """(json-safe kappa, state). A kappa that is not a finite number is NEVER
    returned as a number.

    `calibrate.calibrate()` emits `float('nan')` for a degenerate calibration
    set (e.g. every human rating identical). `json.dumps` writes that as a bare
    `NaN`, which is not valid strict JSON — so a scorecard carrying it cannot
    be parsed by `jq`, Go, or any strict reader, and the runs that CAN read it
    see a float. Both failure modes end in a number nobody can defend, so the
    value is converted to `null` here and the fact is kept in the state."""
    if raw is None:
        return None, "absent"
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None, "unparseable"
    if math.isnan(value) or math.isinf(value):
        return None, "degenerate"
    return value, "ok"


def _calibration_provenance(judge_model: str | None, runs_root: Path | None) -> dict[str, Any]:
    """Find a judge calibration kappa, or say plainly that none exists.

    Do NOT invent a kappa. As of Stage 0 this repo has never run
    `bench calibrate` — there is no `bench/calibration/` directory at all —
    so the honest output is `kappa: null` with `status: "never_calibrated"`.
    That absence is itself the finding, and it must not be renderable as
    "the field was just omitted".

    D2. The first pass of this function equated the EXISTENCE of a record with
    calibration PASSING: any `*/calibration/*.json` on disk set
    `calibrated: True` and removed the blocker. A record with kappa 0.05 —
    which `bench calibrate` itself exits 1 on — cleared it. So `calibrated` is
    now a conjunction of four independent conditions, each separately
    reportable:

      1. every criterion in `JUDGE_CRITERIA` has a record (one for
         `faithfulness` does not vouch for `coverage`),
      2. every kappa is a finite number (NaN is a blocker, not a pass),
      3. every kappa is >= `calibrate.KAPPA_GATE_PUBLISHABLE`,
      4. no record declares `gate_publishable: false` (records written by
         `bench calibrate` stamp their own verdict; we honour it AND re-derive
         it, because hand-planted records carry no verdict at all).
    """
    from customgpt_indexer.bench.calibrate import KAPPA_GATE_PUBLISHABLE

    searched: list[str] = []
    found: list[dict[str, Any]] = []

    roots: list[Path] = []
    if runs_root is not None:
        roots.append(runs_root)
    roots.extend(r / "bench" / "runs" for r in _repo_root_candidates())

    seen: set[Path] = set()
    for root in roots:
        try:
            root = root.resolve()
        except OSError:  # pragma: no cover
            continue
        if root in seen or not root.is_dir():
            continue
        seen.add(root)
        searched.append(str(root))
        for cal_file in sorted(root.glob("*/calibration/*.json")):
            try:
                data = json.loads(cal_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):  # pragma: no cover
                continue
            kappa, kappa_state = _kappa_value(data.get("kappa"))
            declared = data.get("gate_publishable")
            # Re-derive the verdict rather than trusting the file: the record
            # the reviewer planted (kappa 0.05) carried no verdict at all, and
            # a record that carries one could have been hand-edited.
            passes_gate = kappa is not None and kappa >= KAPPA_GATE_PUBLISHABLE
            if declared is False:
                passes_gate = False
            found.append({
                "criterion": data.get("criterion"),
                "kappa": kappa,
                "kappa_state": kappa_state,
                "kappa_gate": KAPPA_GATE_PUBLISHABLE,
                "passes_gate": passes_gate,
                "gate_publishable_declared": declared,
                "n_items": data.get("n_items"),
                "judge_model": data.get("judge_model"),
                "annotator": data.get("annotator"),
                "run_tag": cal_file.parent.parent.name,
                "path": str(cal_file),
                # Calibration records written before Stage 0 do not store the
                # prompt hash, so we cannot prove the kappa was measured
                # against the prompt text this run used.
                "judge_prompt_sha256": data.get("judge_prompt_sha256"),
                "matches_current_judge_model": (
                    None if (judge_model is None or not data.get("judge_model"))
                    else str(data.get("judge_model")) == str(judge_model)
                ),
            })

    required = list(JUDGE_CRITERIA)
    with_records = sorted({str(r["criterion"]) for r in found if r["criterion"]})
    missing = [c for c in required if c not in with_records]
    base = {
        "criteria_required": required,
        "criteria_with_records": with_records,
        "criteria_missing": missing,
        "kappa_gate": KAPPA_GATE_PUBLISHABLE,
        "searched": searched,
    }

    if not found:
        return {
            "calibrated": False,
            "kappa": None,
            "status": "never_calibrated",
            "note": (
                "No calibration record exists. kappa is null because it has NEVER "
                "been computed — not because it was omitted. Run `bench "
                "calibrate-template` then `bench calibrate --criterion "
                "faithfulness --tag <tag>`. Until then the judge scores "
                "(50% of rubric weight) are uncalibrated against any human."
            ),
            "records": [],
            **base,
        }

    degenerate = [r for r in found if r["kappa_state"] in {"degenerate", "unparseable", "absent"}]
    below_gate = [r for r in found if not r["passes_gate"] and r not in degenerate]
    stale = [r for r in found if r["matches_current_judge_model"] is False]
    unverified_prompt = [r for r in found if not r.get("judge_prompt_sha256")]

    calibrated = not missing and not degenerate and not below_gate
    if degenerate:
        status = "kappa_not_a_number"
    elif below_gate:
        status = "kappa_below_gate"
    elif missing:
        status = "missing_criteria"
    elif stale:
        status = "stale_judge_model"
    elif unverified_prompt:
        status = "calibrated_prompt_unverified"
    else:
        status = "calibrated"

    real = [r["kappa"] for r in found if r["kappa"] is not None]
    note = " ".join(filter(None, [
        "Calibration records found; see `records`.",
        (f"Records with a non-numeric kappa (degenerate calibration set): "
         f"{[r['path'] for r in degenerate]}." if degenerate else ""),
        (f"Records BELOW the {KAPPA_GATE_PUBLISHABLE} publishable gate: "
         f"{[(r['criterion'], r['kappa']) for r in below_gate]}. A record's "
         f"existence is not a pass." if below_gate else ""),
        (f"No calibration record at all for: {missing}. A kappa for one "
         f"criterion says nothing about another." if missing else ""),
        ("Some were measured on a DIFFERENT judge model than this run used."
         if stale else ""),
        ("Some predate judge-prompt hashing, so they cannot be proven to "
         "match the prompt text this run used." if unverified_prompt else ""),
    ]))
    return {
        "calibrated": calibrated,
        # Report the worst kappa on record; a suite is only as calibrated as
        # its least-calibrated criterion. `null` here means "no record carried
        # a finite kappa", which `kappa_state`/`status` spell out.
        "kappa": min(real) if real else None,
        "status": status,
        "note": note,
        "records": found,
        **base,
    }


def _rate_table_provenance() -> dict[str, Any]:
    """Describe the price book that ACTUALLY priced this run's calls.

    D5. The first pass re-implemented its own `config/model_rates.yaml`
    search. That search and the pricer's search do not agree: `config/` is not
    bind-mounted into the pre-built dev image, so `_find_config_file` returned
    None and this block reported `status: "absent"` with the explanation
    "every cost_usd in this scorecard is priced off hardcoded rates of unknown
    vintage" — while `models.price()` was pricing every call off the embedded
    verbatim copy of that same YAML, whose rows carry `verified_on` dates and
    whose bytes are hashed. The block described a table that priced nothing,
    and its explanation was false in both directions.

    So this reads `models.rate_book()` — the one loader the pricing code
    itself calls — and reports what it returns, including which origin won.
    `verified_on` is the OLDEST row date, because a price book is exactly as
    fresh as its stalest row."""
    try:
        from customgpt_indexer import models as models_mod
        book = models_mod.rate_book()
    except Exception as e:  # a malformed book raises; never lose a paid run
        return {
            "status": f"unreadable: {e}",
            "source": "customgpt_indexer.models.rate_book()",
            "origin": None,
            "path": None,
            "verified_on": None,
            "verified_on_newest": None,
            "sha256": None,
            "note": (
                "models.rate_book() — the loader the pricing code itself uses — "
                "raised. No cost number in this scorecard can be trusted."
            ),
        }

    rows = dict(getattr(book, "models", {}) or {})
    origin = str(getattr(book, "origin", "unknown"))
    embedded = origin.startswith("embedded:")
    missing = sorted(
        k for k, r in rows.items()
        if not (isinstance(r, dict) and r.get("verified_on"))
    )
    dates = sorted({
        str(r["verified_on"]) for r in rows.values()
        if isinstance(r, dict) and r.get("verified_on")
    })

    if not rows:
        status = "empty"
        note = "the price book has no model rows — nothing could have been priced"
    elif missing:
        status = "loaded_without_verified_on"
        note = f"{len(missing)} rate row(s) carry no verified_on date: {missing}"
    elif embedded:
        status = "loaded_embedded_fallback"
        note = (
            f"priced off the EMBEDDED verbatim copy of config/model_rates.yaml "
            f"(sha {getattr(book, 'sha256', '?')}), because config/ is not "
            f"bind-mounted into this runtime. Rows are dated and the copy is "
            f"drift-guarded by tests/test_cost_rates.py::"
            f"test_embedded_rate_book_matches_disk — but that guard only runs "
            f"where config/ IS reachable (host, CI), never here."
        )
    else:
        status = "loaded"
        note = None

    return {
        "status": status,
        "source": "customgpt_indexer.models.rate_book()",
        "origin": origin,
        # `path` is kept for readers (and `bench show`) that predate `origin`.
        "path": origin,
        # Oldest first: the book is as verified as its least-verified row.
        "verified_on": dates[0] if dates else None,
        "verified_on_newest": dates[-1] if dates else None,
        "sha256": getattr(book, "sha256", None),
        "schema_version": getattr(book, "schema_version", None),
        "azure_billing_tier": getattr(book, "azure_billing_tier", None),
        "azure_multiplier": (
            getattr(book, "azure_multiplier", None) if rows else None
        ),
        "n_models_priced": len(rows),
        "models_missing_verified_on": missing,
        # Models the book KNOWS it cannot price. A run that touches one of
        # these produces unpriced calls — see the `cost` block.
        "deliberately_unpriced_models": sorted(getattr(book, "unpriced", {}) or {}),
        "n_known_gaps": len(getattr(book, "known_gaps", []) or []),
        "note": note,
    }


def _int_literal_assigned_in(func_src: str, var: str) -> int | None:
    """Pull `<var> = <int literal>` out of a function body via AST.

    The generator's body budgets are function-local literals in `loop.py`, a
    file this workstream must not edit. Mirroring the numbers here as
    constants would silently go stale the moment someone tunes them — and a
    stale truncation constant in a provenance block is a lie with a
    certificate. Reading the actual source is the only version that stays
    true. Returns None if the shape ever changes; callers then say so."""
    # `textwrap.dedent`, not `inspect.cleandoc`: cleandoc ignores the first
    # line's indentation, which turns a nested function's source into a syntax
    # error. dedent takes the common prefix across ALL lines, which is what a
    # re-parse needs.
    try:
        tree = ast.parse(textwrap.dedent(func_src))
    except SyntaxError:  # pragma: no cover
        return None
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (isinstance(target, ast.Name) and target.id == var
                        and isinstance(node.value, ast.Constant)
                        and isinstance(node.value.value, int)):
                    return node.value.value
    return None


def _truncation_provenance() -> dict[str, Any]:
    """The truncation constants actually in force for this run.

    Two documents scored identically under a 100k-token extract budget and a
    10k-token one are not comparable, and today nothing records which was
    used. Module-level constants are preferred (a sibling agent may hoist
    them); function-source AST is the fallback."""
    from customgpt_indexer.agent import loop as loop_mod
    from customgpt_indexer.agent import tools as tools_mod
    from customgpt_indexer.bench.scorers import llm_judge as judge_mod

    out: dict[str, Any] = {}

    def _budget(module: Any, const_name: str, func_name: str) -> tuple[int | None, str]:
        value = getattr(module, const_name, None)
        if isinstance(value, int):
            return value, f"{module.__name__}.{const_name}"
        func = getattr(module, func_name, None)
        if func is None:
            return None, f"unavailable ({module.__name__}.{func_name} missing)"
        try:
            src = inspect.getsource(func)
        except (OSError, TypeError):  # pragma: no cover
            return None, f"unavailable (no source for {func_name})"
        literal = _int_literal_assigned_in(src, "body_budget")
        if literal is None:
            return None, f"unavailable (no `body_budget` literal in {func_name})"
        return literal, f"ast:{module.__name__}.{func_name}.body_budget"

    extract_budget, extract_src = _budget(
        loop_mod, "EXTRACT_BODY_BUDGET_TOKENS", "_build_extract_user_prompt",
    )
    compose_budget, compose_src = _budget(
        loop_mod, "COMPOSE_BODY_BUDGET_TOKENS", "_call_compose",
    )
    out["extract_body_budget_tokens"] = extract_budget
    out["extract_body_budget_source"] = extract_src
    out["compose_body_budget_tokens"] = compose_budget
    out["compose_body_budget_source"] = compose_src

    # Judge source budget. If the judge truncates the source harder than the
    # generator did, the judge grades against a document the generator never
    # saw — which surfaces as phantom "unsupported claims". Post-Stage-0 this
    # is no longer one number: the judge derives a per-document budget from
    # the model's context window minus its own prompt. So we record the
    # POLICY and its constants, and report a scalar only when one genuinely
    # exists (a fixed constant or an env pin). Reporting a representative
    # scalar for a per-document policy would be a comfortable lie.
    judge_budget: int | None = None
    judge_budget_src = "unavailable"
    policy: dict[str, Any] = {}

    fixed = getattr(judge_mod, "JUDGE_SOURCE_BUDGET_TOKENS", None)
    env_name = getattr(judge_mod, "_ENV_SOURCE_BUDGET", "INDEXER_JUDGE_SOURCE_TOKEN_BUDGET")
    env_pin = os.environ.get(env_name)
    if env_pin and env_pin.strip().isdigit():
        judge_budget = int(env_pin)
        judge_budget_src = f"env:{env_name}"
    elif isinstance(fixed, int):
        judge_budget = fixed
        judge_budget_src = "llm_judge.JUDGE_SOURCE_BUDGET_TOKENS"
    elif getattr(judge_mod, "_source_token_budget", None) is not None:
        judge_budget_src = "derived_per_document_from_judge_context_window"
        for const in ("JUDGE_MAX_OUTPUT_TOKENS", "JUDGE_PROMPT_SAFETY_MARGIN_TOKENS",
                      "JUDGE_MIN_SOURCE_BUDGET_TOKENS", "_DEFAULT_CONTEXT_WINDOW"):
            value = getattr(judge_mod, const, None)
            if isinstance(value, int):
                policy[const.lstrip("_").lower()] = value
        policy["env_override"] = env_name
        policy["formula"] = (
            "context_window - judge_max_output_tokens - tokens(fixed_prompt) "
            "- judge_prompt_safety_margin_tokens, floored at "
            "judge_min_source_budget_tokens"
        )
    else:  # pragma: no cover - pre-Stage-0 signature with a default argument
        trunc = getattr(judge_mod, "_truncate_for_judge", None)
        if trunc is not None:
            try:
                default = inspect.signature(trunc).parameters["max_tokens"].default
                if isinstance(default, int):
                    judge_budget = default
                    judge_budget_src = "signature:llm_judge._truncate_for_judge.max_tokens"
            except (ValueError, KeyError, TypeError):
                pass
    out["judge_source_budget_tokens"] = judge_budget
    out["judge_source_budget_source"] = judge_budget_src
    out["judge_source_budget_policy"] = policy or None

    out["init_md_token_cap"] = settings.init_md_token_cap
    out["tiny_doc_inline_threshold"] = settings.tiny_doc_inline_threshold
    out["max_full_text_bytes"] = settings.max_full_text_bytes
    # Token counts (and therefore every budget above) are only meaningful
    # alongside the tokenizer that produced them.
    enc = getattr(tools_mod, "_ENC", None)
    out["tokenizer"] = (
        getattr(tools_mod, "TOKENIZER_NAME", None)
        or getattr(enc, "name", None)
        or "unknown"
    )
    return out


def _doc_digest(dataset_root: Path, doc_id: str) -> str:
    """sha256 over one document's inputs (payload + gold).

    Factored out of `_corpus_provenance` so the post-hoc HHEM pass (B3) can
    prove it is scoring the SAME source bytes the run scored, rather than
    whatever is on disk today. A diagnostic computed against an edited corpus
    and filed next to that run's numbers is a fabricated measurement."""
    doc_dir = dataset_root / doc_id
    h = hashlib.sha256()
    for name in ("payload.json", "gold.yaml"):
        f = doc_dir / name
        try:
            h.update(name.encode("utf-8"))
            h.update(f.read_bytes() if f.is_file() else b"<missing>")
        except OSError:  # pragma: no cover
            h.update(b"<unreadable>")
    return h.hexdigest()


def _corpus_provenance(
    dataset_root: Path,
    available: list[DatasetItem],
    scored_doc_ids: list[str],
    failed_docs: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Manifest hash + exactly which documents were scored, and out of how many.

    Every legacy scorecard scored 5-6 of 16 documents and reported a mean as
    if it covered the corpus. `n_scored` / `n_available` / `doc_ids_excluded`
    make that impossible to miss, and `manifest_sha256` makes a corpus edit
    between two runs detectable.

    D1. `scored_doc_ids` must be the documents that produced a SCORE. The
    first pass passed every row including `status: "error"` ones, so a run
    where two of three documents raised reported `coverage_fraction: 1.0` and
    fired no blocker — this module's own docstring indicting itself. Failures
    are now separated from mere exclusions: `doc_ids_excluded` is "never
    attempted" (a `--only` filter), `docs_failed` is "attempted and lost",
    and the two mean very different things to a reader."""
    failed_docs = dict(failed_docs or {})
    per_doc: dict[str, str] = {
        item.doc_id: _doc_digest(dataset_root, item.doc_id) for item in available
    }

    manifest = _sha256_text(
        "\n".join(f"{doc_id}:{digest}" for doc_id, digest in sorted(per_doc.items()))
    )
    scored_set = set(scored_doc_ids)
    failed_set = set(failed_docs)
    # A doc that both scored and failed is a contradiction; treat it as failed
    # (the pessimistic read) rather than silently counting it as covered.
    scored_set -= failed_set
    excluded = sorted(d for d in per_doc if d not in scored_set and d not in failed_set)
    n_available = len(per_doc)
    return {
        "dataset_root": str(dataset_root),
        "dataset_id": dataset_root.name,
        "manifest_sha256": manifest,
        "scored_subset_sha256": _sha256_text(
            "\n".join(f"{d}:{per_doc.get(d, '<not-in-corpus>')}" for d in sorted(scored_set))
        ),
        "n_available": n_available,
        "n_scored": len(scored_set),
        "coverage_fraction": round(len(scored_set) / n_available, 4) if n_available else 0.0,
        "doc_ids_scored": sorted(scored_set),
        # Never attempted (e.g. `--only`). Distinct from failed.
        "doc_ids_excluded": excluded,
        # Attempted and lost. `mean_score` does not describe these documents,
        # and it is not safe to assume they would have scored like the rest —
        # a document that crashes the pipeline is exactly the document most
        # likely to have scored badly.
        "n_failed": len(failed_set),
        "doc_ids_failed": sorted(failed_set),
        "docs_failed": {k: failed_docs[k] for k in sorted(failed_set)},
        "per_doc_sha256": per_doc,
    }


def _cost_note(
    confidence: str,
    unpriced_calls: int | None,
    incomplete_reasons: list[str] | None,
) -> str:
    """Explain, in this run's own terms, why the dollar figure is what it is.

    There are two independent ways to lose a total and they need different
    fixes: an UNPRICED model (add a verified rate row) and a CRASHED document
    (fix the pipeline). Naming the wrong one sends the reader to the wrong
    file, so both are reported, and neither is asserted unless it happened."""
    if confidence == "priced":
        return (
            "every LLM call in this run had a verified rate row and every "
            "document completed, so the total is a total."
        )
    parts: list[str] = []
    if unpriced_calls:
        parts.append(
            f"{unpriced_calls} LLM call(s) had NO verified rate row; their cost "
            "is recorded as null, not $0.00 (see "
            "`rates.deliberately_unpriced_models`)."
        )
    if incomplete_reasons:
        parts.append(
            "Documents were lost mid-run after billing real calls: "
            + " ".join(incomplete_reasons)
        )
    if confidence == "unknown":
        parts.append(
            "The pipeline could not report what was spent, so we cannot tell "
            "whether every call was priced. Treat every dollar figure in this "
            "file as unverified — and in particular do not read a missing "
            "number as $0.00."
        )
    if not parts:  # pragma: no cover - defensive
        parts.append(
            f"cost confidence is {confidence!r} but no reason was recorded; "
            "treat the total as unverified."
        )
    parts.append(
        "`aggregate.total_cost_usd` is null; `total_cost_usd_lower_bound` is a "
        "FLOOR, and a floor may not be quoted as a cost."
    )
    return " ".join(parts)


def build_provenance(
    *,
    dataset_root: Path,
    available_items: list[DatasetItem],
    scored_doc_ids: list[str],
    arm: str | None,
    effective_tiers: dict[str, str],
    observed_models: list[str],
    skip_judge: bool,
    trials: int,
    concurrency: int,
    started: datetime,
    finished: datetime,
    runs_root: Path | None = None,
    observed_judge_source_budgets: list[int] | None = None,
    observed_models_partial: list[str] | None = None,
    failed_docs: dict[str, str] | None = None,
    unpriced_calls: int | None = 0,
    cost_confidence: str = "priced",
    cost_lower_bound_usd: float | None = None,
    cost_warnings: list[str] | None = None,
    cost_incomplete_reasons: list[str] | None = None,
    judge_health: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the provenance block and decide whether the run is citable.

    `blockers` are the things that make a number un-citable. `warnings` are
    things a careful reader must know but that do not, on their own, void the
    number. `complete` is simply `not blockers` — deliberately mechanical, so
    nobody has to remember the rules.

    `failed_docs` maps doc_id → error string for documents that were attempted
    and raised; they are NOT in `scored_doc_ids` (D1). `unpriced_calls` /
    `cost_confidence` come from `GenerationStats` and decide whether a dollar
    figure exists at all (D3). `judge_health` is
    `llm_judge.judge_health_report()` on judged runs and None when the judge
    was skipped (D6)."""
    from customgpt_indexer.agent import loop as loop_mod

    tier_models: dict[str, tuple[str, str]] = getattr(loop_mod, "COST_TIER_MODELS", {}) or {}
    git = _git_provenance()
    arm_block = _resolve_arm(arm)

    # A run may span multiple tiers when documents carry their own cost_tier
    # and no --arm was given. Never collapse that to one label.
    tiers = sorted(set(effective_tiers.values()))
    single_tier = tiers[0] if len(tiers) == 1 else None
    models = _model_ids_for_tier(single_tier) if single_tier else {
        "extract_model": None,
        "compose_model": None,
        "model_resolution": "mixed cost tiers across documents — see cost_tier_by_doc",
    }

    judge_ids = _judge_model_id()
    judge_weight = round(sum(WEIGHTS.get(c, 0.0) for c in JUDGE_CRITERIA), 4)
    calibration = _calibration_provenance(judge_ids["model"], runs_root)
    rates = _rate_table_provenance()
    truncation = _truncation_provenance()
    # The judge budget is derived per document, so the only honest record of
    # what the judge actually saw is what the judge actually reported.
    budgets = sorted(observed_judge_source_budgets or [])
    truncation["judge_source_budget_observed"] = {
        "min": budgets[0], "max": budgets[-1], "n": len(budgets),
    } if budgets else None
    corpus = _corpus_provenance(dataset_root, available_items, scored_doc_ids, failed_docs)

    judge_block: dict[str, Any] = {
        "skipped": skip_judge,
        "provider": None if skip_judge else judge_ids["provider"],
        "model": None if skip_judge else judge_ids["model"],
        "prompt_sha256": _judge_prompt_hashes(),
        "criteria": list(JUDGE_CRITERIA),
        "rubric_weight_judged": judge_weight,
        "rubric_weight_scored": round(1.0 - judge_weight, 4) if skip_judge else 1.0,
        "calibration": calibration,
        # D6: `llm_judge.judge_health_report()` for THIS run, or an explicit
        # "not applicable" — never a silently absent key.
        "health": judge_health if not skip_judge else None,
        "health_status": (
            "not_applicable (--no-judge: no judge responses to assess)" if skip_judge
            else ("collected" if judge_health else "NOT COLLECTED")
        ),
    }

    # D3: the cost block. `total_cost_usd` on the aggregate is null whenever
    # this says anything other than "priced"; the number that does exist is a
    # lower bound and is named as one.
    cost_block: dict[str, Any] = {
        "confidence": cost_confidence,
        "unpriced_calls": unpriced_calls,
        "total_cost_usd_lower_bound": cost_lower_bound_usd,
        "warnings": sorted(set(cost_warnings or [])),
        # B5: why a total does not exist, in words, when the reason is not
        # "an unpriced model". Today the other reason is a CRASHED document:
        # it spent real money and then contributed no row total.
        "incomplete_reasons": list(cost_incomplete_reasons or []),
        # The note must describe THIS run's actual reason for having no total.
        # It used to be a static lookup on `cost_confidence`, so a run whose
        # only problem was a crashed document read "at least one LLM call had
        # NO verified rate row" beside `unpriced_calls: 0` — a confident,
        # specific, wrong explanation, which is worse than a vague one because
        # it sends the reader to fix the price book.
        "note": _cost_note(cost_confidence, unpriced_calls, cost_incomplete_reasons),
    }

    blockers: list[str] = []
    warnings: list[str] = []

    if skip_judge:
        blockers.append(
            f"judge_skipped: {', '.join(JUDGE_CRITERIA)} were NOT scored — "
            f"{judge_weight:.2f} of 1.00 rubric weight is missing from every "
            f"score in this file. Scores are NOT comparable to judged runs."
        )
    if not git["sha"]:
        blockers.append(f"git_sha_unknown: {git['unavailable_reason']}")
    elif git["dirty"] is True:
        blockers.append(
            f"worktree_dirty: produced from uncommitted code; sha "
            f"{git['sha_short']} does not describe what ran"
        )
    elif git["dirty"] is None:
        blockers.append(
            f"worktree_state_unknown: cannot prove sha {git['sha_short']} is what ran "
            f"({git['unavailable_reason']})"
        )
    # D6: a judged run whose judge integrity gate did not pass, or was never
    # assessed, cannot have its faithfulness column quoted.
    if not skip_judge:
        if judge_health is None:
            blockers.append(
                "judge_health_not_collected: llm_judge.judge_health_report() was "
                "not run for this scorecard, so the share of judge responses "
                "that carried a complete schema is unknown"
            )
        elif not judge_health.get("passed"):
            blockers.append(
                "judge_degraded: "
                f"{judge_health.get('n_faithfulness_schema_complete')}/"
                f"{judge_health.get('n_faithfulness_responses')} faithfulness "
                f"responses were schema-complete "
                f"({judge_health.get('faithfulness_schema_complete_fraction')} < "
                f"{judge_health.get('min_complete_fraction')}); the faithfulness "
                f"column is not citable"
            )
    # D2: a calibration RECORD is not a calibration PASS. Each failure mode
    # gets its own blocker so the fix is unambiguous.
    cal_status = calibration["status"]
    if not calibration["calibrated"]:
        if cal_status == "never_calibrated":
            blockers.append(
                "judge_never_calibrated: no human-vs-judge kappa exists, so the "
                f"{judge_weight:.2f}-weight judge criteria are unvalidated"
            )
        elif cal_status == "kappa_not_a_number":
            blockers.append(
                "judge_calibration_degenerate: a calibration record carries a "
                "non-numeric kappa (NaN — a degenerate calibration set, e.g. every "
                "human rating identical). That is not a pass and not a number"
            )
        elif cal_status == "kappa_below_gate":
            blockers.append(
                f"judge_calibration_below_gate: worst recorded kappa "
                f"{calibration['kappa']} < {calibration['kappa_gate']} "
                f"(KAPPA_GATE_PUBLISHABLE). The record exists; it does not pass"
            )
        elif cal_status == "missing_criteria":
            blockers.append(
                f"judge_calibration_missing_criteria: no calibration record for "
                f"{calibration['criteria_missing']}; a kappa for "
                f"{calibration['criteria_with_records']} says nothing about them"
            )
        else:  # pragma: no cover - defensive: a new status must still block
            blockers.append(f"judge_not_calibrated: {cal_status}")
    elif cal_status != "calibrated":
        warnings.append(f"judge_calibration_{cal_status}")
    if rates["status"] == "loaded_without_verified_on":
        blockers.append(f"rate_table_unverified: {rates['note']}")
    elif rates["status"] == "empty":
        blockers.append(f"rate_table_empty: {rates['note']}")
    elif rates["status"].startswith("unreadable"):
        blockers.append(f"rate_table_unreadable: {rates['status']}")
    elif rates["status"] == "loaded_embedded_fallback":
        warnings.append(f"rate_table_embedded_fallback: {rates['note']}")
    # D1: attempted-and-lost is not the same as never-attempted, and neither
    # of them is coverage. Both are named.
    if corpus["n_failed"]:
        blockers.append(
            f"failed_docs: {corpus['n_failed']} of "
            f"{corpus['n_failed'] + corpus['n_scored']} attempted documents "
            f"RAISED and contributed no score: {corpus['docs_failed']}. Every "
            f"aggregate in this file describes the {corpus['n_scored']} that "
            f"survived — a document that crashes the pipeline is not a document "
            f"that scored the mean"
        )
    if corpus["n_scored"] < corpus["n_available"]:
        blockers.append(
            f"partial_corpus: scored {corpus['n_scored']} of {corpus['n_available']} "
            f"documents ({corpus['coverage_fraction']:.0%}); the mean describes the "
            f"subset, not the corpus"
        )
    # D3: an unpriced call must not be able to read as a free call.
    if cost_confidence == "unknown":
        blockers.append(f"cost_confidence_unknown: {cost_block['note']}")
    elif unpriced_calls:
        blockers.append(
            f"unpriced_calls: {unpriced_calls} LLM call(s) had no verified rate "
            f"row, so aggregate.total_cost_usd is null and only a lower bound "
            f"(${cost_lower_bound_usd}) exists. {cost_block['note']}"
        )
    # B5: money was spent that no total can account for. Blocking, not a
    # warning: this is the exact shape of "a crashier arm reads as cheaper",
    # and a bake-off decision made on it is a wrong decision.
    for reason in cost_incomplete_reasons or []:
        blockers.append(f"cost_incomplete: {reason}")
    for w in sorted(set(cost_warnings or [])):
        warnings.append(f"cost_warning: {w}")
    # D4 / B8: an arm label that cannot be tied to a model set. Either proof
    # will do — a cost_tier the loop can map, or explicit namespaced ids —
    # because both name the two models the label stands for. Neither is a
    # blocker; the `arm_model_mismatch` check below is what makes the chosen
    # proof binding.
    if arm is not None and not (
        arm_block.get("arm_tier_declared") or arm_block.get("arm_models_declared")
    ):
        blockers.append(
            f"arm_declares_no_cost_tier: --arm {arm!r} resolved from "
            f"{arm_block.get('arms_config_path')} but names neither a cost_tier nor "
            f"an explicit namespaced extract/compose pair, so the models were taken "
            f"from each document / the .env default and cannot be attributed to the "
            f"arm label"
        )
    # B1/B4: the contradiction that must be self-detecting. `arm.extract_model`
    # is what config says ran; `observed_models_used` is what the loop reports
    # having called. The gate's scorecards had those two disagreeing — a
    # double-namespaced id on the provenance line, the truth underneath — and
    # nothing noticed. Now a disagreement on either axis voids the run:
    #
    #   arm_model_mismatch      the ARM DECLARED models that did not run. This
    #                           is the trap that "just define the flag" opens:
    #                           validate_arm passes, the run executes the .env
    #                           defaults, and the scorecard wears the arm's
    #                           label. It cannot survive this check.
    #   provenance_model_mismatch  the RESOLVED provenance line disagrees with
    #                           what ran, i.e. the scorecard contradicts itself.
    observed_requested = sorted(
        {m for m in (_requested_model_id(x) for x in observed_models) if m}
    )
    declared_pair = sorted(
        {m for m in (arm_block.get("declared_extract"), arm_block.get("declared_compose")) if m}
    )
    if declared_pair and observed_requested and set(observed_requested) != set(declared_pair):
        blockers.append(
            f"arm_model_mismatch: --arm {arm!r} declares {declared_pair} in "
            f"{arm_block.get('arms_config_path')}, but the models actually called "
            f"were {observed_requested}. The run executed models this arm did not "
            f"name — every number in this file belongs to a different arm than its "
            f"label. (Explicit-model arms must be applied via "
            f"loop.explicit_model_routing(); see bench/cli.py::cmd_run.)"
        )
    # A CRASHED document is a partial observation: it may have billed extract
    # and never reached compose, so equality would fire spuriously on every
    # run that lost a document. A subset check is the strongest claim the
    # evidence supports — and it still catches the thing that matters, a
    # crashed document having billed a model the arm never named.
    partial_observed = sorted(
        {m for m in (_requested_model_id(x) for x in (observed_models_partial or [])) if m}
    )
    stray = sorted(set(partial_observed) - set(declared_pair)) if declared_pair else []
    if stray:
        blockers.append(
            f"arm_model_mismatch: --arm {arm!r} declares {declared_pair}, but a "
            f"document that CRASHED had already billed {stray}. Money was spent "
            f"on models this arm did not name"
        )
    resolved_pair = sorted(
        {m for m in (models.get("extract_model"), models.get("compose_model")) if m}
    )
    if resolved_pair and observed_requested and set(observed_requested) != set(resolved_pair):
        blockers.append(
            f"provenance_model_mismatch: this file's own arm line says "
            f"extract={models.get('extract_model')} compose={models.get('compose_model')}, "
            f"but the models actually called were {observed_requested}. A scorecard "
            f"that contradicts itself is not evidence, whichever half is right"
        )
    # B4 specifically: a double-namespaced id matches no rate-book key, so it
    # can never be checked against a price. Name it rather than leaving a
    # reader to notice the two colons.
    for label, value in (
        ("extract_model", models.get("extract_model")),
        ("compose_model", models.get("compose_model")),
        *((f"observed:{m}", m) for m in observed_requested),
    ):
        if isinstance(value, str) and value.count(":") > 1:
            blockers.append(
                f"double_namespaced_model_id: arm.{label} is {value!r} — two "
                f"provider prefixes. It matches no key in the rate book, so the "
                f"provenance line names a model that cannot be priced or looked up"
            )
    unknown_tiers = sorted({t for t in effective_tiers.values() if t not in tier_models})
    if unknown_tiers:
        blockers.append(
            f"unknown_cost_tier: {unknown_tiers} are not in loop.COST_TIER_MODELS "
            f"({sorted(tier_models)}), so `_resolve_deployments` silently fell back "
            f"to the .env defaults; the model labels on this scorecard are not the "
            f"models those documents ran"
        )
    # A None budget is only a problem when we could not READ it. A judge
    # budget that is legitimately per-document is None-by-design, and its
    # policy + observed range are recorded instead.
    for key, src_key in (
        ("extract_body_budget_tokens", "extract_body_budget_source"),
        ("compose_body_budget_tokens", "compose_body_budget_source"),
        ("judge_source_budget_tokens", "judge_source_budget_source"),
    ):
        if truncation[key] is None and str(truncation[src_key]).startswith("unavailable"):
            warnings.append(
                f"truncation_constant_unresolved: {key} ({truncation[src_key]})"
            )
    if single_tier is None:
        warnings.append(
            "mixed_cost_tiers: documents ran under different cost tiers; the "
            "suite mean mixes models"
        )
    if trials < 3:
        warnings.append(
            f"single_pass_scoring: trials={trials}; measured per-doc judge noise "
            f"floor is ≈0.067, so per-doc deltas below that are not signal"
        )
    if not skip_judge and observed_models and judge_ids["model"]:
        judge_bare = judge_ids["model"].split(":", 1)[-1]
        if any(judge_bare == m or judge_bare in m for m in observed_models):
            blockers.append(
                f"self_judging: judge model {judge_ids['model']} also generated the "
                f"outputs it graded (observed generator models: {sorted(set(observed_models))})"
            )

    return {
        "provenance_version": PROVENANCE_VERSION,
        "complete": not blockers,
        "citable": not blockers,
        "blockers": blockers,
        "warnings": warnings,
        "code": {
            "git_sha": git["sha"],
            "git_sha_short": git["sha_short"],
            "git_dirty": git["dirty"],
            "git_source": git["source"],
            "git_unavailable_reason": git["unavailable_reason"],
            "pipeline_version": settings.pipeline_version,
            "schema_version": settings.schema_version,
            "python": platform.python_version(),
        },
        "arm": {
            **arm_block,
            "cost_tier_resolved": single_tier,
            "cost_tier_source": (
                "--arm" if (arm and arm_block.get("cost_tier"))
                else "per-document cost_tier / settings.default_cost_tier"
            ),
            "cost_tier_by_doc": effective_tiers,
            "settings_default_cost_tier": settings.default_cost_tier,
            **models,
            # What the loop reported calling, verbatim (compose keeps its
            # `requested->actual` form, which is how a vendor-side alias swap
            # stays visible)...
            "observed_models_used": sorted(set(observed_models)),
            # ...and the same list reduced to the ids that were REQUESTED and
            # namespaced, which is the form the three checks above compare.
            # Published so a reader can redo the comparison by eye.
            "observed_models_requested": observed_requested,
            # Models a CRASHED document had already billed. Real spend with no
            # completed row behind it; recorded so a failed run is not a blank
            # in the model column.
            "observed_models_billed_on_failed_docs": partial_observed,
            "arm_models_declared_ids": declared_pair,
            "arm_models_match_observed": (
                None if not (declared_pair and observed_requested)
                else set(declared_pair) == set(observed_requested)
            ),
            "provenance_matches_observed": (
                None if not (resolved_pair and observed_requested)
                else set(resolved_pair) == set(observed_requested)
            ),
        },
        "judge": judge_block,
        "rates": rates,
        "cost": cost_block,
        "truncation": truncation,
        "corpus": corpus,
        "execution": {
            "trials": trials,
            "concurrency": concurrency,
            "started_at": started.isoformat(),
            "finished_at": finished.isoformat(),
            "duration_seconds": round((finished - started).total_seconds(), 2),
            "argv": sys.argv[1:],
        },
    }


def _strip_non_finite(obj: Any, path: str = "$") -> tuple[Any, list[str]]:
    """Replace every NaN/Infinity with null, and report where they were.

    `json.dumps` writes `float('nan')` as a bare `NaN`, which strict JSON
    parsers (jq, Go, most JS) reject outright — so a scorecard containing one
    is unreadable to some consumers and silently a float to others. Both ends
    of that produce a number nobody can defend. Everything non-finite becomes
    `null`, and every replacement is surfaced as a citability blocker rather
    than quietly swallowed: a value that had to be erased at serialisation
    time is a defect, not a formatting detail."""
    found: list[str] = []
    if isinstance(obj, dict):
        out_d: dict[Any, Any] = {}
        for k, v in obj.items():
            child, hits = _strip_non_finite(v, f"{path}.{k}")
            out_d[k] = child
            found.extend(hits)
        return out_d, found
    if isinstance(obj, (list, tuple)):
        out_l: list[Any] = []
        for i, v in enumerate(obj):
            child, hits = _strip_non_finite(v, f"{path}[{i}]")
            out_l.append(child)
            found.extend(hits)
        return out_l, found
    if isinstance(obj, float) and not math.isfinite(obj):
        return None, [f"{path}={obj!r}"]
    return obj, found


def _crit_to_json(c: CriterionResult) -> dict[str, Any]:
    return {
        "name": c.name,
        "score": c.score,
        "weight": c.weight,
        "weighted": round(c.weighted, 4),
        "notes": c.notes,
        "passed": c.passed,
        "details": c.details,
    }


def _ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def _sum_unpriced_calls(results: list[GenerateResult]) -> int | None:
    """Total unpriced LLM calls across trials, or None if unknowable.

    D3. `GenerationStats.unpriced_calls` counts ledger entries whose model had
    no verified rate row; those entries carry `cost_usd=None` and therefore
    add nothing to `cost_usd`. Returning 0 for a result that does not expose
    the field would turn "we don't know" into "all good", which is the exact
    substitution this whole module exists to block — so a single result
    missing the field poisons the whole row to None."""
    total = 0
    for r in results:
        value = getattr(getattr(r, "generation", None), "unpriced_calls", None)
        if not isinstance(value, int) or isinstance(value, bool):
            return None
        total += value
    return total


def _trial_cost_values(results: list[GenerateResult]) -> list[float | None]:
    """Per-trial `generation.cost_usd`, rounded, with None passed through.

    Bake-off (task #7). `GenerationStats.cost_usd` is `float | None`: None is
    the ONLY value a run containing an unpriceable call may carry, because a
    partial sum quoted as a total is arbitrarily far below the invoice. So
    `round(g.generation.cost_usd, 6)` — which is what this file used to do in
    two places — raises `TypeError` on exactly the runs where the number
    matters most. Rendering None as null is the honest answer; a reader who
    wants a number reads `trial_cost_lower_bounds_usd` and knows it is a
    floor."""
    out: list[float | None] = []
    for r in results:
        value = getattr(getattr(r, "generation", None), "cost_usd", None)
        out.append(round(float(value), 6) if isinstance(value, (int, float)) and not isinstance(value, bool) else None)
    return out


def _trial_cost_lower_bounds_usd(results: list[GenerateResult]) -> list[float | None]:
    """Per-trial `generation.cost_lower_bound_usd` (priced entries only).

    Bake-off (task #7). Always populated on a real `GenerationStats` (a model
    validator backfills it from the ledger), so a None here means the object
    did not come from this pipeline — reported as null rather than 0.0, since
    "we didn't measure" and "it was free" are different claims."""
    out: list[float | None] = []
    for r in results:
        gen = getattr(r, "generation", None)
        value = getattr(gen, "cost_lower_bound_usd", None)
        if value is None:
            # Legacy/foreign object with no floor field: a fully-priced
            # cost_usd IS its own floor. Anything else is unknowable.
            value = getattr(gen, "cost_usd", None)
        out.append(round(float(value), 6) if isinstance(value, (int, float)) and not isinstance(value, bool) else None)
    return out


def _sum_optional(values: list[float | None]) -> float | None:
    """Sum, or None if ANY element is None.

    Bake-off (task #7). This is the "poison, don't paper over" rule in three
    lines: one unknown trial makes the multi-trial total unknown. `sum()` with
    a None in the list raises TypeError, and in this runner that TypeError was
    swallowed by the per-document `except Exception` — turning a pricing
    metadata gap into "every document failed"."""
    if any(v is None for v in values):
        return None
    return round(sum(float(v) for v in values), 6)  # type: ignore[arg-type]


def _sum_lower_bounds(values: list[float | None]) -> float | None:
    """Floor across trials: None only if NOTHING is known.

    Bake-off (task #7). Unlike a total, a floor degrades gracefully — an
    unknown trial contributes an unknown non-negative amount, so the sum of
    the known trials is still a true lower bound. It is only None when no
    trial reported a floor at all, i.e. when we have no evidence to floor
    with."""
    known = [float(v) for v in values if v is not None]
    if not known:
        return None
    return round(sum(known), 6)


def _error_row_cost(exc: BaseException, done: list[GenerateResult]) -> dict[str, Any]:
    """The cost fields for a document that RAISED (B5).

    Reproduced defect: `openai:gpt-4.1-mini` on `faq_billing` crashed on
    schema validation (`entities[4].type='email'` not in the enum) AFTER two
    paid calls. The row came out
    `cost_usd=null, cost_lower_bound_usd=null, cost_confidence=null,
    unpriced_calls=null` and the aggregate came out
    `total_cost_usd=0, total_cost_usd_confidence="priced"`. Real money, spent,
    published as $0.00 with full confidence — and since arms differ in crash
    rate, a CRASHIER arm reads as a CHEAPER one. That is the same defect class
    the nullable-cost work closed for UNPRICED rows, still live for ERROR rows.

    Three rules, in the order that matters:

      1. `cost_usd` is ALWAYS null on an error row. The document did not
         finish, so its total is not merely unknown-to-us, it does not exist.
         There is no input for which this returns a float.
      2. The FLOOR is real and is published: the calls billed before the
         crash, taken from the ledger `loop.run_loop` attaches to the
         exception, plus any trials that completed before the failing one.
      3. A missing ledger channel is `unknown`, not `$0.00`. An EMPTY ledger
         (the failure preceded the first billable call) is a known floor of
         zero; no ledger at all means nobody was counting. Collapsing those
         two is precisely how a crash comes to read as free.
    """
    from customgpt_indexer.agent.loop import has_partial_ledger, partial_ledger_of
    from customgpt_indexer.models import (
        ledger_priced_subtotal_usd,
        unpriced_entries,
    )

    floors: list[float] = []
    unpriced = 0
    tokens_in = tokens_out = 0
    warnings: list[str] = []
    billed_models: set[str] = set()
    ledger_known = True

    # Trials that completed before the failing one were paid for in full.
    for done_result in done:
        gen = getattr(done_result, "generation", None)
        floor = getattr(gen, "cost_lower_bound_usd", None)
        if isinstance(floor, (int, float)) and not isinstance(floor, bool):
            floors.append(float(floor))
        else:
            ledger_known = False
        n_unpriced = getattr(gen, "unpriced_calls", None)
        if isinstance(n_unpriced, int) and not isinstance(n_unpriced, bool):
            unpriced += n_unpriced
        else:
            ledger_known = False
        tokens_in += int(getattr(gen, "tokens_in", 0) or 0)
        tokens_out += int(getattr(gen, "tokens_out", 0) or 0)
        warnings.extend(str(w) for w in (getattr(gen, "warnings", None) or []))

    if has_partial_ledger(exc):
        entries = partial_ledger_of(exc)
        try:
            floors.append(float(ledger_priced_subtotal_usd(entries)))
            unpriced += len(unpriced_entries(entries))
            tokens_in += sum(int(e.tokens_in or 0) for e in entries)
            tokens_out += sum(int(e.tokens_out or 0) for e in entries)
            # Which models were BILLED before the crash. Without this a
            # crashed arm run records no model at all against real spend —
            # the same provenance hole, one level down. Kept apart from
            # `models_used` because it is a PARTIAL observation: compose may
            # never have been reached, so it is checked against the arm's
            # declaration as a subset, not as an equality.
            #
            # BILLABLE ROWS ONLY, keyed on `rate_id` — the namespaced
            # price-book key, which is `None` for the deterministic steps.
            # The first cut of this used `f"{provider}:{model}"` over every
            # row and so reported `none:(skipped: deterministic (regex +
            # tokenizer, no LLM))` as a model the arm had billed, which fired
            # a FALSE `arm_model_mismatch` on a live run. A spurious blocker
            # is the same defect as a spurious pass: a confident wrong
            # statement, and one that trains readers to ignore blockers.
            billed_models.update(
                e.rate_id
                or (f"{e.provider}:{e.model}" if e.provider and e.model else "")
                for e in entries
                if getattr(e, "cost_confidence", None) != "not_billable"
            )
            billed_models.discard("")
        except Exception as pricing_error:  # never lose the original failure
            log.warning("could not price the partial ledger: %s", pricing_error)
            ledger_known = False
        ledger_source = "loop.run_loop partial ledger (attached to the exception)"
    else:
        ledger_known = False
        ledger_source = (
            "UNAVAILABLE — the exception carried no cost ledger, so the money "
            "spent before the failure is unknown (not zero)"
        )

    lower_bound = round(sum(floors), 6) if ledger_known else None
    if ledger_known:
        warnings.append(
            f"error_row_partial_spend: this document CRASHED after spending at "
            f"least ${lower_bound:.6f}. Its total cost does not exist and is "
            f"null; the floor is what the ledger proves was billed before the "
            f"failure."
        )
    else:
        warnings.append(
            "error_row_cost_unknown: this document CRASHED and its spend could "
            "not be reconstructed. Neither a total nor a floor exists — do not "
            "read the absence as $0.00."
        )

    return {
        "cost_usd": None,
        "cost_lower_bound_usd": lower_bound,
        "cost_confidence": "lower_bound" if ledger_known else "unknown",
        "unpriced_calls": unpriced if ledger_known else None,
        "cost_warnings": sorted(set(warnings)),
        "cost_ledger_source": ledger_source,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "models_used": sorted(
            {m for g in done for m in getattr(getattr(g, "generation", None), "models_used", [])}
        ),
        "models_billed": sorted(billed_models),
    }


async def _run_one(
    item: DatasetItem, *, skip_judge: bool, with_hhem: bool = False,
) -> tuple[GenerateResult, list[CriterionResult]]:
    log.info("Running doc_id=%s", item.doc_id)
    gen_result = await run_loop(item.payload)

    try:
        schema = score_schema_validity(gen_result)
        det = all_deterministic(item, gen_result)
        judged = [] if skip_judge else await all_judged(item, gen_result)
        # B3: HHEM is deterministic and free of vendors, but costs ~6 min/doc,
        # so it is OPT-IN here and runnable post-hoc via `bench hhem` (see
        # `score_hhem_posthoc`). Weight 0.0 — it never moves `weighted_total`.
        diagnostics: list[CriterionResult] = []
        if with_hhem:
            from customgpt_indexer.bench.scorers.hhem import all_hhem
            diagnostics = all_hhem(item, gen_result)
    except BaseException as exc:
        # B5: generation already happened and was BILLED. A scorer failure
        # must not erase the money — hand the ledger to the same channel a
        # loop-side crash uses, so the row can still publish its floor.
        from customgpt_indexer.agent.loop import attach_partial_ledger
        attach_partial_ledger(exc, list(gen_result.generation.ledger))
        raise

    return gen_result, [schema, *det, *judged, *diagnostics]


def _aggregate_trials(
    trial_criteria: list[list[CriterionResult]],
) -> tuple[list[CriterionResult], dict[str, dict[str, float]]]:
    """Aggregate criteria across trials → (mean_criteria, per_criterion_stats).

    Mean criteria use the same name/weight as trial-1; score is mean across
    trials; details merge as a list. Stats track {mean, std, min, max, n}
    so noise floor is observable per criterion."""
    import statistics
    if not trial_criteria:
        return [], {}
    n_trials = len(trial_criteria)
    if n_trials == 1:
        # Cheap path — no stats needed.
        only = trial_criteria[0]
        stats = {c.name: {"mean": c.score, "std": 0.0, "min": c.score, "max": c.score, "n": 1}
                 for c in only}
        return only, stats

    # Group by criterion name across trials.
    by_name: dict[str, list[CriterionResult]] = {}
    for trial in trial_criteria:
        for c in trial:
            by_name.setdefault(c.name, []).append(c)

    aggregated: list[CriterionResult] = []
    stats: dict[str, dict[str, float]] = {}
    for name, runs in by_name.items():
        scores = [c.score for c in runs]
        mean = statistics.fmean(scores)
        std = statistics.pstdev(scores) if len(scores) > 1 else 0.0
        first = runs[0]
        aggregated.append(CriterionResult(
            name=name,
            score=round(mean, 4),
            weight=first.weight,
            notes=f"n_trials={len(runs)} mean={mean:.4f} std={std:.4f}",
            details={
                "trial_scores": scores,
                "trial_notes": [c.notes for c in runs],
                "first_trial_details": first.details,
            },
        ))
        stats[name] = {
            "mean": round(mean, 4),
            "std": round(std, 4),
            "min": round(min(scores), 4),
            "max": round(max(scores), 4),
            "n": len(runs),
        }
    return aggregated, stats


async def run_dataset(
    dataset_root: Path,
    out_dir: Path,
    *,
    tag: str,
    skip_judge: bool = False,
    only_doc_ids: list[str] | None = None,
    concurrency: int = 2,
    trials: int = 1,
    arm: str | None = None,
    hhem: bool = False,
) -> dict[str, Any]:
    """`trials > 1` runs each doc N times and reports mean+std per criterion.
    Use 3-5 for an "official" baseline (cuts judge noise floor by ~1/√N);
    use 1 (default) for fast dev iteration.

    `arm` (Stage 0) names an experiment arm from `config/arms.yaml`, falling
    back to a bare cost-tier id when that file does not exist yet. When it
    resolves to a cost tier, that tier is forced onto every document so the
    arm label on the scorecard is the arm that actually ran.

    Raises `SystemExit` for an unresolvable `--arm` (before spending money),
    and `JudgeIntegrityError` from `assert_judge_health()` on a judged run
    whose judge responses were too degraded to cite — the latter only AFTER
    scorecard.json has been written, so the artefact of a paid run always
    survives. The scorecard itself is never lost to a provenance failure.

    `hhem` (B3) scores the zero-weight `hhem_faithfulness` diagnostic INLINE.
    It is off by default and should usually stay off: HHEM costs minutes per
    document (~6 on a long one), which is ~14 hours for a 9-arm x 16-doc
    sweep. It needs only (source_text, init_md) and both are persisted per
    document, so the cheap path is to run the sweep without it and compute the
    diagnostic afterwards with `score_hhem_posthoc` / `bench hhem --tag`,
    once, over the saved outputs."""
    all_items = load_dataset(dataset_root)
    items = list(all_items)
    if only_doc_ids:
        items = [i for i in items if i.doc_id in set(only_doc_ids)]
    if not items:
        raise SystemExit(f"no dataset items in {dataset_root}")

    # Resolve the arm BEFORE spending money: an unknown --arm is a hard error
    # here, not a silent fallback to the default models under a wrong label.
    arm_block = _resolve_arm(arm)
    arm_tier = arm_block.get("cost_tier")
    if arm_tier:
        from customgpt_indexer.models import CostTier
        try:
            tier_value: Any = CostTier(arm_tier)
        except ValueError as e:
            # D4. This used to log a warning and pass the raw string through,
            # at which point `loop._resolve_deployments` fell back to the .env
            # default models and the run published their results under this
            # arm's label. `_resolve_arm` now rejects tiers the loop cannot
            # map, so reaching here means COST_TIER_MODELS and CostTier have
            # drifted apart — still a mislabelling, still fatal, still before
            # any money is spent.
            raise SystemExit(
                f"--arm {arm!r} declares cost_tier {arm_tier!r}, which is in "
                f"loop.COST_TIER_MODELS but is not a models.CostTier value "
                f"({[t.value for t in CostTier]}). Those two must agree or the "
                f"scorecard's model labels are not the models that ran."
            ) from e
        items = [
            i.model_copy(update={"payload": i.payload.model_copy(update={"cost_tier": tier_value})})
            for i in items
        ]
    # What tier each document will ACTUALLY run under, per-doc, so a mixed run
    # can never be reported under one model label.
    effective_tiers: dict[str, str] = {
        i.doc_id: str(
            getattr(i.payload.cost_tier, "value", i.payload.cost_tier)
            or settings.default_cost_tier
        )
        for i in items
    }

    run_dir = _ensure_dir(out_dir / tag)
    outputs_dir = _ensure_dir(run_dir / "outputs")
    judge_dir = _ensure_dir(run_dir / "judge_responses")

    # D6: the judge-health accumulator is a module-level singleton, so without
    # this a second run in the same process would inherit the first run's
    # responses and report a health figure that is not about this run.
    if not skip_judge:
        from customgpt_indexer.bench.scorers.llm_judge import reset_judge_health
        reset_judge_health()

    sem = asyncio.Semaphore(concurrency)
    started = datetime.now(tz=UTC)

    async def runner(item: DatasetItem) -> dict[str, Any]:
        async with sem:
            # B5: declared OUTSIDE the try so the error path can still see the
            # trials that completed before the failing one. Money they spent is
            # money spent.
            all_trial_criteria: list[list[CriterionResult]] = []
            all_trial_results: list[GenerateResult] = []
            try:
                # Multi-trial: run N times sequentially per item (sharing the
                # outer concurrency semaphore so we don't blow rate limits).
                # `_run_one` is a documented monkeypatch seam — a dozen tests
                # replace it with a two-kwarg stub. `with_hhem` is therefore
                # passed only when it is actually ON: a run that does not want
                # HHEM must not break every existing double, and a run that
                # DOES want it fails loudly against a stub that cannot do it,
                # rather than quietly producing a scorecard with no HHEM
                # column while `--hhem` was on the command line.
                hhem_kwargs: dict[str, Any] = {"with_hhem": True} if hhem else {}
                for trial_idx in range(max(1, trials)):
                    gr, cr = await _run_one(
                        item, skip_judge=skip_judge, **hhem_kwargs,
                    )
                    # CN1 / kimi-k2.6: an EMPTY artefact is an error row, not
                    # a low-scoring one. `loop.run_loop` already refuses to
                    # return one, so in a live run this never fires — it is
                    # here because `_run_one` is a documented monkeypatch seam
                    # and because a result can arrive from a cache written
                    # before that gate existed. Without it, the runner would
                    # happily score `init_md_token_count: 0` as `status: "ok"`
                    # (11 of 16 rows in bench/runs/cn1_a13-kimik26).
                    #
                    # Raised BEFORE the append, with this trial's ledger on the
                    # exception, so the shape matches a loop-side raise
                    # exactly: `_error_row_cost` reads the completed trials
                    # from `all_trial_results` and the failing trial's spend
                    # from the exception, with no double count and no lost
                    # floor. Falling through to `except Exception` below is
                    # what makes the row `status: "error"`, keeps it out of
                    # `mean_score`, and poisons `total_cost_usd` — the
                    # existing machinery, reused rather than reinvented.
                    try:
                        assert_result_artifact_nonempty(gr)
                    except Exception as empty_exc:
                        from customgpt_indexer.agent.loop import (
                            attach_partial_ledger,
                        )
                        attach_partial_ledger(
                            empty_exc,
                            list(
                                getattr(
                                    getattr(gr, "generation", None), "ledger", None,
                                )
                                or []
                            ),
                        )
                        raise
                    all_trial_criteria.append(cr)
                    all_trial_results.append(gr)
                    # F3: persist EACH trial's init_md for auditability so
                    # reported scores match observable artifacts.
                    if trials > 1:
                        (outputs_dir / f"{item.doc_id}__trial{trial_idx + 1}.json").write_text(
                            gr.model_dump_json(indent=2), encoding="utf-8",
                        )
                criteria, trial_stats = _aggregate_trials(all_trial_criteria)
                gen_result = all_trial_results[-1]  # representative — also written below
                total_tokens_in_across = sum(g.generation.tokens_in for g in all_trial_results)
                total_tokens_out_across = sum(g.generation.tokens_out for g in all_trial_results)
                # D3: the cost ledger raises on an unknown model and records
                # `cost_usd=None, cost_confidence="unpriced"` rather than
                # inventing a rate. Carrying `unpriced_calls` up to the row is
                # what stops an incomplete figure from reading as "cheap".
                # A pipeline that does not report the field at all is
                # `unknown`, NOT zero: absence of evidence is not evidence.
                row_unpriced = _sum_unpriced_calls(all_trial_results)
                # Bake-off (task #7) — the missed half of the D1 cost-ledger
                # handoff. `GenerationStats.cost_usd` became `float | None`,
                # and None is guaranteed whenever the run held >= 1 unpriceable
                # call; a float there PROVES the run was fully priced. This
                # site still did `sum(g.generation.cost_usd for ...)`, which
                # raises TypeError ("unsupported operand type(s) for +: 'float'
                # and 'NoneType'") the moment any model is unpriced. Worse, the
                # enclosing `except Exception` converted that into
                # `{"status": "error", "weighted_total": 0.0}` for EVERY
                # document — a benchmark reporting total failure for a pricing
                # metadata reason. So: the floor is a sum of floors (always a
                # true lower bound), and the total is a sum of totals that goes
                # None the instant any part of it is unknown.
                trial_costs = _trial_cost_values(all_trial_results)
                trial_lower_bounds = _trial_cost_lower_bounds_usd(all_trial_results)
                # F3: cost aggregates span ALL trials, not just the last.
                row_cost_lower_bound = _sum_lower_bounds(trial_lower_bounds)
                total_cost_across_trials = (
                    None if row_unpriced != 0 else _sum_optional(trial_costs)
                )
                row_cost_confidence = (
                    "unknown" if row_unpriced is None
                    else (
                        # unpriced_calls == 0 but the totals still don't add up
                        # (a foreign/legacy result object): say unknown out
                        # loud rather than publish a number we cannot stand on.
                        ("priced" if total_cost_across_trials is not None else "unknown")
                        if row_unpriced == 0 else "lower_bound"
                    )
                )
                row_cost_warnings = sorted({
                    str(w)
                    for g in all_trial_results
                    for w in (getattr(g.generation, "warnings", None) or [])
                })
            except Exception as e:
                log.exception("doc_id=%s FAILED", item.doc_id)
                # B5: an error row now carries its PARTIAL LEDGER. Before this
                # it carried nulls, and the aggregate turned those nulls into
                # `total_cost_usd: 0` with confidence `"priced"` — a crashed
                # document publishing that it cost nothing, after paid calls.
                return {
                    "doc_id": item.doc_id,
                    "status": "error",
                    "error": str(e),
                    "criteria": [],
                    "weighted_total": 0.0,
                    "passed_doc_gate": False,
                    "trial_stats": {},
                    "trials_completed": len(all_trial_results),
                    "trials": trials,
                    **_error_row_cost(e, all_trial_results),
                }

            # F10 fix: when trials > 1, the prior code wrote ONLY the last
            # trial's GenerateResult to <doc_id>.json — but the row's costs,
            # criteria, and stats were aggregated across ALL trials. A reader
            # comparing the headline file to scorecard.json saw mismatched
            # numbers. Write a manifest instead so the headline file reflects
            # what the row actually represents.
            if trials > 1:
                manifest = {
                    "doc_id": item.doc_id,
                    "trials": trials,
                    "trial_files": [
                        f"{item.doc_id}__trial{i + 1}.json" for i in range(trials)
                    ],
                    # Bake-off (task #7): nullable, same contract as the row.
                    # `null` in this list means that trial contained a call
                    # with no verified rate; the floor list is what a reader
                    # adds up, knowing it is a floor.
                    "trial_costs_usd": trial_costs,
                    "trial_cost_lower_bounds_usd": trial_lower_bounds,
                    "total_cost_usd": total_cost_across_trials,
                    "total_cost_usd_lower_bound": row_cost_lower_bound,
                    "cost_confidence": row_cost_confidence,
                    "unpriced_calls": row_unpriced,
                    "total_tokens_in": total_tokens_in_across,
                    "total_tokens_out": total_tokens_out_across,
                    "representative_trial": trials,  # 1-indexed; we keep last as representative
                    "note": (
                        "This is a multi-trial manifest. Per-trial GenerateResult "
                        "JSONs live in trial_files. Aggregate row-level stats "
                        "live in scorecard.json under rows[doc_id].trial_stats."
                    ),
                }
                (outputs_dir / f"{item.doc_id}.json").write_text(
                    json.dumps(manifest, indent=2), encoding="utf-8",
                )
            else:
                (outputs_dir / f"{item.doc_id}.json").write_text(
                    gen_result.model_dump_json(indent=2), encoding="utf-8",
                )
            for c in criteria:
                if c.name in {"faithfulness", "coverage"} and c.details:
                    (judge_dir / f"{item.doc_id}__{c.name}.json").write_text(
                        json.dumps(c.details, indent=2, default=str), encoding="utf-8",
                    )

            graded = [c for c in criteria if c.weight > 0]
            total = aggregate(graded)
            return {
                "doc_id": item.doc_id,
                "difficulty": item.gold.difficulty,
                "status": "ok",
                "criteria": [_crit_to_json(c) for c in criteria],
                "weighted_total": total,
                "passed_doc_gate": total >= DOC_GATE,
                "init_md_token_count": gen_result.init_md_token_count,
                # F3 fix: cost reflects ALL trials (was last-only); aggregated
                # cost in the suite total then matches what we actually spent.
                # D3 / Bake-off (task #7): this is the LEDGER SUM and it is
                # `null` whenever any call in the row could not be priced. It
                # is NEVER a partial sum — a float here proves the row was
                # fully priced. The floor lives in `cost_lower_bound_usd`, and
                # `cost_confidence` says which of the two you are allowed to
                # quote.
                "cost_usd": total_cost_across_trials,
                "cost_lower_bound_usd": row_cost_lower_bound,
                "cost_confidence": row_cost_confidence,
                "unpriced_calls": row_unpriced,
                "cost_warnings": row_cost_warnings,
                # Bake-off (task #7): nullable by contract — `null` means the
                # last trial contained an unpriceable call, not $0.00.
                "cost_usd_last_trial": gen_result.generation.cost_usd,
                "cost_lower_bound_usd_last_trial": trial_lower_bounds[-1],
                "tokens_in": total_tokens_in_across,
                "tokens_out": total_tokens_out_across,
                "duration_seconds": round(
                    (gen_result.generation.finished_at - gen_result.generation.started_at).total_seconds(), 2,
                ),
                "trials": trials,
                "trial_stats": trial_stats,
                # Bake-off (task #7): `round(None, 6)` is a TypeError, and the
                # `except Exception` above would have converted it into a bogus
                # error row. Nulls render as nulls; floors are a separate list.
                "trial_costs": trial_costs,
                "trial_cost_lower_bounds": trial_lower_bounds,
                # Stage 0: the tier this row was REQUESTED under, and the model
                # labels the loop reports it actually called. Config says what
                # should have run; `models_used` says what did.
                "cost_tier": effective_tiers.get(item.doc_id),
                "models_used": sorted(
                    {m for g in all_trial_results for m in g.generation.models_used}
                ),
            }

    rows = list(await asyncio.gather(*(runner(i) for i in items)))
    finished = datetime.now(tz=UTC)

    successful = [r for r in rows if r["status"] == "ok"]
    # D1: doc_id → error for every document that was attempted and raised.
    # These rows carry no criteria and no score; counting them as "scored" is
    # what let a mean over one document report 100% corpus coverage.
    failed_docs = {
        r["doc_id"]: str(r.get("error") or "unknown error")
        for r in rows if r["status"] != "ok"
    }

    # D3: the suite dollar figure. A run containing an unpriced call has no
    # total — only a floor — so `total_cost_usd` is null and the floor is
    # named `total_cost_usd_lower_bound`. Summing an unpriced call as $0.00
    # into a quotable total is how a model decision gets made on a number that
    # is arbitrarily far below the invoice.
    #
    # Bake-off (task #7): the floor is now summed from each row's
    # `cost_lower_bound_usd` (priced entries only, always populated), NOT from
    # `cost_usd` — which is `null` on exactly the rows that need a floor, and
    # would therefore have collapsed to 0.0 through the `or 0.0`, understating
    # the floor by the whole priced portion of every unpriced row.
    #
    # B5: the floor and the unpriced count now span EVERY row, not just the
    # successful ones. A document that crashed after two paid calls spent real
    # money; excluding it from the floor understates the run's cost by exactly
    # the amount the crashiest arm spends, which is the bake-off's worst
    # possible bias.
    errored = [r for r in rows if r["status"] != "ok"]
    floor_values: list[Any] = [r.get("cost_lower_bound_usd") for r in rows]
    floor_known = all(
        isinstance(v, (int, float)) and not isinstance(v, bool) for v in floor_values
    )
    cost_lower_bound = (
        round(sum(float(v) for v in floor_values), 4) if floor_known
        # Some row could not even report a floor. The floor over the rows that
        # CAN is still a true lower bound for the run — publish it, and let
        # `cost_confidence: unknown` carry the fact that it is incomplete.
        else round(sum(
            float(v) for v in floor_values
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        ), 4)
    )
    row_unpriced_values: list[Any] = [r.get("unpriced_calls") for r in rows]
    row_total_values: list[Any] = [r.get("cost_usd") for r in successful]
    total_unpriced: int | None
    if any(v is None for v in row_unpriced_values) or not floor_known:
        total_unpriced = None
        cost_confidence = "unknown"
    else:
        total_unpriced = sum(int(v) for v in row_unpriced_values)
        cost_confidence = "priced" if total_unpriced == 0 else "lower_bound"
    # B5: a run that lost documents has no total, whatever the surviving rows
    # add up to. `total_cost_usd` on a run with error rows is a sum over a
    # SUBSET of the work that was paid for, and it was being published under
    # the name of the whole.
    cost_incomplete_reasons: list[str] = []
    if errored:
        cost_incomplete_reasons.append(
            f"{len(errored)} document(s) "
            f"({', '.join(sorted(r['doc_id'] for r in errored))}) CRASHED after "
            f"spending real money, so no total for this run exists. "
            f"${cost_lower_bound} is a FLOOR that includes what those documents "
            f"billed before failing. A run with error rows is not comparable, on "
            f"cost, to one without: arms differ in crash rate, and a crashier arm "
            f"summing only its survivors reads as a cheaper arm."
        )
        if cost_confidence == "priced":
            cost_confidence = "lower_bound"
    # The quotable total: the sum of the row totals, and only when every row
    # HAS one. Derived from the rows rather than reusing the floor, so the
    # published total can never be a floor wearing a total's name.
    suite_total_cost: float | None = None
    if cost_confidence == "priced" and all(
        isinstance(v, (int, float)) and not isinstance(v, bool) for v in row_total_values
    ):
        suite_total_cost = round(sum(float(v) for v in row_total_values), 4)
    elif cost_confidence == "priced":
        # Rows claim zero unpriced calls yet cannot produce a total. Refuse to
        # publish a number and downgrade the label rather than quietly print
        # the floor under the total's key.
        cost_confidence = "unknown"
    suite_cost_warnings = sorted({
        w for r in rows for w in (r.get("cost_warnings") or [])
    })

    aggregate_block: dict[str, Any] = {
        "n": len(rows),
        "n_ok": len(successful),
        "n_error": len(rows) - len(successful),
        "mean_score": round(statistics.fmean(r["weighted_total"] for r in successful), 4) if successful else 0.0,
        "median_score": round(statistics.median(r["weighted_total"] for r in successful), 4) if successful else 0.0,
        "p10_score": round(
            statistics.quantiles((r["weighted_total"] for r in successful), n=10)[0], 4
        ) if len(successful) >= 10 else None,
        "doc_gate_pass_rate": (sum(1 for r in successful if r["passed_doc_gate"]) / len(successful))
        if successful else 0.0,
        # `null` is the honest value when any call went unpriced. Readers who
        # want the floor must ask for the floor by name.
        "total_cost_usd": suite_total_cost,
        "total_cost_usd_lower_bound": cost_lower_bound,
        "total_cost_usd_confidence": cost_confidence,
        "n_unpriced_calls": total_unpriced,
        "cost_warnings": suite_cost_warnings,
        # These aggregates describe the n_ok rows ONLY. n_error rows are in
        # provenance.corpus.docs_failed and in the `failed_docs` blocker.
        "mean_duration_seconds": round(
            statistics.fmean(r["duration_seconds"] for r in successful), 2,
        ) if successful else 0.0,
    }

    # D6: judge health for THIS run. Collected (not asserted) here so the
    # scorecard records the verdict even when it is bad; the assertion fires
    # below, after the file is on disk, so a paid run is never lost to its own
    # integrity gate. `--no-judge` never reaches either: with no responses
    # recorded the report reads `passed: False` and `assert_judge_health()`
    # raises, which would turn "the judge was deliberately off" into "the
    # judge failed".
    judge_health: dict[str, Any] | None = None
    if not skip_judge:
        try:
            from customgpt_indexer.bench.scorers.llm_judge import judge_health_report
            judge_health = judge_health_report()
        except Exception as e:  # provenance must never lose a paid run
            log.exception("judge_health_report() failed")
            judge_health = {"passed": False, "error": f"judge_health_report() raised: {e}"}

    # Stage 0: provenance is assembled from what actually ran (observed model
    # labels, the doc ids that produced a SCORE), never from intent.
    provenance = build_provenance(
        dataset_root=dataset_root,
        available_items=all_items,
        scored_doc_ids=[r["doc_id"] for r in successful],
        failed_docs=failed_docs,
        arm=arm,
        effective_tiers=effective_tiers,
        observed_models=[m for r in rows for m in r.get("models_used", [])],
        observed_models_partial=[
            m for r in rows if r["status"] != "ok" for m in r.get("models_billed", [])
        ],
        observed_judge_source_budgets=[
            c["details"]["source_token_budget"]
            for r in rows
            for c in r.get("criteria", [])
            if isinstance(c.get("details"), dict)
            and isinstance(c["details"].get("source_token_budget"), int)
        ],
        skip_judge=skip_judge,
        trials=trials,
        concurrency=concurrency,
        started=started,
        finished=finished,
        runs_root=out_dir,
        unpriced_calls=total_unpriced,
        cost_confidence=cost_confidence,
        cost_lower_bound_usd=cost_lower_bound,
        cost_warnings=suite_cost_warnings,
        cost_incomplete_reasons=cost_incomplete_reasons,
        judge_health=judge_health,
    )

    scorecard = {
        "run_id": f"run_{int(started.timestamp())}",
        "tag": tag,
        # B3: which diagnostics this run carries, stated rather than inferred
        # from whether a criterion happens to appear. `bench hhem --tag` fills
        # this in when it runs post-hoc.
        "hhem": {
            "status": "scored_inline" if hhem else "not_scored",
            "note": (
                "hhem_faithfulness was scored during the run (--hhem)." if hhem else
                "hhem_faithfulness was NOT scored. It is a zero-weight diagnostic "
                "costing minutes per document, so it is computed post-hoc over the "
                "saved outputs: `bench hhem --tag " + str(tag) + "`. Its absence "
                "means not-measured, never measured-and-fine."
            ),
        },
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "schema_version": settings.schema_version,
        "pipeline_version": settings.pipeline_version,
        # Stage 0: these two top-level keys are the .env DEFAULTS, which are
        # not necessarily the models that ran (a per-document or --arm cost
        # tier overrides them). Kept for backward compatibility with the six
        # legacy scorecards and with `bench show`; read
        # `provenance.arm.{extract_model,compose_model,observed_models_used}`
        # for the truth.
        "extract_deployment": settings.azure_openai_deployment_extract,
        "compose_deployment": settings.azure_openai_deployment_compose,
        "judge_skipped": skip_judge,
        "provenance": provenance,
        "aggregate": aggregate_block,
        "suite_passed": (
            aggregate_block["mean_score"] >= SUITE_MEAN_GATE
            and aggregate_block["doc_gate_pass_rate"] >= 0.9
            and aggregate_block["n_error"] == 0
        ),
        "rows": rows,
    }

    # Last line of defence: nothing non-finite reaches scorecard.json. A NaN
    # there is both invalid strict JSON and, to the readers that tolerate it,
    # a float. Erased values are promoted to blockers so the erasure itself is
    # visible rather than looking like a clean null.
    scorecard, non_finite = _strip_non_finite(scorecard)
    if non_finite:
        log.error("non-finite values in scorecard %s: %s", tag, non_finite)
        prov = scorecard["provenance"]
        prov["blockers"] = list(prov["blockers"]) + [
            f"non_finite_value: {p} was NaN/Infinity and was written as null; a "
            f"value that cannot be serialised is not a value that can be cited"
            for p in non_finite
        ]
        prov["complete"] = False
        prov["citable"] = False

    (run_dir / "scorecard.json").write_text(
        json.dumps(scorecard, indent=2, default=str, allow_nan=False), encoding="utf-8",
    )

    # D6. The judge integrity gate. Deliberately LAST: the scorecard (which
    # already carries the `judge_degraded` blocker and `citable: False`) is on
    # disk before this can raise, so the evidence of a paid run survives its
    # own failure. Judged runs only — on `--no-judge` there are no responses
    # to assess and `assert_judge_health()` would raise on `n_faith == 0`,
    # converting a deliberate choice into a spurious integrity failure.
    if not skip_judge:
        from customgpt_indexer.bench.scorers.llm_judge import assert_judge_health
        assert_judge_health()

    return scorecard


# =============================================================================
# B3 — HHEM, decoupled from the sweep
# =============================================================================
#
# `hhem_faithfulness` was built, tested, and registered in
# `rubric.DIAGNOSTIC_CRITERIA`, and then never called: `grep -i hhem
# bench/runner.py` returned nothing, so every scorecard the integration gate
# produced carried six criteria and no entailment number at all.
#
# The obvious wiring — call it inside `_run_one` — is not viable at bake-off
# scale. HHEM is a T5 NLI model on CPU: ~0.73 s per forward pass, tens to
# hundreds of passes per document, ~6 minutes on a long one. A 9-arm x 16-doc
# sweep would take ~14 hours, and every re-scored arm would pay it again.
#
# But HHEM is DETERMINISTIC and depends on exactly two things, both of which
# the runner already persists per document: the source text (in the corpus)
# and the generated init.md (in `runs/<tag>/outputs/<doc_id>.json`). So it
# does not belong on the critical path at all. The sweep runs fast and
# unchanged; the diagnostic is computed once, afterwards, over the artefacts.
# `--hhem` remains for a single-document debug loop.
#
# Two properties this pass will not trade away:
#
#   * it PROVES it is scoring the same inputs the run scored, by re-deriving
#     each document's corpus digest and comparing it to the one recorded in
#     that run's provenance. A diagnostic computed against an edited corpus
#     and filed beside a run's numbers is a fabricated measurement;
#   * a document it could not score is recorded as UNSCORED with a reason. It
#     is never given the 0.0 that a degraded scorer returns, because 0.0 in
#     this column reads as "the model fabricated everything" — the worst
#     possible thing to say by accident about an arm.


HHEM_CRITERION = "hhem_faithfulness"


def _load_generate_result(path: Path) -> GenerateResult:
    return GenerateResult.model_validate_json(path.read_text(encoding="utf-8"))


def _hhem_output_paths(outputs_dir: Path, doc_id: str) -> tuple[list[Path], str | None]:
    """Every artefact holding an init.md for `doc_id`, plus a refusal reason.

    A `trials > 1` run writes a MANIFEST at `<doc_id>.json` (no init.md) and
    the real results at `<doc_id>__trialN.json`. Scoring the manifest would
    fail; ignoring the trials would silently score nothing."""
    head = outputs_dir / f"{doc_id}.json"
    if not head.is_file():
        return [], f"no output artefact at {head}"
    try:
        data = json.loads(head.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        return [], f"{head} is unreadable: {e}"
    if isinstance(data, dict) and data.get("trial_files"):
        paths = [outputs_dir / name for name in data["trial_files"]]
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            return [], f"multi-trial manifest names missing trial files: {missing}"
        return paths, None
    return [head], None


def score_hhem_posthoc(
    run_dir: Path,
    *,
    dataset_root: Path | None = None,
    only_doc_ids: list[str] | None = None,
    write: bool = True,
) -> dict[str, Any]:
    """Score `hhem_faithfulness` over a finished run's saved outputs.

    Returns the summary block (also written to `<run_dir>/hhem.json`, and
    merged into `scorecard.json` when `write`). Raises `SystemExit` only for
    the things that make the whole pass meaningless — no scorecard, no
    resolvable corpus — never for a single unscoreable document.
    """
    from customgpt_indexer.bench.scorers.hhem import (
        HHEM_REPO,
        HHEM_REVISION,
        HHEM_VERSION_LABEL,
        all_hhem,
        hhem_available,
    )

    scorecard_path = run_dir / "scorecard.json"
    if not scorecard_path.is_file():
        raise SystemExit(f"no scorecard at {scorecard_path}")
    scorecard = json.loads(scorecard_path.read_text(encoding="utf-8"))
    prov_corpus = ((scorecard.get("provenance") or {}).get("corpus") or {})

    root = Path(dataset_root) if dataset_root else Path(str(prov_corpus.get("dataset_root") or ""))
    if not root or not root.is_dir():
        raise SystemExit(
            f"cannot locate the corpus this run scored (provenance.corpus."
            f"dataset_root={prov_corpus.get('dataset_root')!r}, resolved {root}). "
            f"Pass --dataset explicitly. HHEM needs the SOURCE TEXT; scoring "
            f"against a different corpus would not be a measurement of this run."
        )

    available, reason = hhem_available()
    if not available:
        # Do not write a column of 0.0s. Say the instrument is missing.
        summary = {
            "status": "unavailable",
            "criterion": HHEM_CRITERION,
            "model": HHEM_VERSION_LABEL,
            "reason": reason,
            "note": (
                "The HHEM model could not be loaded, so NOTHING was measured. No "
                "score was written: a 0.0 in this column reads as 'the model "
                "fabricated everything', which is the opposite of 'we could not "
                "check'."
            ),
            "n_scored": 0,
        }
        if write:
            (run_dir / "hhem.json").write_text(
                json.dumps(summary, indent=2), encoding="utf-8",
            )
        return summary

    items = {i.doc_id: i for i in load_dataset(root)}
    outputs_dir = run_dir / "outputs"
    wanted = set(only_doc_ids) if only_doc_ids else None

    scored: dict[str, dict[str, Any]] = {}
    unscored: dict[str, str] = {}
    criteria_by_doc: dict[str, CriterionResult] = {}

    for row in scorecard.get("rows", []):
        doc_id = row.get("doc_id")
        if wanted is not None and doc_id not in wanted:
            continue
        if row.get("status") != "ok":
            unscored[doc_id] = f"row status={row.get('status')!r}; no artefact was produced"
            continue
        item = items.get(doc_id)
        if item is None:
            unscored[doc_id] = f"{doc_id} is not in corpus {root}"
            continue
        recorded = (prov_corpus.get("per_doc_sha256") or {}).get(doc_id)
        current = _doc_digest(root, doc_id)
        if recorded and recorded != current:
            unscored[doc_id] = (
                f"corpus drift: this document's inputs hash {current[:12]} today "
                f"but hashed {recorded[:12]} when the run scored it. Refusing to "
                f"file a diagnostic computed against different source bytes."
            )
            continue
        paths, why_not = _hhem_output_paths(outputs_dir, doc_id)
        if why_not:
            unscored[doc_id] = why_not
            continue

        per_artefact: list[CriterionResult] = []
        try:
            for path in paths:
                result = _load_generate_result(path)
                per_artefact.extend(all_hhem(item, result))
        except Exception as e:
            unscored[doc_id] = f"{type(e).__name__}: {e}"
            continue

        degraded = [
            c for c in per_artefact
            if isinstance(c.details, dict) and c.details.get("degraded")
        ]
        if degraded:
            # The scorer's own contract: a degraded result scores 0.0 and says
            # so. Honour the "says so" half by not filing the 0.0 as a score.
            unscored[doc_id] = "; ".join(
                str((c.details or {}).get("degraded_reason")) for c in degraded
            )
            continue

        mean_score = round(statistics.fmean(c.score for c in per_artefact), 6)
        merged = CriterionResult(
            name=HHEM_CRITERION,
            score=mean_score,
            weight=0.0,
            notes=(
                f"post-hoc; n_artefacts={len(per_artefact)}; "
                + "; ".join(c.notes for c in per_artefact if c.notes)[:400]
            ),
            details={
                "post_hoc": True,
                "n_artefacts": len(per_artefact),
                "artefact_scores": [c.score for c in per_artefact],
                "per_artefact_details": [c.details for c in per_artefact],
            },
        )
        criteria_by_doc[doc_id] = merged
        scored[doc_id] = {"score": mean_score, "n_artefacts": len(per_artefact)}

    values = [v["score"] for v in scored.values()]
    summary: dict[str, Any] = {
        "status": "scored_post_hoc" if scored else "nothing_scored",
        "criterion": HHEM_CRITERION,
        "model": HHEM_VERSION_LABEL,
        "model_repo": HHEM_REPO,
        "model_revision": HHEM_REVISION,
        "dataset_root": str(root),
        "n_scored": len(scored),
        "n_unscored": len(unscored),
        "mean": round(statistics.fmean(values), 6) if values else None,
        "min": round(min(values), 6) if values else None,
        "max": round(max(values), 6) if values else None,
        "per_doc": scored,
        # Named, with reasons. An unscored document is not a passing one, and
        # a mean over a subset must never be read as a mean over the corpus.
        "unscored": unscored,
        "note": (
            "hhem_faithfulness is a ZERO-WEIGHT diagnostic: it does not enter "
            "weighted_total or any gate. It measures entailment of the init.md "
            "against the source and is blind to OMISSION — read it next to "
            "`coverage`, never instead of it."
            + (
                f" It covers {len(scored)} of {len(scored) + len(unscored)} rows; "
                f"see `unscored` for why the rest were not measured."
                if unscored else ""
            )
        ),
    }

    if write:
        (run_dir / "hhem.json").write_text(json.dumps(summary, indent=2, default=str),
                                           encoding="utf-8")
        for row in scorecard.get("rows", []):
            crit = criteria_by_doc.get(row.get("doc_id"))
            if crit is None:
                continue
            row["criteria"] = [
                c for c in row.get("criteria", []) if c.get("name") != HHEM_CRITERION
            ] + [_crit_to_json(crit)]
        scorecard["hhem"] = {
            "status": summary["status"],
            "mean": summary["mean"],
            "n_scored": summary["n_scored"],
            "n_unscored": summary["n_unscored"],
            "model": HHEM_VERSION_LABEL,
            "model_revision": HHEM_REVISION,
            "detail_file": "hhem.json",
            "note": summary["note"],
        }
        clean, non_finite = _strip_non_finite(scorecard)
        if non_finite:  # pragma: no cover - defensive; HHEM scores are finite
            log.error("non-finite HHEM values: %s", non_finite)
        scorecard_path.write_text(
            json.dumps(clean, indent=2, default=str, allow_nan=False), encoding="utf-8",
        )
    return summary
