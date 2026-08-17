"""Regenerate every NUMERIC field in social/claim-ledger.json from the scorecards.

Why this exists: `verify_public_claims.py` only CHECKS the ledger. The ledger itself
was hand-maintained, which is how two defects reached it - `metadata_accuracy_max`
understated its own maximum (0.8889 when the true max is 0.9583), and the empty-artefact
prose asserted "0.0 on format_compliance, faithfulness and coverage" when faithfulness
was nonzero on 2 of the 16 empties. A number a human types is a number nobody can
re-derive, which is the exact standard the public page holds everyone else to.

So: prose, corrections, limits commentary and arm labels are PRESERVED from the existing
ledger. Every figure the verifier checks is RECOMPUTED here from the committed scorecards.

    docker compose run --rm --workdir /repo dev python scripts/regen_claim_ledger.py \
        --prefix v2 [--out social/claim-ledger.json]

Then run verify_public_claims.py. If the generator and the verifier disagree, one of
them is wrong and nothing publishes.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
LEDGER = REPO / "social" / "claim-ledger.json"
RUNS = REPO / "bench" / "runs"
CORPUS_N = 16

# t critical value, two-sided 95%, df = CORPUS_N - 1. Matches the verifier.
T975_DF15 = 2.131


def criterion(row: dict, name: str) -> dict | None:
    for c in row.get("criteria", []):
        if c.get("name") == name:
            return c
    return None


def resolve_run(prefix: str, arm: dict) -> str:
    """`a5` -> `v2_a5-luna`. The trailing dash matters: without it `a1` also
    matches `a10`, `a11`, `a12` and `a13`.

    `--prefix keep` reuses the tag already in the ledger. That is the generator's
    self-test: run it against the published scorecards and it must reproduce the
    published ledger, so a difference is a generator bug rather than a real move.
    """
    if prefix == "keep":
        return arm["run"]
    arm_id = arm["id"]
    hits = sorted(p.name for p in RUNS.glob(f"{prefix}_{arm_id}-*") if (p / "scorecard.json").exists())
    if len(hits) != 1:
        raise SystemExit(f"{arm_id}: expected exactly one {prefix}_{arm_id}-* run, found {hits}")
    return hits[0]


def load(tag: str) -> dict:
    return json.loads((RUNS / tag / "scorecard.json").read_text())


def paired(sc_a: dict, sc_b: dict) -> dict:
    ra, rb = (
        {r["doc_id"]: r.get("weighted_total") for r in sc["rows"] if r.get("status") == "ok"}
        for sc in (sc_a, sc_b)
    )
    d = [ra[k] - rb[k] for k in sorted(set(ra) & set(rb)) if ra[k] is not None and rb[k] is not None]
    n = len(d)
    mean, sd = st.mean(d), st.stdev(d)
    se = sd / math.sqrt(n)
    half = T975_DF15 * se
    return {
        "n": n,
        "mean_diff": round(mean, 4),
        "sd": round(sd, 4),
        "se": round(se, 4),
        "ci_low": round(mean - half, 4),
        "ci_high": round(mean + half, 4),
    }


def main() -> int:
    global RUNS
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="v2", help="run-tag prefix for the new sweep, or 'keep'")
    # The container mounts the repo twice: /repo read-only (has social/) and /app
    # writable (does not). So input and output are separate flags rather than one
    # in-place path.
    ap.add_argument("--ledger", type=Path, default=LEDGER, help="ledger to read prose from")
    ap.add_argument("--runs", type=Path, default=RUNS, help="directory of scorecards")
    ap.add_argument("--out", type=Path, default=LEDGER)
    args = ap.parse_args()

    RUNS = args.runs
    led = json.loads(args.ledger.read_text())

    # Snapshot the figures this ledger claimed BEFORE regenerating, so the guard
    # at the end can tell "superseded number still in a sentence" apart from
    # "number that was always prose".
    def _snapshot(node) -> set[str]:
        out: set[str] = set()
        if isinstance(node, dict):
            for k, v in node.items():
                if k in {"_corrections", "_meta"}:
                    continue
                out |= _snapshot(v)
        elif isinstance(node, list):
            for v in node:
                out |= _snapshot(v)
        elif isinstance(node, (int, float)) and not isinstance(node, bool):
            s = f"{node}"
            if "." in s and len(s.split(".")[1]) >= 3:
                out.add(s)
        return out

    old_numbers = _snapshot(led)
    scs: dict[str, dict] = {}

    # ---- per-arm ---------------------------------------------------------
    spend = 0.0
    for arm in led["arms"]:
        tag = resolve_run(args.prefix, arm)
        sc = scs[arm["id"]] = load(tag)
        agg, rows = sc["aggregate"], sc["rows"]

        gate_n = sum(1 for r in rows if r.get("passed_doc_gate") is True)
        tout_all = sum(r.get("tokens_out") or 0 for r in rows)
        tout_ok = sum(r.get("tokens_out") or 0 for r in rows if r.get("status") == "ok")
        lb = agg["total_cost_usd_lower_bound"]
        spend += lb

        arm.update({
            "run": tag,
            "mean": agg["mean_score"],
            "median": agg["median_score"],
            "p10": agg["p10_score"],
            "latency_s": agg["mean_duration_seconds"],
            "docs_scored": agg["n_ok"],
            "gate_n": gate_n,
            "gate": round(gate_n / CORPUS_N, 6),
            "tokens_out": tout_ok,
            "cost_total": agg["total_cost_usd"],
            "cost_confidence": agg["total_cost_usd_confidence"],
            "cost_per_doc": round(lb / CORPUS_N, 4),
            # An empty body is now an ERROR, not an ok row with a zero token count.
            # The old predicate (init_md_token_count == 0 and status == ok) was
            # written before the guard and silently reports zero forever, because
            # error rows carry init_md_token_count = None. Count the guard's own
            # message instead - that is the thing that actually fired.
            "empty_artifacts": sum(
                1 for r in rows
                if r.get("status") != "ok"
                and "empty artefact" in str(r.get("error") or r.get("error_message") or "").lower()
            ),
        })
        crashed = tout_all - tout_ok
        if crashed:
            arm["tokens_out_on_crashed"] = crashed
        else:
            arm.pop("tokens_out_on_crashed", None)

        if agg["n_ok"] < CORPUS_N:
            arm["subset"] = True
        else:
            arm.pop("subset", None)

    by_id = {a["id"]: a for a in led["arms"]}

    # ---- method ----------------------------------------------------------
    m = led["method"]
    m["n_arms"]["value"] = len(led["arms"])
    m["total_metered_spend_usd"]["value"] = round(spend, 4)

    ref_id = "a5"
    ref = scs[ref_id]
    toks = [
        ((criterion(r, "faithfulness") or {}).get("details") or {}).get("source_tokens_total")
        for r in ref["rows"]
    ]
    if any(t is None for t in toks):
        raise SystemExit(f"reference arm {ref_id} is missing source_tokens_total on some rows")
    m["n_documents"]["value"] = len(toks)
    m["corpus_source_tokens_total"]["value"] = sum(toks)
    m["corpus_source_tokens_median"]["value"] = float(st.median(toks))
    m["corpus_source_tokens_max"]["value"] = max(toks)
    m["corpus_source_tokens_min"]["value"] = min(toks)

    prov = ref["provenance"]
    m["judge_model"]["value"] = prov["judge"]["model"]
    m["judge_criteria"]["value"] = prov["judge"]["criteria"]
    m["judge_rubric_weight"]["value"] = prov["judge"]["rubric_weight_judged"]

    from customgpt_indexer.bench.rubric import WEIGHTS  # noqa: PLC0415
    m["rubric_weights"]["value"] = dict(WEIGHTS)

    # ---- limits ----------------------------------------------------------
    lim = led["limits"]
    ju = lim["judge_uncalibrated"]
    cal = prov["judge"]["calibration"]
    ju["citable"] = prov["citable"]
    ju["kappa"] = cal["kappa"]
    ju["status"] = cal["status"]
    ju["kappa_gate"] = cal["kappa_gate"]

    F, P, R = [], [], []
    perfect_low = 0
    landmines: set[str] = set()
    violations = 0
    per_arm_cells: dict[str, int] = {}
    for aid, sc in scs.items():
        cells = 0
        for r in sc["rows"]:
            c = criterion(r, "faithfulness")
            if c:
                d = c.get("details") or {}
                if not d.get("degraded") and d.get("precision") is not None and d.get("recall") is not None:
                    F.append(c["score"]); P.append(d["precision"]); R.append(d["recall"])
                    cells += 1
                    if d["precision"] == 1.0 and c["score"] < 0.5:
                        perfect_low += 1
            a = criterion(r, "anti_hallucination")
            if a:
                d = a.get("details") or {}
                landmines.update(d.get("checked", []))
                violations += len(d.get("violations", []))
        per_arm_cells[aid] = cells

    def rank(xs: list[float]) -> list[float]:
        order = sorted(range(len(xs)), key=lambda i: xs[i])
        out = [0.0] * len(xs)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                out[order[k]] = avg
            i = j + 1
        return out

    def spearman(a: list[float], b: list[float]) -> float:
        ra, rb = rank(a), rank(b)
        ma, mb = st.mean(ra), st.mean(rb)
        num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
        den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
        return num / den if den else float("nan")

    fv = lim["faithfulness_construct_validity"]
    fv["n_cells"] = len(F)
    fv["spearman_vs_recall"] = round(spearman(F, R), 4)
    fv["spearman_vs_precision"] = round(spearman(F, P), 4)
    fv["precision_mean"] = round(st.mean(P), 4)
    fv["precision_median"] = st.median(P)
    fv["recall_mean"] = round(st.mean(R), 4)
    fv["recall_median"] = round(st.median(R), 4)
    fv["precision_exactly_one"] = f"{sum(1 for x in P if x == 1.0)}/{len(P)}"
    fv["perfect_precision_below_half"] = perfect_low
    fv["rubric_weight"] = WEIGHTS["faithfulness"]

    ah = lim["anti_hallucination_scope"]
    ah["landmine_phrases"] = len(landmines)
    ah["violations"] = violations
    ah["clopper_pearson_upper_bound"] = round(1 - 0.05 ** (1 / CORPUS_N), 4)

    att = lim["judged_cell_attrition"]
    att["n_judged"] = sum(per_arm_cells.values())
    att["kimi_cells"] = per_arm_cells["a13"]
    att["gpt5nano_cells"] = per_arm_cells["a3"]

    cp = lim["code_provenance"]
    prompts = {sc["provenance"]["judge"]["prompt_sha256"]["combined"] for sc in scs.values()}
    if len(prompts) != 1:
        raise SystemExit(f"arms do not share one judge prompt: {sorted(p[:8] for p in prompts)}")
    cp["n_dirty"] = sum(1 for sc in scs.values() if sc["provenance"]["code"]["git_dirty"])
    cp["judge_prompt_sha256_prefix"] = next(iter(prompts))[:8]
    shas = {sc["provenance"]["code"]["git_sha"][:7] for sc in scs.values()}
    cp["git_sha"] = sorted(shas)
    cp["value"] = (
        f"All {len(scs)} runs were produced at commit {', '.join(sorted(shas))} against a "
        f"{'clean' if cp['n_dirty'] == 0 else 'DIRTY'} working tree, so each scorecard "
        f"cites a revision you can check out and re-run. One judge prompt hash "
        f"({cp['judge_prompt_sha256_prefix']}) across every arm."
    )

    # Dates come from the scorecards, not from a sentence somebody remembered to
    # update. The page previously read "Measured 2026-08-07" for ten days after
    # that stopped being true.
    dates = sorted({sc["finished_at"][:10] for sc in scs.values()})
    span = dates[0] if len(dates) == 1 else f"{dates[0]} to {dates[-1]}"
    lim["measurement_dates"]["value"] = (
        f"Measured {span}. Model versions and prices move; these are snapshots, and the "
        f"rate book is versioned in the repo alongside the scorecards."
    )
    lim["measurement_dates"]["source"] = "scorecard finished_at"

    # The retracted noise-floor argument was still live in the ledger prose. The
    # paired interval replaced it; these notes must not resurrect it.
    led["findings"]["judge_noise_floor"]["note"] = (
        "measured per-document. NOT a test of a 16-document mean gap - comparing the two "
        "is a scope error. Use findings.paired_test instead."
    )
    lim["single_trial"]["note"] = (
        "one run per document per arm; no within-arm variance is estimated, so every "
        "between-arm difference here is a single-draw comparison"
    )

    # ---- findings --------------------------------------------------------
    f = led["findings"]
    a1, a5 = by_id["a1"], by_id["a5"]
    f["luna_vs_baseline_gap"]["value"] = round(a1["mean"] - a5["mean"], 4)
    f["luna_vs_baseline_gap"]["source"] = f"{a1['mean']} - {a5['mean']}"
    f["cost_multiple"]["value"] = round(a1["cost_per_doc"] / a5["cost_per_doc"], 1)
    f["cost_multiple"]["source"] = f"{a1['cost_per_doc']} / {a5['cost_per_doc']}"

    empty_arms = [a for a in led["arms"] if a["empty_artifacts"]]
    f["empty_artifact_arms"]["value"] = len(empty_arms)

    # The guard fires BEFORE scoring, so an empty body never becomes a scored row.
    # There are therefore no criteria to report on it - the honest figures are how
    # many fired, on which arms, and what they cost.
    burn: list[int] = []
    per_arm: dict[str, int] = {}
    docs: set[str] = set()
    for a in empty_arms:
        for r in scs[a["id"]]["rows"]:
            e = str(r.get("error") or r.get("error_message") or "").lower()
            if r.get("status") != "ok" and "empty artefact" in e:
                burn.append(r.get("tokens_out") or 0)
                per_arm[a["label"]] = per_arm.get(a["label"], 0) + 1
                docs.add(r["doc_id"])

    eb = f["empty_artifact_tokens_burned"]
    eb["n"] = len(burn)
    eb["min"] = min(burn) if burn else 0
    eb["max"] = max(burn) if burn else 0
    eb["total"] = sum(burn)
    eb["source"] = "rows[] where status != ok and the error is the empty-artefact guard"

    es = f["empty_artifact_structure"]
    for k in ("schema_validity", "citation_validity", "metadata_accuracy_max", "metadata_accuracy_min"):
        es.pop(k, None)
    if burn:
        breakdown = ", ".join(f"{k} {v}" for k, v in sorted(per_arm.items(), key=lambda kv: -kv[1]))
        es["by_arm"] = per_arm
        es["value"] = (
            f"{len(burn)} generations returned a well-formed envelope with an EMPTY body "
            f"({breakdown}), across {len(docs)} distinct documents. They are not zero-byte "
            f"files - the frontmatter parses, which is exactly why a downstream indexer would "
            f"accept them. Between them they burned {sum(burn):,} output tokens "
            f"({min(burn):,} to {max(burn):,} each) producing nothing. In the previous run "
            f"these were scored as SUCCESSFUL documents; a guard now rejects an empty body "
            f"before it can be scored, which is why they appear here as errors and why the "
            f"affected arms report a lower completed-document count rather than a quietly "
            f"lower score."
        )
        es["source"] = "guard message on rows[].error; tokens from rows[].tokens_out"
        f["empty_artifact_suite_passed"]["value"] = all(
            scs[a["id"]]["suite_passed"] is False for a in empty_arms
        )
    else:
        es["value"] = "No generation returned an empty body in this run."
        f["empty_artifact_suite_passed"]["value"] = None

    f["paired_test"].update(paired(scs["a1"], scs["a5"]))
    f["paired_test_luna_qwen"].update(paired(scs["a5"], scs["a9"]))

    # Every prose field that restates a figure is rebuilt from the figure. See the
    # stale-prose guard at the end of main(): these sentences are the reason it
    # exists. On the first v1->v2 regeneration the guard caught the ENTIRE
    # narrative still quoting the previous run underneath a correct table.
    def _ci(d: dict, a: str, b: str) -> str:
        return (
            f"{a} minus {b} over the same {d['n']} documents: mean difference "
            f"{d['mean_diff']:+.4f}, sd {d['sd']}, standard error {d['se']}, "
            f"95% CI [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]. The interval "
            f"{'contains zero, so the two are not separable by this instrument' if d['ci_low'] < 0 < d['ci_high'] else 'excludes zero'}."
        )

    f["paired_test"]["value"] = _ci(f["paired_test"], "gpt-5.5", "gpt-5.6-luna")
    f["paired_test_luna_qwen"]["value"] = _ci(
        f["paired_test_luna_qwen"], "gpt-5.6-luna", "qwen3.7-flash"
    )
    f["cost_multiple"]["note"] = f"${a1['cost_per_doc']} / ${a5['cost_per_doc']} per document"
    # States the methodological point without pinning a figure from a superseded
    # run, which is what made this note go stale in the first place.
    f["paired_test"]["note"] = (
        "This replaces an earlier and WRONG argument that compared a mean gap to the "
        "per-document judge noise floor. That floor scopes a single document; the gap "
        "is a mean over the whole corpus. Comparing them is a scope error, so the "
        "paired interval above is the correct test and the noise floor is not a "
        "substitute for it."
    )

    a3, a13 = by_id["a3"], by_id["a13"]
    ratio = round(a3["tokens_out"] / a5["tokens_out"], 2) if a5["tokens_out"] else None
    f["reasoning_tokens_break_the_rate_card"]["value"] = (
        f"gpt-5-nano emitted {a3['tokens_out']:,} output tokens against gpt-5.6-luna's "
        f"{a5['tokens_out']:,}"
        + (f" ({ratio}x)" if ratio else "")
        + f", all billed at the output rate. It scored {a3['mean']} over the "
        f"{a3['docs_scored']} documents it completed and passed the document gate on "
        f"{a3['gate_n']} of {CORPUS_N}. A model that lists cheaper per token is not "
        f"cheaper per document if it decides to spend more of them thinking."
    )

    # The survivorship headline, stated from whichever arm actually shows it worst.
    worst = min((a for a in led["arms"] if a["docs_scored"] > 0),
                key=lambda a: a["gate_n"])
    f.setdefault("survivorship", {})
    f["survivorship"]["value"] = (
        f"{worst['label']} reports a mean of {worst['mean']} - computed over the "
        f"{worst['docs_scored']} documents it did not fail. It passed the document gate "
        f"on {worst['gate_n']} of {CORPUS_N}. `mean_score` averages over completed "
        f"documents only, so an arm that fails more can score higher. Read the gate "
        f"column, not the mean."
    )
    f["survivorship"]["source"] = f"{worst['run']} aggregate.mean_score vs rows[].passed_doc_gate"

    cc = f["comparable_cluster"]
    comparable = [a for a in led["arms"] if not a.get("subset")]
    top = max(a["mean"] for a in comparable)
    band = [a for a in comparable if a["mean"] >= top - cc["band"]]
    cc["n_arms"] = len(band)
    cc["cost_multiple"] = round(
        max(a["cost_per_doc"] for a in band) / min(a["cost_per_doc"] for a in band), 1
    )
    # Prose that RESTATES a number has to be regenerated with it. Leaving it alone
    # is how the page ends up with a table reading "6 arms across 43.9x" directly
    # above a sentence reading "Eight of the fourteen ... 47.7x". A stale sentence
    # is a wrong claim, not a cosmetic issue.
    cc["arms_in_band"] = [a["id"] for a in band]
    cc["value"] = (
        f"{cc['n_arms']} of the {len(led['arms'])} arms have comparable means and land "
        f"within {cc['band']} of the top score. Cost across those {cc['n_arms']} spans "
        f"{cc['cost_multiple']}x. Arms that did not complete all {CORPUS_N} documents are "
        f"excluded from the band: a mean computed over the documents an arm survived is "
        f"not comparable to one computed over all of them."
    )

    # An arm that completed ZERO documents has no mean and no cost - it has no
    # measurement at all. Ranking it as "cheapest" because it spent $0 failing is
    # the same survivorship error this whole exercise exists to expose, and it
    # divides by zero on the way. a10-deepseek is the live case: its route
    # returned HTTP 404 on all 16 documents.
    measured = [a for a in led["arms"] if a["docs_scored"] > 0]
    for a in led["arms"]:
        if a["docs_scored"] == 0:
            a["no_data"] = True
            a["no_data_reason"] = "every document errored; the arm produced no measurement"
        else:
            a.pop("no_data", None)
            a.pop("no_data_reason", None)

    cvd = f["cheapest_vs_dearest"]
    cheap = min(measured, key=lambda a: a["cost_per_doc"])
    dear = max(measured, key=lambda a: a["cost_per_doc"])
    cvd["cost_multiple"] = round(dear["cost_per_doc"] / cheap["cost_per_doc"], 1)
    cvd["score_delta"] = round(dear["mean"] - cheap["mean"], 4)
    cvd["full_range"] = round(
        max(a["mean"] for a in measured) - min(a["mean"] for a in measured), 4
    )
    cvd["excludes_unmeasured"] = [a["id"] for a in led["arms"] if a.get("no_data")]

    # ---- stale-prose guard ------------------------------------------------
    # Numeric fields regenerate; prose that RESTATES them does not, and a
    # sentence carrying last run's figure is a false claim sitting under a
    # correct table. Any figure that WAS a computed value before this run and is
    # no longer one must not survive anywhere in the prose.
    #
    # `_corrections` is exempt: its whole job is to quote retracted numbers.
    def numbers_in(node) -> set[str]:
        out: set[str] = set()
        if isinstance(node, dict):
            for k, v in node.items():
                if k in {"_corrections", "_meta"}:
                    continue
                out |= numbers_in(v)
        elif isinstance(node, list):
            for v in node:
                out |= numbers_in(v)
        elif isinstance(node, (int, float)) and not isinstance(node, bool):
            s = f"{node}"
            if "." in s and len(s.split(".")[1]) >= 3:
                out.add(s)
        return out

    def prose_in(node, path="") -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        if isinstance(node, dict):
            for k, v in node.items():
                if k in {"_corrections", "_meta"}:
                    continue
                out += prose_in(v, f"{path}.{k}")
        elif isinstance(node, list):
            for i, v in enumerate(node):
                out += prose_in(v, f"{path}[{i}]")
        elif isinstance(node, str):
            out.append((path, node))
        return out

    stale = (old_numbers - numbers_in(led)) if old_numbers else set()
    hits: list[str] = []
    for path, text in prose_in(led):
        for s in stale:
            if s in text:
                hits.append(f"  {path}: carries superseded figure {s}\n      {text[:150]}")
    if hits:
        print("STALE PROSE - refusing to write. These sentences restate figures "
              "that are no longer computed values:\n" + "\n".join(sorted(set(hits))))
        raise SystemExit(1)

    args.out.write_text(json.dumps(led, indent=2) + "\n")
    print(f"wrote {args.out}")
    print(f"  arms          : {len(led['arms'])}  (prefix {args.prefix}_)")
    print(f"  spend         : ${round(spend, 4)}")
    print(f"  judge prompt  : {cp['judge_prompt_sha256_prefix']}")
    print(f"  comparable    : {cc['n_arms']} arms across {cc['cost_multiple']}x")
    print(f"  empty artefact: {len(burn)} across {len(empty_arms)} arms")
    print(f"  paired a1-a5  : {f['paired_test']['mean_diff']} "
          f"[{f['paired_test']['ci_low']}, {f['paired_test']['ci_high']}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
