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
            "empty_artifacts": sum(
                1 for r in rows if r.get("init_md_token_count") == 0 and r.get("status") == "ok"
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
    f["cost_multiple"]["value"] = round(a1["cost_per_doc"] / a5["cost_per_doc"], 1)

    empty_arms = [a for a in led["arms"] if a["empty_artifacts"]]
    f["empty_artifact_arms"]["value"] = len(empty_arms)

    burn, meta_acc, faith_zero, cov_zero, fmt_zero = [], [], 0, 0, 0
    suite_flags, schema_vals, cite_vals = set(), set(), set()
    for a in empty_arms:
        sc = scs[a["id"]]
        suite_flags.add(sc["suite_passed"])
        for r in sc["rows"]:
            if r.get("init_md_token_count") == 0 and r.get("status") == "ok":
                burn.append(r["tokens_out"])
                crit = {c["name"]: c["score"] for c in r["criteria"]}
                schema_vals.add(crit.get("schema_validity"))
                cite_vals.add(crit.get("citation_validity"))
                meta_acc.append(crit.get("metadata_accuracy"))
                faith_zero += 1 if crit.get("faithfulness") == 0.0 else 0
                cov_zero += 1 if crit.get("coverage") == 0.0 else 0
                fmt_zero += 1 if crit.get("format_compliance") == 0.0 else 0

    eb = f["empty_artifact_tokens_burned"]
    if burn:
        eb["n"], eb["min"], eb["max"] = len(burn), min(burn), max(burn)
        if len(suite_flags) != 1:
            raise SystemExit(f"empty-artefact arms disagree on suite_passed: {suite_flags}")
        f["empty_artifact_suite_passed"]["value"] = next(iter(suite_flags))

        es = f["empty_artifact_structure"]
        es["schema_validity"] = next(iter(schema_vals)) if len(schema_vals) == 1 else sorted(schema_vals)
        es["citation_validity"] = next(iter(cite_vals)) if len(cite_vals) == 1 else sorted(cite_vals)
        es["metadata_accuracy_max"] = max(meta_acc)
        es["metadata_accuracy_min"] = min(meta_acc)
        # Stated as a measured distribution, not a single flattering figure.
        es["value"] = (
            f"The empty artefacts are not zero-byte files. They carry valid YAML frontmatter "
            f"and score {es['schema_validity']} on schema_validity and {es['citation_validity']} "
            f"on citation_validity, with metadata_accuracy ranging {min(meta_acc)} to {max(meta_acc)} "
            f"across the {len(burn)} of them. format_compliance is 0.0 on {fmt_zero} of {len(burn)} "
            f"and coverage on {cov_zero} of {len(burn)}; faithfulness is 0.0 on {faith_zero} of "
            f"{len(burn)}. The body is empty; the envelope is not. That is precisely why a "
            f"downstream indexer accepts them."
        )
        es["source"] = "rows[] where init_md_token_count==0 and status==ok, criteria[].score"
    else:
        # The empty-artefact guard landed in e557a79. If it works, there is nothing to report.
        eb["n"] = eb["min"] = eb["max"] = 0
        f["empty_artifact_structure"]["value"] = (
            "No empty artefacts were produced in this run. The guard added in e557a79 "
            "converts an empty body into an explicit error rather than an ok row."
        )

    f["paired_test"].update(paired(scs["a1"], scs["a5"]))
    f["paired_test_luna_qwen"].update(paired(scs["a5"], scs["a9"]))

    cc = f["comparable_cluster"]
    comparable = [a for a in led["arms"] if not a.get("subset")]
    top = max(a["mean"] for a in comparable)
    band = [a for a in comparable if a["mean"] >= top - cc["band"]]
    cc["n_arms"] = len(band)
    cc["cost_multiple"] = round(
        max(a["cost_per_doc"] for a in band) / min(a["cost_per_doc"] for a in band), 1
    )

    cvd = f["cheapest_vs_dearest"]
    cheap = min(led["arms"], key=lambda a: a["cost_per_doc"])
    dear = max(led["arms"], key=lambda a: a["cost_per_doc"])
    cvd["cost_multiple"] = round(dear["cost_per_doc"] / cheap["cost_per_doc"], 1)
    cvd["score_delta"] = round(dear["mean"] - cheap["mean"], 4)
    cvd["full_range"] = round(
        max(a["mean"] for a in led["arms"]) - min(a["mean"] for a in led["arms"]), 4
    )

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
