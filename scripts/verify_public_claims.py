"""Recompute every figure in social/claim-ledger.json straight from the committed
scorecards, and fail loudly on any mismatch.

The public dashboard is generated from the ledger, so this script is the only thing
standing between a committed scorecard and a number on the open internet. It does not
trust the ledger, the dashboard, or any prior document: every value is derived here.

    docker compose run --rm --workdir /repo dev python scripts/verify_public_claims.py

Exit 0 = every published claim is reproducible. Exit 1 = do not publish.
"""

from __future__ import annotations

import json
import math
import re
import statistics as st
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
LEDGER = REPO / "social" / "claim-ledger.json"

# The doc gate is deliberately computed over the WHOLE corpus, not the survivors.
# An arm that crashed on four documents has not "passed 100% of the ones it finished";
# it has failed four. `aggregate.doc_gate_pass_rate` divides by n_ok, which flatters
# exactly the arms that crashed most, so we never read that field.
CORPUS_N = 16

failures: list[str] = []
checks = 0


def check(label: str, got, want, tol: float = 0.0) -> None:
    global checks
    checks += 1
    if isinstance(want, float) and isinstance(got, (int, float)):
        ok = abs(got - want) <= (tol or 1e-9)
    else:
        ok = got == want
    if not ok:
        failures.append(f"{label}: computed {got!r}, ledger says {want!r}")


def rank(xs: list[float]) -> list[float]:
    """Average-rank, so tied precision values (there are many) do not distort rho."""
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


def criterion(row: dict, name: str) -> dict | None:
    for c in row.get("criteria", []):
        if c.get("name") == name:
            return c
    return None


def main() -> int:
    global checks
    ledger = json.loads(LEDGER.read_text())
    arms = ledger["arms"]

    # ---- per-arm figures -------------------------------------------------
    spend = 0.0
    for arm in arms:
        tag = arm["run"]
        sc = json.loads((REPO / "bench" / "runs" / tag / "scorecard.json").read_text())
        agg, rows = sc["aggregate"], sc["rows"]
        p = f"{tag}"

        check(f"{p}.mean", agg["mean_score"], arm["mean"], 1e-9)
        check(f"{p}.median", agg["median_score"], arm["median"], 1e-9)
        check(f"{p}.p10", agg["p10_score"], arm["p10"], 1e-9)
        check(f"{p}.latency", agg["mean_duration_seconds"], arm["latency_s"], 1e-9)
        check(f"{p}.docs_scored", agg["n_ok"], arm["docs_scored"])
        check(f"{p}.n", agg["n"], CORPUS_N)

        gate_n = sum(1 for r in rows if r.get("passed_doc_gate") is True)
        check(f"{p}.gate_n", gate_n, arm["gate_n"])
        check(f"{p}.gate", round(gate_n / CORPUS_N, 6), round(arm["gate"], 6), 1e-9)

        # tokens_out on the published table counts only documents that completed;
        # crashed documents burned tokens too and are reported separately.
        tout_all = sum(r.get("tokens_out") or 0 for r in rows)
        tout_ok = sum(r.get("tokens_out") or 0 for r in rows if r.get("status") == "ok")
        check(f"{p}.tokens_out", tout_ok, arm["tokens_out"])
        if "tokens_out_on_crashed" in arm:
            check(f"{p}.tokens_out_crashed", tout_all - tout_ok, arm["tokens_out_on_crashed"])

        check(f"{p}.cost_total", agg["total_cost_usd"], arm["cost_total"], 1e-9)
        check(f"{p}.cost_confidence", agg["total_cost_usd_confidence"], arm["cost_confidence"])
        lb = agg["total_cost_usd_lower_bound"]
        check(f"{p}.cost_per_doc", round(lb / CORPUS_N, 4), round(arm["cost_per_doc"], 4), 1e-9)
        spend += lb

        empty = sum(
            1 for r in rows
            if r.get("status") != "ok"
            and "empty artefact" in str(r.get("error") or r.get("error_message") or "").lower()
        )
        check(f"{p}.empty_artifacts", empty, arm["empty_artifacts"])
        check(f"{p}.subset_flag", agg["n_ok"] < CORPUS_N, bool(arm.get("subset", False)))

    m = ledger["method"]
    check("method.n_arms", len(arms), m["n_arms"]["value"])
    check("method.total_spend", round(spend, 4), round(m["total_metered_spend_usd"]["value"], 4), 1e-9)

    # ---- corpus size, from the judge's own token accounting ---------------
    # Run tags are resolved from the ledger, not hardcoded: the corpus swap that
    # made the repo publishable retagged every run, and a hardcoded `bakeoff3_*`
    # would silently verify the OLD scorecards against the NEW ledger.
    tag_of = {a["id"]: a["run"] for a in arms}
    ref = json.loads((REPO / "bench" / "runs" / tag_of["a5"] / "scorecard.json").read_text())
    toks = []
    for r in ref["rows"]:
        c = criterion(r, "faithfulness")
        toks.append((c.get("details") or {}).get("source_tokens_total"))
    check("corpus.n", len(toks), m["n_documents"]["value"])
    check("corpus.total", sum(toks), m["corpus_source_tokens_total"]["value"])
    check("corpus.median", float(st.median(toks)), m["corpus_source_tokens_median"]["value"], 1e-9)
    check("corpus.max", max(toks), m["corpus_source_tokens_max"]["value"])
    check("corpus.min", min(toks), m["corpus_source_tokens_min"]["value"])

    # ---- provenance ------------------------------------------------------
    prov = ref["provenance"]
    check("judge.model", prov["judge"]["model"], m["judge_model"]["value"])
    check("judge.criteria", prov["judge"]["criteria"], m["judge_criteria"]["value"])
    check("judge.weight", prov["judge"]["rubric_weight_judged"], m["judge_rubric_weight"]["value"])
    check("provenance.citable", prov["citable"], ledger["limits"]["judge_uncalibrated"]["citable"])
    cal = prov["judge"]["calibration"]
    check("judge.kappa", cal["kappa"], ledger["limits"]["judge_uncalibrated"]["kappa"])
    check("judge.cal_status", cal["status"], ledger["limits"]["judge_uncalibrated"]["status"])
    check("judge.kappa_gate", cal["kappa_gate"], ledger["limits"]["judge_uncalibrated"]["kappa_gate"])

    from customgpt_indexer.bench.rubric import WEIGHTS  # noqa: PLC0415

    check("rubric.weights", dict(WEIGHTS), m["rubric_weights"]["value"])

    # ---- the construct-validity finding ----------------------------------
    F, P, R = [], [], []
    perfect_low = 0
    landmines: set[str] = set()
    violations = 0
    for arm in arms:
        sc = json.loads((REPO / "bench/runs" / arm["run"] / "scorecard.json").read_text())
        for r in sc["rows"]:
            c = criterion(r, "faithfulness")
            if c:
                d = c.get("details") or {}
                if not d.get("degraded") and d.get("precision") is not None and d.get("recall") is not None:
                    F.append(c["score"])
                    P.append(d["precision"])
                    R.append(d["recall"])
                    if d["precision"] == 1.0 and c["score"] < 0.5:
                        perfect_low += 1
            a = criterion(r, "anti_hallucination")
            if a:
                d = a.get("details") or {}
                landmines.update(d.get("checked", []))
                violations += len(d.get("violations", []))

    fv = ledger["limits"]["faithfulness_construct_validity"]
    check("faith.n_cells", len(F), fv["n_cells"])
    check("faith.rho_recall", round(spearman(F, R), 4), fv["spearman_vs_recall"], 1e-4)
    check("faith.rho_precision", round(spearman(F, P), 4), fv["spearman_vs_precision"], 1e-4)
    check("faith.precision_mean", round(st.mean(P), 4), fv["precision_mean"], 1e-4)
    check("faith.precision_median", st.median(P), fv["precision_median"], 1e-9)
    check("faith.recall_mean", round(st.mean(R), 4), fv["recall_mean"], 1e-4)
    check("faith.recall_median", round(st.median(R), 4), fv["recall_median"], 1e-4)
    check("faith.precision_exactly_one", f"{sum(1 for x in P if x == 1.0)}/{len(P)}", fv["precision_exactly_one"])
    check("faith.perfect_precision_below_half", perfect_low, fv["perfect_precision_below_half"])
    check("faith.weight", WEIGHTS["faithfulness"], fv["rubric_weight"])

    ah = ledger["limits"]["anti_hallucination_scope"]
    check("landmines.phrases", len(landmines), ah["landmine_phrases"])
    check("landmines.violations", violations, ah["violations"])
    check("landmines.bound", round(1 - 0.05 ** (1 / CORPUS_N), 4), ah["clopper_pearson_upper_bound"], 1e-4)

    # ---- derived headline figures ----------------------------------------
    f, lim = ledger["findings"], ledger["limits"]
    a1 = next(a for a in arms if a["id"] == "a1")
    a5 = next(a for a in arms if a["id"] == "a5")
    check("gap", round(a1["mean"] - a5["mean"], 4), f["luna_vs_baseline_gap"]["value"], 1e-4)
    check("cost_multiple", round(a1["cost_per_doc"] / a5["cost_per_doc"], 1), f["cost_multiple"]["value"], 0.05)
    check("empty_arms", sum(1 for a in arms if a["empty_artifacts"] > 0), f["empty_artifact_arms"]["value"])

    # An empty body is an ERROR now, not an ok row with zero tokens. The guard runs
    # BEFORE scoring, so error rows carry init_md_token_count = None and the old
    # `== 0 and status == ok` predicate matches nothing and reports zero forever —
    # a check that silently passes because it can no longer see its own subject.
    def _empty_rows(tag: str) -> list[dict]:
        sc = json.loads((REPO / "bench" / "runs" / tag / "scorecard.json").read_text())
        return [
            r for r in sc["rows"]
            if r.get("status") != "ok"
            and "empty artefact" in str(r.get("error") or r.get("error_message") or "").lower()
        ]

    burn = [r.get("tokens_out") or 0 for a in arms for r in _empty_rows(a["run"])]
    eb = f["empty_artifact_tokens_burned"]
    check("empty_burn.n", len(burn), eb["n"])
    check("empty_burn.total_matches_arms", len(burn), sum(a["empty_artifacts"] for a in arms))
    check("empty_burn.min", min(burn) if burn else 0, eb["min"])
    check("empty_burn.max", max(burn) if burn else 0, eb["max"])
    check("empty_burn.total", sum(burn), eb.get("total", sum(burn)))

    # Independent corroboration, deliberately NOT the same predicate: if the guard
    # fired on an arm then that arm must ALSO show a failed suite and a non-zero
    # error count. Those come from different fields written by different code, so a
    # mistake in the predicate above cannot satisfy both.
    for a in (x for x in arms if x["empty_artifacts"]):
        sc = json.loads((REPO / "bench" / "runs" / a["run"] / "scorecard.json").read_text())
        check(f"{a['run']}.suite_passed_is_false", sc["suite_passed"], False)
        check(f"{a['run']}.n_error_positive", sc["aggregate"]["n_error"] > 0, True)
        check(f"{a['run']}.n_error_covers_empties",
              sc["aggregate"]["n_error"] >= a["empty_artifacts"], True)
        check(f"{a['run']}.docs_scored_excludes_empties",
              sc["aggregate"]["n_ok"] <= CORPUS_N - a["empty_artifacts"], True)

    # The paired interval that replaced the noise-floor argument.
    pt = f["paired_test"]
    def paired(tag_a: str, tag_b: str) -> tuple[float, float, float, float, int]:
        ra, rb = (
            {r["doc_id"]: r.get("weighted_total") for r in
             json.loads((REPO / "bench/runs" / t / "scorecard.json").read_text())["rows"]
             if r.get("status") == "ok"}
            for t in (tag_a, tag_b)
        )
        d = [ra[k] - rb[k] for k in sorted(set(ra) & set(rb)) if ra[k] is not None and rb[k] is not None]
        n = len(d)
        mean, sd = st.mean(d), st.stdev(d)
        se = sd / math.sqrt(n)
        t975 = 2.131  # df = 15
        return mean, sd, se, t975 * se, n

    mean, sd, se, half, n = paired(tag_of["a1"], tag_of["a5"])
    check("paired.n", n, pt["n"])
    check("paired.mean", round(mean, 4), pt["mean_diff"], 1e-4)
    check("paired.sd", round(sd, 4), pt["sd"], 1e-4)
    check("paired.se", round(se, 4), pt["se"], 1e-4)
    check("paired.ci_low", round(mean - half, 4), pt["ci_low"], 1e-4)
    check("paired.ci_high", round(mean + half, 4), pt["ci_high"], 1e-4)
    # The whole point of the interval is that it spans zero. Assert that, not just the ends.
    check("paired.spans_zero", (mean - half) < 0 < (mean + half), True)

    lq = f["paired_test_luna_qwen"]
    mean2, _, _, half2, _ = paired(tag_of["a5"], tag_of["a9"])
    check("paired_lq.mean", round(mean2, 4), lq["mean_diff"], 1e-4)
    check("paired_lq.spans_zero", (mean2 - half2) < 0 < (mean2 + half2), True)

    # The comparability cluster must exclude the subset arms, or the page contradicts
    # its own footnote by ranking a mean it calls non-comparable.
    cc = f["comparable_cluster"]
    comparable = [a for a in arms if not a.get("subset")]
    top = max(a["mean"] for a in comparable)
    band = [a for a in comparable if a["mean"] >= top - cc["band"]]
    check("cluster.n", len(band), cc["n_arms"])
    check("cluster.excludes_subsets", all(not a.get("subset") for a in band), True)
    check("cluster.cost_multiple",
          round(max(a["cost_per_doc"] for a in band) / min(a["cost_per_doc"] for a in band), 1),
          cc["cost_multiple"], 0.05)

    cvd = f["cheapest_vs_dearest"]
    # An arm that completed ZERO documents has no measurement: no mean, and a $0
    # cost that means "it failed before spending", not "it is the cheapest". Rank
    # it and you crown the arm that did nothing, which is the same survivorship
    # error the doc gate exists to prevent — and it divides by zero on the way.
    # Live case: a10-deepseek, HTTP 404 on all 16 documents.
    measured = [a for a in arms if a["docs_scored"] > 0]
    check("cheap_dear.excludes_unmeasured",
          sorted(a["id"] for a in arms if a["docs_scored"] == 0),
          sorted(cvd.get("excludes_unmeasured", [])))
    cheap = min(measured, key=lambda a: a["cost_per_doc"])
    dear = max(measured, key=lambda a: a["cost_per_doc"])
    check("cheap_dear.cost_multiple", round(dear["cost_per_doc"] / cheap["cost_per_doc"], 1),
          cvd["cost_multiple"], 0.05)
    check("cheap_dear.score_delta", round(dear["mean"] - cheap["mean"], 4), cvd["score_delta"], 1e-4)
    check("cheap_dear.full_range",
          round(max(a["mean"] for a in measured) - min(a["mean"] for a in measured), 4),
          cvd["full_range"], 1e-4)

    # Cell attrition, and that it really is concentrated in the failing arms.
    att = lim["judged_cell_attrition"]
    per_arm = {}
    for a in arms:
        sc = json.loads((REPO / "bench/runs" / a["run"] / "scorecard.json").read_text())
        per_arm[a["id"]] = sum(
            1 for r in sc["rows"]
            for c in r.get("criteria", [])
            if c["name"] == "faithfulness"
            and not (c.get("details") or {}).get("degraded")
            and (c.get("details") or {}).get("precision") is not None
        )
    check("attrition.n_judged", sum(per_arm.values()), att["n_judged"])
    check("attrition.kimi", per_arm["a13"], att["kimi_cells"])
    check("attrition.gpt5nano", per_arm["a3"], att["gpt5nano_cells"])

    # Provenance honesty: the page must not call these runs "committed code".
    cp = lim["code_provenance"]
    dirty = 0
    prompts = set()
    for a in arms:
        p = json.loads((REPO / "bench/runs" / a["run"] / "scorecard.json").read_text())["provenance"]
        dirty += 1 if p["code"]["git_dirty"] else 0
        prompts.add(p["judge"]["prompt_sha256"]["combined"])
    check("provenance.n_dirty", dirty, cp["n_dirty"])
    check("provenance.one_judge_prompt", len(prompts), 1)
    check("provenance.judge_prompt_sha", next(iter(prompts))[:8], cp["judge_prompt_sha256_prefix"])

    # ---- PROSE ------------------------------------------------------------
    # Everything above checks numeric FIELDS. Nothing above reads a sentence, and
    # that gap once certified a page whose table was correct and whose entire
    # narrative still quoted a superseded run — "260 claims checked" printed in
    # green over prose that had never been looked at.
    #
    # So: every figure appearing in a published sentence must also exist as a
    # computed value somewhere in the ledger. Scores, money and counts over a
    # thousand are the shapes that actually went stale (0.0190, 0.0544, 47.7,
    # 294,753, 38,827). Small integers are left alone — they are things like
    # "4 of 16" and are regenerated with their entry.
    known: set[str] = set()

    def harvest(node) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                if k not in {"_corrections", "_meta"}:
                    harvest(v)
        elif isinstance(node, list):
            for v in node:
                harvest(v)
        elif isinstance(node, (int, float)) and not isinstance(node, bool):
            known.add(f"{node}")
            known.add(f"{node:,}")
            # Thousands-separated forms too: the page renders 3849.0 as "3,849",
            # and a check that cannot recognise its own output is not a check.
            known.add(f"{node:,.0f}")
            known.add(f"{int(node)}" if float(node).is_integer() else f"{node}")
            if isinstance(node, float):
                for p in (1, 2, 3, 4):
                    known.add(f"{node:.{p}f}")
                    known.add(f"{node:,.{p}f}")
                known.add(f"{abs(node):.4f}")
                known.add(f"{node:+.4f}")

    harvest(ledger)
    # Derived shapes the page legitimately prints: percentages and simple ratios
    # computed from two ledger values at render time.
    for a in arms:
        if a["docs_scored"]:
            known.add(f"{100 * (CORPUS_N - a['gate_n']) / CORPUS_N:.0f}")
        known.add(f"{a['gate_n']}")

    # A figure, but not a version number inside an identifier. `gemini-2.5-flash`
    # and `kimi-k2.6` are names, not claims, so a digit touching a letter or hyphen
    # on either side is skipped. Trailing punctuation is not part of the number.
    NUM = re.compile(r"(?<![A-Za-z0-9.\-])\d[\d,]*(?:\.\d+)?(?![A-Za-z0-9\-])")

    # Constants that come from outside the scorecards - published rate-card
    # thresholds, and a literal value a model returned that is quoted verbatim.
    # They are legitimately in prose and have no computed counterpart, so they are
    # named here rather than silently tolerated by a loose pattern.
    external = set(str(x) for x in ledger.get("_meta", {}).get("external_constants", []))

    def prose(node, path="") -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        if isinstance(node, dict):
            for k, v in node.items():
                if k not in {"_corrections", "_meta", "source", "note"}:
                    out += prose(v, f"{path}.{k}")
        elif isinstance(node, list):
            for i, v in enumerate(node):
                out += prose(v, f"{path}[{i}]")
        elif isinstance(node, str) and len(node) > 40:
            out.append((path, node))
        return out

    for path, text in prose(ledger):
        for tok in NUM.findall(text):
            tok = tok.rstrip(",.")
            bare = tok.replace(",", "")
            try:
                val = float(bare)
            except ValueError:
                continue
            # Only audit the shapes that go stale silently.
            interesting = ("." in tok and val < 100) or val >= 1000
            if not interesting:
                continue
            if 1900 <= val <= 2100 and "." not in tok:
                continue  # a year
            if tok in known or bare in known or tok in external or bare in external:
                continue
            checks += 1
            failures.append(
                f"prose {path}: figure {tok!r} is not a computed value anywhere in the ledger"
            )

    print(f"{checks} claims checked")
    if failures:
        print(f"\n{len(failures)} FAILED — do not publish:\n")
        for x in failures:
            print(f"  x {x}")
        return 1
    print("all reproducible from committed scorecards")
    return 0


if __name__ == "__main__":
    sys.exit(main())
