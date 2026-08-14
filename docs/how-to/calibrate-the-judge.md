# How to calibrate the LLM judge

*How-to — assumes a recent bench run exists; produces a Cohen's quadratic-weighted kappa between human ratings and the judge for one criterion.*

The bench's LLM-as-judge is just another model. Until you measure its agreement with a human on a held-out, hand-rated set, judge-mean numbers don't mean anything. This recipe walks through one criterion (`faithfulness` is the canonical first target) end-to-end.

## Pre-reqs

- A bench run whose outputs you want to grade. Run it first: `bench run --tag v0.1.0 --trials 3`.
- ~30 minutes for a 10-item calibration set, ~90 minutes for a 25-item one.

## 1. Generate a starter calibration file

```bash
docker compose run --rm dev python -m customgpt_indexer.bench.cli \
  calibrate-template \
  --criterion faithfulness \
  --out bench/calibration/faithfulness.yaml
```

This writes a YAML with the rubric instructions and one stub item. The rubric scale is what the human is grading against:

```
1.00 = perfect — no errors a human reviewer would catch
0.80 = strong — minor cosmetic issues only
0.60 = adequate — some clear flaws but usable
0.40 = weak — multiple errors / omissions
0.20 = poor — wrong on most load-bearing claims
0.00 = broken — fabrication / wrong document_type / etc.
```

## 2. Hand-rate the items

Open `bench/calibration/faithfulness.yaml` in an editor. Replace the stub `items:` list with one entry per artefact you want to grade. Each entry must point at a per-doc `GenerateResult` JSON inside the bench run:

```yaml
criterion: faithfulness
judge_model: "anthropic:claude-sonnet-4-5-20250929"
judge_prompt_version: "v1.0"
annotator: "alden"
annotated_at: "2026-04-27"
items:
  - artifact_path: "bench/runs/v0.1.0/outputs/faq_short_001.json"
    human_score: 0.85
    notes: "Faithful summary; one minor date ambiguity in TL;DR."
  - artifact_path: "bench/runs/v0.1.0/outputs/contract_msa_001.json"
    human_score: 0.95
    notes: "Verbatim quotes from §3 are exact; entities accurate."
  - ...
```

**Hard rule:** rate IN ISOLATION. Don't peek at the LLM-judge score in `scorecard.json` until you're done. The `notes` field is for the audit trail — explain *why*.

Aim for **at least 10 items** spread across the 0..1 range. A degenerate set (all human scores in one bin) makes kappa mathematically undefined — the calibrate command will return `nan` and refuse to gate.

## 3. Run the calibration

```bash
docker compose run --rm dev python -m customgpt_indexer.bench.cli \
  calibrate \
  --criterion faithfulness \
  --tag v0.1.0
```

This:

1. Loads `bench/calibration/faithfulness.yaml`.
2. Reads `bench/runs/v0.1.0/scorecard.json` and pulls each item's `criteria[name=faithfulness].score`.
3. Bins both human and judge scores into 5 quintiles.
4. Computes quadratic-weighted Cohen's kappa, Pearson correlation, MAE, and a count of "big" disagreements (`|human - judge| > 0.20`).
5. Prints a verdict and writes `bench/runs/v0.1.0/calibration/faithfulness.json` for audit.

## 4. Interpret the verdict

Two gates are checked, both from Landis & Koch (1977):

| Gate | Threshold | Meaning |
|---|---|---|
| `KAPPA_GATE_PUBLISHABLE` | ≥ 0.60 | "Substantial agreement" — judge scores can be reported as a baseline number. |
| `KAPPA_GATE_AUTHORITATIVE` | ≥ 0.80 | "Almost perfect" — judge scores can stand in for human ratings on un-graded items. |

Verdicts the report can print:

| Verdict | What it means |
|---|---|
| `AUTHORITATIVE (≥0.80)` | Use judge scores in dashboards. Re-calibrate when judge model or prompt changes. |
| `PUBLISHABLE (≥0.60)` | OK to report; flag the kappa alongside the mean. |
| `MODERATE (≥0.40)` | Tune the judge prompt — add anchors, examples, stricter rubric. |
| `FAIR / BROKEN (<0.40)` | Do not report judge scores. Either prompt is wrong or rubric is ambiguous. |
| `DEGENERATE; kappa undefined` | All scores collapsed to one bin (variance ≈ 0). Add varied items spanning 0..1 (F13). |

The `DEGENERATE` case returns `nan` for kappa and forces both gates to fail. This is intentional: the prior code would happily print `kappa = 1.0` when both vectors were identical-and-degenerate, lying about a real signal. F13 makes that visible.

The CLI exits **0** on `gate_publishable == True` (kappa ≥ 0.60), **1** otherwise — wire it into CI on the same workflow that runs the bench.

## 5. Re-calibrate when

You must re-run calibration whenever ANY of these change:

- The judge model (`ANTHROPIC_JUDGE_MODEL`).
- The judge prompt (`src/customgpt_indexer/bench/scorers/llm_judge.py`).
- The rubric weighting (`src/customgpt_indexer/bench/rubric.py`).
- The metadata schema (changes what the judge has to verify against).

Bumping `judge_prompt_version` in the YAML keeps the historical record so older calibration runs aren't confused with new ones.

## Tips

- For a multi-criterion calibration, repeat the flow with `--criterion coverage`, then `--criterion citation_discipline`, etc. Each gets its own YAML and its own kappa.
- 25 items is the inflection point: below it kappa variance is large, above it the marginal information per item drops off fast.
- If a single item disagrees badly (`abs_error > 0.5`), look at it manually — it usually surfaces a real prompt bug, not noise.

## Next

- Why kappa, why these gates, the math: `../explanation/llm-judge-and-calibration.md`.
- The full bench loop that produced the scores you're calibrating: `run-the-bench.md`.
