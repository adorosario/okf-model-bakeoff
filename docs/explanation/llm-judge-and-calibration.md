# LLM Judge and Calibration

*Explanation — why Cohen's quadratic-weighted kappa, why the 0.60 / 0.80 gates, how multi-trial averaging cuts noise, and why a "degenerate" calibration set must return NaN.*

The bench's LLM judge produces a number between 0 and 1 per criterion per document. That number means nothing until you measure how well it agrees with a human grading the same artefact. Calibration is that measurement.

## Why we judge at all

Two of the seven rubric criteria are LLM-graded: `faithfulness` (does the `init.md` say only things the source supports?) and `coverage` (does it include the propositions the gold set says it must?). The remaining five — `metadata_accuracy`, `anti_hallucination`, `format_compliance`, `citation_validity`, `token_efficiency` — are deterministic Python checks against the gold YAMLs.

The deterministic checks alone aren't enough: faithfulness is a semantic property. A summary can be format-perfect, citation-valid, the right length, with the right metadata, and still hallucinate the document's main claim. Only judgment catches that — human or model.

## Why kappa, specifically

A judge that scores 0.85 and a human who scores 0.80 don't disagree by 0.05 in any meaningful sense — both scores fall in the "strong" band of the rubric. What we care about is whether they put each artefact in the same **bin**.

Cohen's kappa measures inter-rater agreement on categorical / ordinal data, corrected for chance. We use the **quadratic-weighted** variant because:

- The score scale is ordinal (5 bins: 0.0–0.2, 0.2–0.4, …, 0.8–1.0).
- Disagreement at distance 4 (0.0 vs 1.0) is much worse than disagreement at distance 1 (0.6 vs 0.8). Quadratic weights penalize 16× harder for a 4-bin gap than for a 1-bin gap (`(i-j)² / (n-1)²`).
- Linear weights (which would penalize 4× harder) under-weight catastrophic disagreement; unweighted kappa over-weights them by treating any disagreement as equal.

The math (`_quadratic_weighted_kappa` in `bench/calibrate.py`):

```
kappa = 1 - sum(w_ij * O_ij) / sum(w_ij * E_ij)
```

where `w_ij = (i-j)² / (n-1)²`, `O` is the observed agreement matrix, `E` is the expected-by-chance matrix from the marginals.

`kappa = 1.0` is perfect agreement; `0.0` is chance; negatives are worse than chance.

## The two gates

From Landis & Koch (1977), the standard interpretation table for kappa:

| Range | Strength of agreement |
|---|---|
| < 0.00 | Poor (worse than chance) |
| 0.00 – 0.20 | Slight |
| 0.21 – 0.40 | Fair |
| 0.41 – 0.60 | Moderate |
| **0.61 – 0.80** | **Substantial** |
| **0.81 – 1.00** | **Almost perfect** |

We adopt the two upper bands as gates:

- **`KAPPA_GATE_PUBLISHABLE = 0.60`** — judge scores can be reported as a baseline number alongside the kappa. Below this we don't claim the judge agrees with humans.
- **`KAPPA_GATE_AUTHORITATIVE = 0.80`** — judge scores can stand in for human ratings on un-graded items in the bench suite. Below this, every reported number needs the kappa printed next to it.

These gates are NOT the bench's `DOC_GATE` or `SUITE_MEAN_GATE` — those are about output quality. Kappa gates are about whether we trust the measuring instrument.

## What `nan` means (F13)

`_quadratic_weighted_kappa` returns `float("nan")` when the denominator `num_e` is zero. That happens when every expected-disagreement weight is zero — i.e., when the marginals make disagreement impossible. Concretely: when all human scores AND all judge scores fall into a single bin.

The naïve fix would be to return `1.0` ("perfect agreement, both vectors identical") or `0.0` ("no signal"). Both lie:

- Returning `1.0` claims a real agreement signal where there is none. A calibration set of 10 items, all rated `0.85` by the human and `0.85` by the judge, doesn't tell you anything about whether the judge would agree on a 0.20 case.
- Returning `0.0` claims chance-level disagreement where there is no disagreement to measure.

The honest answer is: **the input is degenerate; the measurement is undefined.** F13 returns `nan` and `gate_publishable` / `gate_authoritative` return `False` for a `nan` kappa. The CLI prints `kappa: nan (degenerate)` and the verdict line says "DEGENERATE; kappa undefined (zero expected disagreement — all human and judge scores collapsed to a single bin). Add varied calibration items spanning 0..1."

The fix is in the calibration set, not in the math.

## Multi-trial averaging math

A single LLM-judge call has noise — the same call to the same model on the same input can return scores varying by ±0.05 to ±0.10. We measured this on identical re-runs of the bench at `--trials 1`:

- Per-doc judge score: p99 noise ≈ **0.067**.
- Suite-mean score: noise ≈ **0.022**.

The bench `--threshold 0.10` and `--suite-threshold 0.04` defaults are tuned above these floors — a regression flagged by `bench diff` is real.

`--trials N` runs the loop N times per document and averages each criterion's score. Standard noise-reduction math: the standard error of a mean over N independent samples scales as `σ / √N`. Concretely:

| `--trials` | Per-doc noise (approx) | Cost |
|---|---|---|
| 1 | 0.067 | 1× |
| 3 | 0.039 | 3× |
| 5 | 0.030 | 5× |
| 10 | 0.021 | 10× |

Diminishing returns kick in by `--trials 5`. Use 1 for fast dev, 3 for noise-tolerant baselines, 5 for publication-grade numbers.

The aggregation (`_aggregate_trials` in `runner.py`) records per-criterion `{mean, std, min, max, n}` so the noise floor is observable in the scorecard rather than hidden behind the mean. F10 also makes per-trial outputs auditable so reported scores match observable artefacts.

## Why cross-model judging matters

If the same model that **wrote** the `init.md` also **judges** it, the judge agrees with the writer's mistakes — confirmation bias baked into the architecture. Karpathy ship-blocker.

The fix: when `ANTHROPIC_API_KEY` is set, judge calls route to Claude Sonnet 4.5 instead of the same Azure deployment that ran Compose. Independent failure modes mean a high judge score actually carries information.

This makes the calibration story slightly subtler: the kappa we measure is between **the human** and **the cross-model judge**, not between the human and Compose. The two are close (Claude reading `gpt-5.5`'s `init.md` against the source) but not identical. Re-calibrate when:

- The judge model changes (`ANTHROPIC_JUDGE_MODEL`).
- The judge prompt changes (`bench/scorers/llm_judge.py`).
- The rubric weighting changes (`bench/rubric.py:WEIGHTS` or `THRESHOLDS`).
- The metadata schema changes (`models.DocumentMetadata`).

A bumped `judge_prompt_version` in the calibration YAML keeps the historical record so older calibration runs aren't confused with new ones.

## A worked example

Suppose 10 calibration items, human-rated:

```
0.95, 0.85, 0.85, 0.70, 0.65, 0.60, 0.45, 0.30, 0.25, 0.10
```

Judge produces:

```
0.90, 0.85, 0.80, 0.75, 0.55, 0.65, 0.40, 0.45, 0.20, 0.15
```

Bin both into 5 quintiles:

```
human bin:  4, 4, 4, 3, 3, 3, 2, 1, 1, 0
judge bin:  4, 4, 4, 3, 2, 3, 2, 2, 1, 0
```

Confusion-matrix-driven kappa lands around 0.80 — `gate_authoritative` passes. The MAE is `~0.05`. One "big disagreement" (`> 0.20`) on item 8 (human 0.30, judge 0.45) — worth investigating manually; usually flags either a rubric ambiguity or a prompt bug.

## What to do when kappa fails

| Diagnosis | Fix |
|---|---|
| `kappa: nan (degenerate)` | Add varied items spanning 0..1 to the calibration YAML. |
| `kappa < 0.40` (broken) | Re-read the judge prompt; the rubric is probably ambiguous. |
| `kappa 0.40-0.60` (moderate) | Tune the judge prompt — add anchor examples for the bins where disagreement clusters. |
| `kappa 0.60-0.80` (publishable) | Report kappa alongside the mean. Calibration set probably needs more items. |
| One item with `abs_error > 0.5` | Read it manually. It's almost always a real bug, not noise. |

## Where this lives

- `src/customgpt_indexer/bench/calibrate.py` — kappa math, `CalibrationResult`, gates.
- `src/customgpt_indexer/bench/cli.py:cmd_calibrate` — the entry point.
- `src/customgpt_indexer/bench/scorers/llm_judge.py` — what the judge prompt actually says.
- `src/customgpt_indexer/bench/rubric.py` — the rubric criteria, weights, thresholds.

## Next

- The recipe: `../how-to/calibrate-the-judge.md`.
- The bench loop the kappa is measured against: `../how-to/run-the-bench.md`.
- The architecture: `architecture.md`.
