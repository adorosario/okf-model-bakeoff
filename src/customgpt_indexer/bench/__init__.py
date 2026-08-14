"""Benchmark + evaluation framework.

Goal: measure init.md generation quality on a curated reference dataset, with
deterministic + LLM-as-judge scorers, so we can detect regressions across
prompt/model/pipeline changes.

Rubric (weights sum to 1.0):

    Faithfulness        0.30  — no hallucinated facts. Per-claim grounding.
    Coverage            0.25  — gold-checklist of must-cover points.
    Metadata accuracy   0.20  — title, document_type, domain, dates,
                                entities precision/recall vs gold.
    Format compliance   0.10  — frontmatter + required sections present.
    Citation validity   0.10  — every [§ heading] anchor matches outline.
    Token efficiency    0.05  — within budget; not wasted on filler.

Per-doc total score = weighted sum, in [0.0, 1.0].

A run produces one scorecard JSON; two scorecards can be diffed for
regression detection.
"""
