"""Meta-evaluation framework: rubric-based LLM-as-judge that scores ANY
artifact (plan, schema, agent loop, prompts, API, bench, tests, dataset).

Same eval discipline we apply to init.md generation, applied recursively
to the engineering artifacts that produce it. Used to drive iterative
improvement: score → identify <4/5 criteria → apply recommended fixes
→ re-score until each artifact passes its rubric.
"""
