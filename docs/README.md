# Documentation

This tree follows the [Diátaxis](https://diataxis.fr/) framework. Every page is exactly **one** of these four types — never a blend — so you know what mode you're in before you start reading.

| Quadrant | When to read | When to write |
|---|---|---|
| **Tutorials** | You are new and want to be guided to a first success. | You're teaching a beginner; one happy-path, no choices. |
| **How-To** | You know what you want; you need the recipe. | You're answering *"how do I do X?"*; assume setup is done. |
| **Reference** | You need to look up an exact fact (field, flag, error code). | You're documenting an interface; exhaustive, terse, generated where possible. |
| **Explanation** | You want to understand why the system is the way it is. | You're discussing trade-offs, mental models, design decisions. No steps, no commands. |

## Map of this tree

```
docs/
├── README.md                       (you are here)
├── tutorials/
│   └── 01-quickstart.md            zero-to-first-init.md in 15 min
├── how-to/
│   ├── extract-a-pdf.md
│   ├── extract-a-docx.md
│   ├── run-the-bench.md
│   ├── run-the-hitl-suite.md       HITL: submit curated docs to the live API, render review reports
│   ├── run-the-ui.md               operator console at http://<api>:8000/
│   ├── calibrate-the-judge.md
│   ├── add-a-new-parser.md
│   ├── tune-cost-tier.md
│   └── deploy-to-prod.md
├── reference/
│   ├── api.md                      POST /tasks, GET /tasks/{id}, DELETE /tasks/{id}
│   ├── metadata-schema.md          DocumentMetadata fields (current shape)
│   ├── init-md-template.md         init.md structure (frontmatter + body sections)
│   ├── settings.md                 every Settings field + env var
│   ├── cli.md                      bench CLI subcommands
│   ├── cost-tiers.md               low → ultrahigh model mapping
│   ├── error-codes.md              task statuses, redaction, failure modes
│   └── sample-request.json         copy-pasteable test payload
└── explanation/
    ├── spec.md                     authoritative design doc
    ├── architecture.md             request flow + why FastAPI/Celery/Azure
    ├── prompt-injection-defense.md trust boundary, sentinel, polite-reclass
    ├── llm-judge-and-calibration.md kappa, gates, multi-trial math
    ├── pluggable-parser-design.md  DocumentParser Protocol
    ├── why-init-md.md              Karpathy LLM-wiki, Anthropic CR, RAPTOR
    └── dataset-plan.md             customer-anchored bench dataset rationale
```

## Conventions

- Each page opens with a one-line subtitle declaring its quadrant: *"Tutorial — …", "How-to — …", "Reference — …", "Explanation — …"*.
- All commands are runnable as written. We use `docker compose run --rm dev …` for Python; `curl` from the host for HTTP calls; `npm` (none in this repo yet) on the host.
- Cross-links use repo-root relative paths (`../reference/api.md`), not absolute URLs.
- Length target: 150–400 lines per page. If a page is longer, it's probably two pages pretending.
