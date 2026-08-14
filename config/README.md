# config/

Two files live here, and they answer the only two questions a benchmark
number cannot be read without: **what did it cost** (`model_rates.yaml`) and
**what actually ran** (`arms.yaml`).

---

## `arms.yaml` — the bake-off's independent variable, as data

Added by the Bake-off workstream (2026-08-06) so that "which models produced
this scorecard" is a fact on disk rather than a string a human typed after
`--arm`.

### The failure it closes

`--arm` used to resolve like this: look the id up in `config/arms.yaml` (which
did not exist), else treat it as a `loop.COST_TIER_MODELS` tier, else fall
through to `loop._resolve_deployments`, which **never crashes** — an unknown
tier logs a warning and returns the `.env` default deployments. So
`bench run --tag luna-v1 --arm a5-luna` would have produced a scorecard
labelled `a5-luna` containing `gpt-4.1-mini`'s numbers, and nothing
downstream could have detected it.

That is not a hypothetical: it is defect D4 in `bench/runner.py`'s own header.

### The second failure it closes: **a rate row proves arithmetic, not availability**

Rev 1 of `arms.yaml` passed every gate in the table below and still had **four
of nine arms pointed at Azure deployments that do not exist**. All four
returned `404 DeploymentNotFound` the first time anyone actually called them:

| arm | was | status |
|---|---|---|
| `a2-4o-mini` — **the incumbent baseline** | `azure:gpt-4o-mini` | 404 |
| `a0` compose | `azure:gpt-4.1` | 404 |
| `a4-41nano` | `azure:gpt-4.1-nano` | 404 |
| `a6-54nano` | `azure:gpt-5.4-nano` | 404 |

Every one of those models had a correct, freshly verified rate row. Not one
row was wrong — they were answering a different question. `verified_on` means
*this is what the vendor charges*; it has never meant *this repo can call
this*. Those two facts fail independently, and the priced-but-absent
combination is the nastier one, because it is green in CI and then burns the
run at the first API call. The arm at the centre of the whole experiment
("gpt-4o-mini is the worst of the cheap tier") was one of them: an unrunnable
baseline does not make the bake-off wrong, it makes it *unfalsifiable*.

So availability is now a **separately dated fact**, recorded in two places:

* per arm, in `arms.yaml`: `deployment_verified_on`, `deployment_status`, and
  `observed_models` — what the API reported back, which is the only evidence
  that the id we send is the model we get;
* per row, in `model_rates.yaml`: an `availability:` block with the same
  fields. `price()` does not read it and it cannot change a number, exactly
  like `context:` and `deprecation:`.

Only **three** Azure deployments exist on this subscription: `gpt-4.1-mini`,
`gpt-5.5`, `gpt-5-nano`. Everything else moved to `openai:` (which is also
what the user asked for). The re-probe command lives in the `model_rates.yaml`
header; it makes one ~20-token call per model through this repo's own provider
layer — a `models.list()` would not do, because listing proves a catalogue
entry and only calling proves a deployment.

**The limit of this, stated plainly:** nothing in CI re-probes, because the
offline suite has no credentials. `validate_arm` proves an arm is *priced* and
*routable*; it cannot prove it is *reachable*. `deployment_verified_on` decays
silently the way `verified_on` would without its 180-day test. Re-probe before
any paid run rather than trusting a date. Tracked as
`known_gaps -> priced_rows_are_not_availability`.

### The rule

`bench/cli.py::validate_arm` runs **before** the first API call and refuses
anything it cannot prove:

| Refused when | Because |
|---|---|
| the arm id is not in `arms.yaml` | a typo would otherwise become a fallback |
| `extract`/`compose` missing, or not `provider:model` | an arm that does not name its models cannot be shown to have run them |
| a named model has **no rate row** | its cost column would be `null`, which is comparable to nothing |
| a named model is in the price book's `unpriced:` | same, but with a reason attached |
| `mode` is not implemented by this build | an ignored mode silently runs the default pipeline shape |
| `ship: false` without `--allow-unshippable-arm` | a retiring model must never be benchmarked and then quietly promoted |
| `cost_tier` unknown to `loop.COST_TIER_MODELS` | `_resolve_deployments` would fall back to `.env` under this label |
| `cost_tier` maps to models **other than** the arm's own `extract`/`compose` | two sources of truth for one answer; the run would use one and the label the other |
| no `cost_tier` **and** this build cannot route explicit model ids | the run would execute `.env` defaults under the arm's label |

There is no `--force` that keeps the arm label. The two escapes that exist —
`--allow-unshippable-arm`, and the routing flag below — each require a human
to assert something the machine genuinely cannot check.

### The nine Western arms

Verified 2026-08-06: every model priced from `model_rates.yaml`, every model
called live, and every arm driven end-to-end through `run_loop` under
`loop.explicit_model_routing` with the models the loop reported using checked
against the models the arm declares.

| arm | extract → compose | provider | priced | live | routing | ship |
|---|---|---|---|---|---|---|
| `a0-gpt41mini-gpt41` | `gpt-4.1-mini` → `gpt-4.1` | openai | yes | yes | explicit_models | yes |
| `a1-shipped-xhigh` | `gpt-4.1-mini` → `gpt-5.5` | **azure** | yes | yes | `cost_tier: xhigh` | yes |
| `a2-4o-mini` | `gpt-4o-mini` → `gpt-4o-mini` | openai | yes | yes | explicit_models | yes |
| `a3-5nano` | `gpt-5-nano` → `gpt-5-nano` | **azure** | yes | yes | `cost_tier: low` | yes |
| `a4-41nano` | `gpt-4.1-nano` → `gpt-4.1-nano` | openai | yes | yes | explicit_models | **no** (retires 2026-10-23) |
| `a5-luna` | `gpt-5.6-luna` → `gpt-5.6-luna` | openai | yes | yes | explicit_models | yes |
| `a6-54nano` | `gpt-5.4-nano` → `gpt-5.4-nano` | openai | yes | yes | explicit_models | yes |
| `a7-gemini25fl` | `gemini-2.5-flash-lite` (both) | gemini | yes | yes | explicit_models | yes |
| `a8-gemini31fl` | `gemini-3.1-flash-lite` (both) | gemini | yes | yes | explicit_models | yes |

Two arms stay on Azure **on purpose**, and neither is an oversight:

* **`a1-shipped-xhigh`** is the shipped default and the cost anchor every
  other arm is quoted against. Production runs it on Azure; quoting the anchor
  off a different endpoint would silently rebase every comparison in the
  bake-off. Both its deployments were probed live.
* **`a3-5nano`** *is* the `low` cost tier. `COST_TIER_MODELS["low"]` names the
  bare Azure deployment, so repointing this arm at `openai:` would break the
  tier cross-check and cost it its only working routing path.

`a4-41nano` is the one place `deployment_status: live` and `ship: false` are
both true. They answer different questions — reachable **today**, unshippable
**always** — and neither field may be read as the other.

### The five OpenRouter arms (rev 3, 2026-08-07)

The Chinese-lab flash tier, added to answer the one question bakeoff3 could
not: whether models priced an order of magnitude below `a5-luna` close enough
of its 0.019 quality gap to the shipped arm (measured judge noise floor
≈ 0.067/doc) to change the recommendation.

| arm | model (both passes) | priced | live | smoke latency | notes |
|---|---|---|---|---|---|
| `a9-qwen37flash` | `qwen/qwen3.7-flash` | yes | yes | 5.73 s | context-tiered from 32K; reasoning on by default |
| `a10-deepseekv4flash` | `deepseek/deepseek-v4-flash-0731` | yes | yes | 6.88 s | flat rate, 1,048,576-token window |
| `a11-seed16flash` | `bytedance-seed/seed-1.6-flash` | yes | yes | 3.29 s | context-tiered from 128K |
| `a12-qwen332b` | `qwen/qwen3-32b` | yes | yes | 5.25 s | generation control; **repinned 2026-08-10 to Alibaba for the full 131,072 window** |
| `a13-kimik26` | `moonshotai/kimi-k2.6` | yes | yes | 4.29 s | quality ceiling, not a cost candidate |

Smoke = one real json-mode completion per arm through `resolve_provider(...)
.complete(...)`, 2026-08-07. Every one returned a JSON **object**, reported
the pinned endpoint, and reconciled `price()` against the broker's own
`usage.cost` to within 8-decimal rounding.

#### OpenRouter is a broker, so the catalogue price is a floor

`GET /models` publishes one price per model — the **cheapest endpoint's**
price. An unpinned request may be served by any healthy endpoint, and the
spread is not cosmetic (measured 2026-08-07 from `GET /models/<id>/endpoints`):

| model | cheapest | dearest | spread |
|---|---|---|---|
| `inclusionai/ling-3.0-flash` | Novita $0.021/$0.063 | DeepInfra $0.075/$0.220 | 3.6x / 3.5x |
| `qwen/qwen3-32b` | DeepInfra $0.08/$0.28 *(not pinned — see below)* | Groq $0.29/$0.59 | 3.6x / 2.1x |
| `deepseek/deepseek-v4-flash-0731` | DeepInfra $0.09/$0.18 | Phala $0.20/$0.40 | 2.2x / 2.2x |
| `moonshotai/kimi-k2.6` | Baidu $0.5795/$2.44 | Together $1.20/$4.50 | 2.1x / 1.8x |

`price()` is keyed on the model id and has no provider dimension — correctly,
because the fix belongs at the **request**, not at the pricer. So every
`openrouter:*` call carries `provider: {"only": [<tag>], "allow_fallbacks":
false}`, the response's `provider` field is checked against the pin, and a
mismatch **raises rather than being priced**. Each rate row carries a `route:`
block naming the endpoint its numbers belong to, and
`tests/test_openrouter_provider.py` fails the build if that block and
`providers/openrouter.py::PINNED_ROUTES` disagree. A model with no pin raises
before the call.

Two pinned rates are **promotional** rather than list — Novita's ling
(-65%) and Baidu's kimi (-39%), recorded as `route.promotional_discount`.
A bake-off winner whose margin depends on a promotion is a different
recommendation from one that does not.

#### `a12-qwen332b`: price and window come from different endpoints

The catalogue advertises 131,072 tokens *and* $0.08/$0.28. Those are never
true together. Re-probed 2026-08-10 (5 endpoints, per 1M in/out):

| endpoint | rate | window | max output | usable? |
|---|---|---|---|---|
| DeepInfra | $0.08/$0.28 | 40,960 | 16,384 | yes, but 400s on 2 corpus docs |
| Nebius | $0.10/$0.30 | 40,960 | — | same window limit |
| Alibaba | $0.104/$0.416 | 131,072 | 8,192 | **no — empty 200s** |
| **SiliconFlow (pinned)** | **$0.14/$0.57** | **131,072** | **131,072** | **yes** |
| Groq | $0.29/$0.59 | 131,072 | 40,960 | yes, dearest |

**Repinned twice on 2026-08-10, and both reasons generalise.**

*First:* Rev 2 pinned the cheapest route and recorded its 40,960 window
honestly, reasoning that ~14K tokens/document cleared it with room. Two
documents did not: `gutenberg_alice_excerpt` (49,491 tokens) and
`wikipedia_table_of_contents_layout` (45,816) both returned HTTP 400. So the
cn1 scorecard's **0.8393 was a mean over the 13 documents this arm had
self-selected by failing on the two longest**, while every other arm was
averaged over 16. Documenting a limit does not stop it binding. A price
available on only part of the corpus is not the arm's price — it is a
different denominator — and the arm whose entire job is to be the
price-comparable *generation control* is the last one that can afford an
incomparable one.

*Second:* the fix pinned **Alibaba**, the cheapest 131,072 route, on the
strength of a 20-token ping that returned without raising. Alibaba answers
`json_mode` with an **empty HTTP 200** — no text, no `usage` block, no `cost`,
no `finish_reason`, no `provider` field — and raises nothing. Every document
came back empty; only the CN1 empty-artefact gate caught it, as error rows.

> **A rate row proves arithmetic, not availability** — and one level further
> in: **an endpoint that answers is not an endpoint that works.** Probe for
> *content* (non-empty text, a usage block, a finish_reason), never for the
> absence of an exception.

SiliconFlow is the cheapest route that serves the full window *and* returns
content, verified by a content probe (2,039 in / 506 out, `finish_reason:
"stop"`, real JSON body, reported `usage.cost`). At $0.14/$0.57 it brackets
the `a2` incumbent gpt-4o-mini ($0.15/$0.60) — above on input, below on output
— so a12 remains a fair control. Its 131,072-token output ceiling also retires
the output-cap question; `tests/test_openrouter_provider.py` now asserts, for
*every* pinned row, that its cap covers the `init_md_token_cap + 2048` Compose
requests.

#### Two brief models have no arm: **availability does not prove usability**

Rev 2's lesson was *a rate row proves arithmetic, not availability*. These add
a third failure mode — priced, deployed, answering, and **wrong**:

| model | priced | reachable | why no arm |
|---|---|---|---|
| `openrouter:inclusionai/ling-3.0-flash` | yes ($0.021/$0.063 — cheapest row in the book) | yes | HTTP 400 on `response_format=json_object`: *"does not support feature: structured-outputs"*. `response_format` is absent from `supported_parameters` on **both** its endpoints, so no route supports it. The extract pass calls with `json_mode=True`. |
| `openrouter:qwen/qwen3.5-flash-02-23` | yes ($0.065/$0.26) | yes | In json-mode it returns the bare float `-1.0000000000000002e+308` instead of an object — 5/5 attempts, two system prompts, two user messages, `finish_reason: "stop"`, billed in full. Single endpoint, so no other route to try. |

Both pass **every** gate in `validate_arm` — priced, fresh, namespaced,
reachable — and neither can complete one document. Only calling them with the
pipeline's own `json_mode=True` found it. They keep their rate rows (with
`availability.status: json_mode_unsupported` / `json_mode_broken`) so the
refusal is a documented finding with a number attached rather than an absence,
and `test_the_two_refused_models_are_priced_but_carry_no_arm` fails the build
if either acquires an arm without a fresh probe.

### `routing:` is declared, not inferred

Every arm states `routing: cost_tier` or `routing: explicit_models`, using
`validate_arm`'s own return vocabulary. `validate_arm` *derives* the same value
from whether `cost_tier` is present; the field is the human claim it has to
agree with. If the two ever disagree, the file is lying about which of the two
paths the run took — D4 again in a new costume.

Explicit per-arm routing has landed (`loop.ARM_EXPLICIT_MODEL_ROUTING = True`),
so the seven `explicit_models` arms are routable. `validate_arm` probes that
attribute by name and nothing else, so the capability and the gate cannot
drift apart.

### Inspecting arms

```bash
docker compose --profile dev run --rm -T dev \
  python -m customgpt_indexer.bench.cli arms
```

prints every arm with its models, its rate-row status, and any retirement
date, so a disqualifying fact is visible before a run rather than after.

---

## `model_rates.yaml` is a symlink. That is deliberate.

    config/model_rates.yaml -> ../src/customgpt_indexer/model_rates.yaml

The model price book is data the pricer cannot run without, so it lives inside
the Python package, where it is always reachable:

* `./src` is bind-mounted into the `api`, `worker` and `dev` containers, so an
  edit is live immediately with no image rebuild;
* `pip install` ships it via `[tool.setuptools.package-data]`, so an installed
  wheel can price calls too;
* this symlink keeps the human-facing `config/` path working for docs, for
  operators, and for `bench/runner.py::_rate_table_provenance`.

### Why not just keep a copy here?

We tried. The previous arrangement was `config/model_rates.yaml` **plus** a
hand-copied `_EMBEDDED_MODEL_RATES_YAML` string constant in `models.py`, with a
test asserting the two matched. A reviewer proved that test **skipped inside
the container** — the only environment where tests are ever run here — because
`./config` is not mounted. The canonical file was inert at runtime and
unguarded in automation: an edit to it could be reviewed, merged and green
while every container kept charging the old rates.

Two copies plus a guard is strictly weaker than one copy. Do not reintroduce a
second copy of these rates anywhere — `tests/test_cost_rates.py` fails the
build if it finds one.

### Editing rates

Edit through either path (they are the same bytes on the same inode), then:

* bump that row's `verified_on` to the date you actually checked `source_url`
  (rows older than 180 days fail the build);
* if you cannot verify a rate, add the model to `unpriced:` with a real reason.
  Do **not** invent a plausible number and do **not** add a fallback in code —
  an unpriced model makes `GenerationStats.cost_usd` `None`, which is the
  intended, visible outcome.

### Two non-rate fields (Bake-off, 2026-08-06)

Rows may also carry `context:` (max input/output tokens — capability, not
price), `deprecation:` (deprecated/shutdown dates + replacement) and, since
rev 2, `availability:` (`status` / `probed_on` / `observed_model` / `note`).
None is read by `price()`; none can change a number. They exist because a
model that cannot ingest the document is not cheap, a model with a shutdown
date cannot be the answer to "what do we ship" however well it scores, and a
model that 404s is not cheap either — it is the arm that crashes. `bench arms`
and the run-time arm card surface the first two.

When you add or repoint a row, update **both** dates or neither:
`verified_on` is the day you read the price, `availability.probed_on` is the
day you called the model. Copying one into the other reintroduces exactly the
confusion that pointed the incumbent baseline at a deployment that does not
exist.

Beware the name collision: `context.max_input_tokens` is a **hard model
limit**; `context_tiers[].max_input_tokens` is a **price boundary**. For
`gpt-5.5` they are 1,050,000 and 272,000 respectively.
