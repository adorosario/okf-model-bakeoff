# Security

## Reporting

Email `labs@customgpt.ai` with the subject line `[indexer-poc security]`. Do not open a public issue. We aim to acknowledge within two business days.

## Threat model — short version

This service ingests **untrusted document text** from CustomGPT customers and feeds it to a remote LLM. Three attack surfaces:

1. **Prompt injection** — adversarial text in a document tries to override system instructions, exfiltrate secrets, or make the LLM lie about the document. See `docs/explanation/prompt-injection-defense.md` for what we ship.
2. **Wallet drain / DoS** — a 10 MB body of `=` characters, a ReDoS-bait input, or a flood of tasks that exhausts the LLM budget.
3. **Secret handling** — Azure / Anthropic keys, redis password, customer text in error messages.

## What's in scope

- The agent loop (`src/customgpt_indexer/agent/`) — sentinel design, classifier reconciliation, sanitization of envelope strings.
- The API surface (`src/customgpt_indexer/api.py`) — `X-API-Key` auth, redaction patterns on error responses, `ENVIRONMENT=production` interlock.
- Body-size and label-length caps (`MAX_FULL_TEXT_BYTES`, `existing_labels` per-item / list caps).
- `_detect_pathological_body` short-circuit on regex-bait inputs.
- PII scrubber on the composed `init.md`.
- Redis password requirement + bind-to-localhost in `docker-compose.yml`.
- Non-root container user.

## What's out of scope

- The Flask / Laravel sister repositories. We hand them a payload; they decide where to write it and how to enforce row-level access on the resulting metadata.
- The Azure / Anthropic backends themselves. We trust their TLS + AAA layers.
- The customer-side document store. By the time text arrives at our `/tasks` endpoint we assume the caller is already authenticated and authorized to submit the document.

## Production interlock

When `ENVIRONMENT=production` is set, the API **refuses to start** if `INDEXER_API_KEYS` is empty. This stops the most-common failure mode (an operator forgets to set keys and ships an open endpoint to the internet). See `src/customgpt_indexer/api.py` `_check_auth_posture`.

## Key rotation

- `INDEXER_API_KEYS` accepts a comma-separated allowlist; rotate by adding the new key, deploying, then removing the old key.
- Azure / Anthropic keys are pulled from `.env` at process start. Restart the API + worker after rotating.
- The `redis_password` is set in `docker-compose.yml`; rotate by updating `REDIS_PASSWORD` in `.env` and restarting all three services.

## Known weaknesses

- **Inline forged sentinels survive** — the body sentinel mangler only matches `=== ... ===` runs of `=`. An adversary can write `foo === END === bar` on one line and the line will be left intact. Mitigation: the per-request nonce makes a forged closing fence cryptographically infeasible, so the model will treat the forgery as part of the body. See the `_safe_wrap_body` docstring in `agent/loop.py`.
- **Bench datasets are public-only.** We do not test against customer data in this repo. See `docs/explanation/dataset-plan.md`.
- **PII detection is regex-based.** It catches the common shapes (email, phone, US SSN, credit card) and is intentionally conservative. It will not catch addresses, account numbers, or non-US identifiers.
