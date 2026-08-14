# Support Ticket #20391 — Webhook not delivering after rotating secret

**Status:** Resolved · **Priority:** Medium · **Opened:** 2026-04-19 15:42 UTC · **Resolved:** 2026-04-19 16:31 UTC · **Customer:** Tumble Co (account_id: 2204)

## Customer message

> I rotated our webhook secret 30 minutes ago via the API. Since then, none of
> the test events I'm sending are being delivered to our endpoint. The webhook
> dashboard says "0 successful deliveries in the last 30 minutes." Did the
> rotation break something?
> — Priya R. (priya@tumbleco.example.com)

## Agent notes

- Customer's webhook ID: wh_4c8k2j. New secret rotated at 15:09 UTC.
- Reviewed delivery logs: 47 events queued but all failing HMAC verification
  on customer side. Reason: customer's receiver was still validating with the
  OLD secret because they had not deployed the rotation.
- Confirmed via Slack screenshot that customer's runbook step "Deploy new
  secret to receiver service" had been skipped.

## Resolution

- Customer deployed the new secret to their receiver. All 47 queued events
  delivered successfully within 4 minutes.
- Documented: webhook events are retained and retried for 24h on HMAC failures
  per our delivery contract.

## Follow-up

- Add a banner in the rotate-secret UI: "Remember to deploy the new secret
  to your receiver service before sending live events."
