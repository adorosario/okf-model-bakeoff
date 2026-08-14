# Support Ticket #20390 — Bulk import job stuck at 75%

**Status:** Open · **Priority:** High · **Opened:** 2026-04-19 15:08 UTC · **Customer:** Globex Manufacturing (account_id: 7711)

## Customer message

> We started a bulk import of 12,400 product records at 14:30 UTC. The progress
> bar in the dashboard has been stuck at 75% for over 30 minutes. No errors are
> visible. Should I cancel and retry, or is something processing in the
> background?
> — Marco Smith (m.smith@globexmfg.example.com)

## Agent notes

- Checked job logs: the import worker is alive but waiting on a Pinecone batch
  upsert that's been retrying for 28 minutes. Pinecone status page shows
  "elevated latency in us-east-1."
- The 75% mark corresponds to where embedding upserts begin; first 75% is
  parse + chunk, last 25% is upsert.

## Resolution

- Advised customer to NOT cancel; the job will resume once Pinecone clears.
- Linked to KB article *Bulk Imports — Background Processing*.
- ETA: ~45 min based on similar past incidents.

## Follow-up

- Add a dashboard banner that surfaces upstream-vendor incidents during imports.
- Internal: open a P3 to make the progress bar more granular during the upsert
  phase so customers see "12,000 of 12,400 vectors indexed (Pinecone slow)".
