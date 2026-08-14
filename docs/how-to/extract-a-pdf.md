# How to extract a PDF into a request payload

*How-to — assumes the stack is up; gets you a `GenerateRequest` JSON file from a local `.pdf` and submits it.*

`scripts/extract_pdf.py` runs the PDF through the pluggable-parser registry (currently PyMuPDF) and emits the inline payload `POST /tasks` expects. No service round-trip happens until the final `curl`.

## Pre-reqs

- The stack is running (`docker compose up -d redis api worker`). See `../tutorials/01-quickstart.md`.
- A local `.pdf` you can read. For this guide we use `data/sample.pdf` — drop one there.
- Your dev API key from `.env` (`INDEXER_API_KEYS`). Default: `dev-localhost-test-key`.

## 1. Pick stable IDs

The Lambda is single-doc; `document_id`, `project_id`, and `page_id` come from the caller. Use real IDs in production; for a one-off test, any ULID + integer pair works:

```bash
DOC_ID=$(docker compose run --rm dev python -c "from ulid import ULID; print(f'01HX{ULID()}'[:26])")
echo "$DOC_ID"
```

## 2. Run the extractor

```bash
docker compose run --rm dev python scripts/extract_pdf.py \
  --input data/sample.pdf \
  --document-id "$DOC_ID" \
  --project-id 1 \
  --page-id 200 \
  --out data/extracted/sample.json
```

What this does:

1. Reads the file as raw bytes (for SHA-256 + size).
2. Invokes the `pymupdf` parser via `customgpt_indexer.parsers.get_parser("pymupdf")` — registry-driven, so swapping in Docling later is one import change.
3. Pulls PDF-native metadata (`pdf_title`, `pdf_author`, `pdf_date`) directly from PyMuPDF.
4. Writes a complete `GenerateRequest` to `--out`.

You should see:

```
wrote data/extracted/sample.json (12 pages, 4231 words)
```

## 3. Inspect the payload

```bash
jq '{document_id, page_count: .source, hint: .publication_hints, n_words: (.full_text | split(" ") | length)}' \
  data/extracted/sample.json
```

The shape is:

```json
{
  "document_id": "01HX...",
  "project_id": 1,
  "page_id": 200,
  "source": {
    "type": "pdf",
    "filename": "sample.pdf",
    "uri": "file:///app/data/sample.pdf",
    "mimetype": "application/pdf",
    "bytes": 184322,
    "sha256": "<64-hex>"
  },
  "full_text": "...the entire flattened plaintext...",
  "chunks": [],
  "existing_labels": [],
  "extraction_metadata": { "tool": "pymupdf", "confidence": 1.0, "warnings": [] },
  "publication_hints": {
    "pdf_title": "...",
    "pdf_author": "...",
    "pdf_date": "...",
    "file_mtime": "2026-04-27T18:30:00+00:00"
  },
  "context": { "project_kb_size": 1, "siblings_hint": [] }
}
```

This is exactly what `POST /tasks` validates against `GenerateRequest`.

## 4. Submit it

```bash
TASK_ID=$(curl -s -X POST http://localhost:8000/tasks \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-localhost-test-key" \
  -d @data/extracted/sample.json | jq -r '.task_id')
echo "Submitted: $TASK_ID"
```

## 5. Poll for the result

```bash
while :; do
  R=$(curl -s http://localhost:8000/tasks/$TASK_ID -H "X-API-Key: dev-localhost-test-key")
  S=$(echo "$R" | jq -r '.status')
  echo "status=$S"
  case "$S" in succeeded|failed) echo "$R" > /tmp/result.json; break;; esac
  sleep 2
done
jq -r '.result.init_md' /tmp/result.json | less
```

## Errors you might see

| Symptom | Cause | Fix |
|---|---|---|
| `pymupdf.FileDataError` | The file isn't a real PDF or is encrypted. | Decrypt or re-export. |
| `422` from `POST /tasks` | `full_text` exceeded 10 MB (`MAX_FULL_TEXT_BYTES`). | Pre-trim or split. |
| `rejected pathological body` | Body has 500+ of the same non-word char on a line (S8 guardrail). | Scrub the input — usually OCR noise. |
| `no parser registered as 'pymupdf'` | The side-effect import in `extract_pdf.py` was removed. | Reinstate `import customgpt_indexer.parsers.pymupdf_parser`. |

## Next

- Same flow for DOCX: `extract-a-docx.md`.
- Add a parser (Docling, Unstructured) so you don't lose tables and multi-column reading order: `add-a-new-parser.md`.
- Tune the cost/quality knob: `tune-cost-tier.md`.
