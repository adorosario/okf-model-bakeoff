# How to extract a DOCX into a request payload

*How-to — assumes the stack is up; gets you a `GenerateRequest` JSON file from a local `.docx` and submits it.*

`scripts/extract_docx.py` walks paragraphs via `python-docx`, promotes Word `Heading N` styles to `# … ######` markdown so the Compose step sees real structure, and writes the inline payload `POST /tasks` expects.

## Pre-reqs

- The stack is running (`docker compose up -d redis api worker`). See `../tutorials/01-quickstart.md`.
- A local `.docx` (Word 2007+ — old `.doc` won't work; convert first).
- Your dev API key from `.env` (`INDEXER_API_KEYS`).

## 1. Run the extractor

```bash
docker compose run --rm dev python scripts/extract_docx.py \
  --input data/documents/example.docx \
  --document-id 01HX0000000000000000000000 \
  --project-id 1 \
  --page-id 100 \
  --out data/extracted/v3-checkin.json
```

What it does:

1. Reads raw bytes for SHA-256 + size.
2. Walks `doc.paragraphs`. Word `Heading 1`..`Heading 6` styles become `# `..`###### ` lines so the LLM and the deterministic outline detector both see the structure.
3. Empty paragraphs are dropped; the rest are joined with `\n\n`.
4. Emits `GenerateRequest` with `extraction_metadata.tool = "python-docx"`.

Output:

```
wrote data/extracted/v3-checkin.json (18432 chars, 2841 words)
```

## 2. Inspect the payload

```bash
jq '{document_id, source, n_words: (.full_text | split(" ") | length), preview: .full_text[0:200]}' \
  data/extracted/v3-checkin.json
```

Same shape as the PDF flow but with `source.type = "docx"` and `source.mimetype = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"`. There are no `publication_hints.pdf_*` fields — only `file_mtime` is set (DOCX core properties aren't currently surfaced).

## 3. Submit it

```bash
TASK_ID=$(curl -s -X POST http://localhost:8000/tasks \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-localhost-test-key" \
  -d @data/extracted/v3-checkin.json | jq -r '.task_id')
echo "Submitted: $TASK_ID"
```

## 4. Poll for the result

```bash
while :; do
  R=$(curl -s http://localhost:8000/tasks/$TASK_ID -H "X-API-Key: dev-localhost-test-key")
  S=$(echo "$R" | jq -r '.status')
  echo "status=$S"
  case "$S" in succeeded|failed) echo "$R" > /tmp/result.json; break;; esac
  sleep 2
done
jq '.result.metadata.title, .result.metadata.document_type, .result.metadata.outline | length' /tmp/result.json
jq -r '.result.init_md' /tmp/result.json | less
```

If `outline | length` is `0`, the source had no Word `Heading N` styles — the deterministic outline detector found nothing to seed and the LLM had to infer it. Promote at least the major sections to real headings in Word for materially better Compose output.

## Errors you might see

| Symptom | Cause | Fix |
|---|---|---|
| `PackageNotFoundError` | The file is `.doc` (Word 97-2003), not `.docx`. | Open in Word, "Save As" `.docx`. |
| Empty `full_text` | The `.docx` is a wrapper around an embedded image / OCR'd PDF. | Extract via the PDF path, or use a Docling parser when available. |
| `outline` is empty in result | Source has no Heading styles. | Apply Word heading styles to section titles, or accept LLM-inferred outline. |
| `422` on `POST /tasks` | `existing_labels` had > 20 entries or any label > 80 chars (S5). | Trim labels in the script. |

## Next

- PDFs: `extract-a-pdf.md`.
- Add a parser that handles tables / footnotes / track-changes properly: `add-a-new-parser.md`.
- Run the full bench against your fixtures: `run-the-bench.md`.
