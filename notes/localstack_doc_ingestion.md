# LocalStack Doc Ingestion

This note explains how to ingest LocalStack documentation and SOP-style files into the RAG index.

## What It Ingests

When you use `--localstack-dir ... --ingest-localstack-docs`, the pipeline indexes:

- `localstack/docs/` recursively
- root-level LocalStack doc files such as `README.md`, `DOCKER.md`, `AGENTS.md`, and any `.docx`, `.md`, `.rst`, `.txt`, or `.pdf` files at the repo root

It does not automatically ingest every README across the entire LocalStack repo. That keeps the document index focused on higher-signal product and engineering docs.

## Recommended Command

From the project root:

```powershell
.venv\Scripts\python.exe scripts/ingest_all.py `
  --code-dir localstack `
  --localstack-dir localstack `
  --ingest-localstack-docs `
  --repo-name localstack/localstack `
  --skip-images
```

This will:

- ingest LocalStack source code from `localstack/`
- ingest LocalStack docs from `localstack/docs/`
- ingest root-level LocalStack docs
- attach the LocalStack git commit hash as metadata when available

## Doc-Only Ingestion

If you want to ingest docs first without re-indexing code:

```powershell
.venv\Scripts\python.exe scripts/ingest_all.py `
  --code-dir data/raw/empty_code `
  --localstack-dir localstack `
  --ingest-localstack-docs `
  --repo-name localstack/localstack `
  --skip-images
```

## Add More Doc Directories

Use `--extra-docs-dir` for additional sources:

```powershell
.venv\Scripts\python.exe scripts/ingest_all.py `
  --code-dir localstack `
  --localstack-dir localstack `
  --ingest-localstack-docs `
  --extra-docs-dir data/raw/docs `
  --repo-name localstack/localstack `
  --skip-images
```

Repeat `--extra-docs-dir` if needed.

## Replace Behavior

By default, ingestion removes older vectors for the same source file before re-indexing.

Use `--no-replace` if you explicitly want to keep existing vectors:

```powershell
.venv\Scripts\python.exe scripts/ingest_all.py `
  --code-dir localstack `
  --localstack-dir localstack `
  --ingest-localstack-docs `
  --repo-name localstack/localstack `
  --skip-images `
  --no-replace
```

## After Ingestion

Test retrieval:

```powershell
.venv\Scripts\python.exe scripts/query.py "How does LocalStack route requests through the gateway?"
```

Then use the indexed doc chunks as the grounding source for future `doc_guard` or `sop_guard` training data generation.
