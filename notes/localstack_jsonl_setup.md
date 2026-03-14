# LocalStack Code-Only JSONL Setup

This document describes the code-only supervised data pipeline for QLoRA JSONL generation from LocalStack git history.

## Scope

- Repo: `localstack/localstack`
- Phase: code-only supervision
- Adapters:
  - `bugfixer`
  - `unit_test_generator`
  - `docs_generator`
  - `code_styler`
- Vector DB context injection: **later phase** (not included here)
- Diagram/doc-image supervision: **later phase**
- Strict code-only mode:
  - excludes markdown/rst/txt docs files
  - excludes snapshot/fixture JSON test artifacts
  - keeps source + test code files only

## Scripts

- One-command Python builder:
  - `scripts/build_localstack_code_jsonl.py`
- Candidate extraction:
  - `scripts/extract_repo_training_candidates.py`
- JSONL writer:
  - `scripts/write_repo_jsonl.py`

## How examples are selected

Extraction logic mines non-merge git commits and builds focused diff-hunk examples:

- `bugfixer`:
  - commit subject includes fix-like keywords (`fix`, `bug`, `error`, `exception`, etc.)
  - includes changed code file hunks
  - uses before/after hunk content as the training pair
- `unit_test_generator`:
  - commit includes both implementation and test file changes
  - user prompt gets changed implementation snippets
  - assistant target gets real changed test hunks
- `docs_generator`:
  - commit includes code hunks where docstrings/comments are likely updated
  - user prompt gets previous code region
  - assistant target gets updated code region
- `code_styler`:
  - commit subject includes style/refactor keywords
  - uses before/after code hunks

## Quality filters

The extractor excludes common low-signal paths/files:

- merge commits
- generated/binary/lock artifacts
- excluded dirs (`node_modules`, `__pycache__`, virtual env dirs, etc.)

Writer-level safeguards:

- de-duplicate by `(adapter, commit_hash, file_path, assistant-prefix)`
- `samples_per_adapter <= 0` writes all available rows
- strict JSONL serialization (one JSON record per line)
- passthrough metadata for hunk index/header and paired files

## Run commands

From the RAG project root:

```powershell
python scripts/build_localstack_code_jsonl.py `
  --repo "C:\Users\Acer\LLM_Finetuning\multimodal_rag (1)\localstack" `
  --repo-name "localstack/localstack" `
  --candidates-output notes/localstack_candidates.json `
  --output-dir training_data/code `
  --scan-commits 30000 `
  --max-candidates-per-adapter 12000 `
  --samples-per-adapter 0 `
  --scope branch `
  --branch main `
  --max-snippet-chars 2400 `
  --max-files-per-commit 60 `
  --max-code-files-per-commit 3 `
  --max-test-files-per-commit 2 `
  --max-hunks-per-file 3 `
  --max-hunk-lines 140 `
  --unified-lines 20
```

Expected outputs:

- `training_data/code/bugfixer.jsonl`
- `training_data/code/unit_test_generator.jsonl`
- `training_data/code/docs_generator.jsonl`
- `training_data/code/code_styler.jsonl`
- `training_data/code/summary.json`
- `training_data/code/validation_report.json`

## Notes

- These are supervised examples from repo history and are suitable for first-pass adapter training.
- A later phase can augment each `user` message with retrieved vector-context chunks for RAG-aware fine-tuning.
