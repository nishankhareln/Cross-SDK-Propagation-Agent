# Training JSONL Data Creation Guide

## 1. Purpose of This Document

This document explains only one topic:

- how the project creates training JSONL files

It is meant to make the training-data pipeline clear for:

- client and management readers who want a high-level understanding
- developers who need to know exactly which scripts, files, collections, and steps are involved

This document explains:

- where training data comes from
- how each training dataset is separated
- how source data is fetched
- how the data moves from raw source to final `.jsonl`
- what each training file contains
- which script creates which output


## 2. What a Training JSONL File Is

A training JSONL file is a text file where each line is one JSON object.

Each row is one training example.

In this project, most rows follow a chat-style format:

- `system`
- `user`
- `assistant`

This format is useful for instruction tuning and adapter training because it teaches the model:

- what kind of task it is doing
- what input context it receives
- what kind of output it should produce


## 3. High-Level Separation of Training Data

The project separates training data into four major folders:

- `training_data/code/`
- `training_data/diagram/`
- `training_data/docs/`
- `training_data/sops/`

This separation exists because each dataset teaches a different behavior.

### 3.1 Code training

Teaches direct coding skills.

### 3.2 Diagram training

Teaches architecture and design alignment.

### 3.3 Document training

Teaches documentation-to-code alignment.

### 3.4 SOP training

Teaches process and workflow alignment.


## 4. Small System Diagram

```text
Raw Sources
  |
  |-- Git history and code repo
  |-- Diagram image files
  |-- Documentation files
  |-- SOP / workflow files
  v
Collection / Extraction
  |
  |-- git commit candidates
  |-- image descriptions
  |-- doc chunks
  |-- sop chunks
  v
Training Builders
  |
  |-- code JSONL writer
  |-- diagram JSONL builder
  |-- doc+sop JSONL builder
  v
training_data/
  |
  |-- code
  |-- diagram
  |-- docs
  |-- sops
```


## 5. Where Training Data Comes From

Training data in this project comes from four different source paths.

### 5.1 Code source

Source:

- LocalStack git history
- LocalStack source files
- LocalStack test files

This source is used to create:

- `bugfixer.jsonl`
- `unit_test_generator.jsonl`
- `docs_generator.jsonl`
- `code_styler.jsonl`

### 5.2 Diagram source

Source:

- image files in `diagram/`

This source is used to create:

- `architecture_guard.jsonl`

### 5.3 Document source

Source:

- LocalStack general documentation
- LocalStack docs tree
- root-level project documents

This source is used to create:

- `doc_guard.jsonl`

### 5.4 SOP source

Source:

- LocalStack workflow, testing, setup, and runbook-style docs

This source is used to create:

- `sop_guard.jsonl`


## 6. Code Training JSONL Creation

The code training path is different from the doc, SOP, and diagram paths.

It is built from git history.

### 6.1 Main files involved

- `scripts/build_localstack_code_jsonl.py`
- `scripts/extract_repo_training_candidates.py`
- `scripts/write_repo_jsonl.py`
- `notes/localstack_candidates.json`
- `notes/localstack_jsonl_setup.md`

### 6.2 Code training creation flow

```text
LocalStack git history
  -> extract_repo_training_candidates.py
  -> localstack_candidates.json
  -> write_repo_jsonl.py
  -> training_data/code/*.jsonl
```

### 6.3 Step-by-step code flow

#### Step 1: scan git history

The script:

- `scripts/extract_repo_training_candidates.py`

scans non-merge commits from the LocalStack repository.

It reads:

- commit subjects
- changed files
- diff hunks
- before and after code

#### Step 2: classify each candidate

The extractor groups candidates into adapter types such as:

- `bugfixer`
- `unit_test_generator`
- `docs_generator`
- `code_styler`

#### Step 3: store candidates in an intermediate JSON file

The extracted candidates are written into:

- `notes/localstack_candidates.json`

This file is the intermediate cache.

It is not yet the final training JSONL.

#### Step 4: write final code JSONL files

The writer:

- `scripts/write_repo_jsonl.py`

reads the candidate cache and writes the final JSONL files into:

- `training_data/code/`

### 6.4 What the code writer adds

The writer converts each candidate into a final training row with:

- `messages`
- `adapter`
- `repo`
- `source_type`
- `commit_hash`
- `file_path`
- `verified`

It also attaches adapter-specific system prompts.

### 6.5 What each code JSONL teaches

#### `bugfixer.jsonl`

Pattern:

```text
bug report + buggy code hunk -> corrected code + test command
```

#### `unit_test_generator.jsonl`

Pattern:

```text
implementation change -> matching test code
```

#### `docs_generator.jsonl`

Pattern:

```text
implementation context -> updated documentation-style output
```

#### `code_styler.jsonl`

Pattern:

```text
before code -> improved code style
```

### 6.6 Current code outputs

Current code summary shows:

- `bugfixer`: 3618
- `unit_test_generator`: 3789
- `docs_generator`: 739
- `code_styler`: 701


## 7. Diagram Training JSONL Creation

Diagram training is built from image-derived architecture context plus matched code context.

### 7.1 Main files involved

- `scripts/ingest_images.py`
- `scripts/build_diagram_training_jsonl.py`
- `scripts/build_diagram_training_jsonl.ps1`
- `scripts/prepare_diagram_training_data.py`
- `notes/diagram_training_setup.md`
- `notes/diagram_candidates.json`

### 7.2 Diagram training creation flow

```text
diagram/*.png
  -> ingest_images.py
  -> image_chunks
  -> build_diagram_training_jsonl.py
  -> architecture_guard.jsonl
```

### 7.3 Step-by-step diagram flow

#### Step 1: read image files

The image-ingestion pipeline reads images from:

- `diagram/`

#### Step 2: describe the diagram with a vision-language model

The image ingestor creates structured technical text with sections such as:

- diagram type
- overview
- components
- connections
- system flow
- training notes

#### Step 3: store diagram chunks in Qdrant

Those structured sections are stored as:

- `image_chunks`

This makes diagrams searchable just like docs and code.

#### Step 4: build architecture training rows

The builder:

- `scripts/build_diagram_training_jsonl.py`

loads diagram sources from `image_chunks` and matches them with relevant code chunks.

It then writes:

- `training_data/diagram/architecture_guard.jsonl`

### 7.4 What `architecture_guard.jsonl` teaches

Pattern:

```text
diagram architecture context + code context -> architecture review answer
```

This teaches the model to reason about:

- architecture mismatch
- code locations related to architecture
- smallest safe architecture-aligned changes

### 7.5 Current diagram output

Current summary shows:

- diagram count: 6
- rows written: 126


## 8. Document Training JSONL Creation

Document training is built from stored documentation chunks plus relevant code chunks.

### 8.1 Main files involved

- `scripts/ingest_all.py`
- `ingestors/doc_ingestor.py`
- `scripts/build_doc_sop_training_jsonl.py`
- `training_data/docs/summary.json`
- `training_data/docs/audit_report.json`

### 8.2 Document training creation flow

```text
LocalStack docs
  -> ingest_all.py
  -> doc_chunks
  -> build_doc_sop_training_jsonl.py
  -> doc_guard.jsonl
```

### 8.3 Step-by-step document flow

#### Step 1: collect documentation files

The ingestion pipeline collects:

- `localstack/docs/`
- root-level LocalStack docs like `README.md`, `DOCKER.md`, and other supported text files

#### Step 2: chunk the documents

`ingestors/doc_ingestor.py` reads and chunks the documents into section-like text units.

#### Step 3: store in `doc_chunks`

Those text units are stored in Qdrant as:

- `doc_chunks`

#### Step 4: fetch code chunks

The doc/SOP training builder also loads:

- `code_chunks`

from Qdrant.

#### Step 5: match docs to code

The builder extracts matching terms from:

- file path
- title
- section header
- content terms
- backticked identifiers

Then it scores code chunks against those terms.

#### Step 6: write final training rows

Rows with stronger alignment become:

- `training_data/docs/doc_guard.jsonl`

### 8.4 What `doc_guard.jsonl` teaches

Pattern:

```text
document section + related code -> documentation alignment review
```

### 8.5 Current doc output

Current summary shows:

- text chunks reviewed: 58
- rows written: 49


## 9. SOP Training JSONL Creation

SOP training is built from SOP chunks plus related code chunks.

### 9.1 Main files involved

- `scripts/ingest_all.py`
- `ingestors/doc_ingestor.py`
- `scripts/build_doc_sop_training_jsonl.py`
- `training_data/sops/summary.json`
- `training_data/sops/audit_report.json`

### 9.2 SOP training creation flow

```text
LocalStack SOP-like docs
  -> ingest_all.py
  -> sop_chunks
  -> build_doc_sop_training_jsonl.py
  -> sop_guard.jsonl
```

### 9.3 Step-by-step SOP flow

#### Step 1: identify SOP-like sources

The ingestion path separates workflow-oriented docs from normal docs.

These include things like:

- testing guidance
- development setup
- parity testing
- multi-account or multi-region workflow docs

#### Step 2: store in `sop_chunks`

These text units are written into the dedicated SOP collection:

- `sop_chunks`

#### Step 3: fetch related code chunks

The training builder loads:

- `code_chunks`

from Qdrant and scores them against each SOP chunk.

#### Step 4: apply stricter filtering

The builder applies quality filtering so weak or noisy SOP-to-code matches are removed.

#### Step 5: write final SOP JSONL

The final aligned rows are written into:

- `training_data/sops/sop_guard.jsonl`

### 9.4 What `sop_guard.jsonl` teaches

Pattern:

```text
SOP section + related code/tests -> workflow or procedure alignment review
```

### 9.5 Current SOP output

Current summary shows:

- text chunks reviewed: 62
- rows written: 44


## 10. How the Builder Fetches Data

This section explains the important question: where exactly is the builder fetching data from?

### 10.1 Code training fetch path

Code training does not fetch from Qdrant first.
It fetches from:

- local git history
- changed files
- diff hunks

Then it writes an intermediate candidate file and finally creates JSONL.

### 10.2 Diagram training fetch path

Diagram training fetches from:

- image files in `diagram/`
- then from `image_chunks` after ingestion
- and also from `code_chunks` for alignment

### 10.3 Document training fetch path

Document training fetches from:

- `doc_chunks`
- `code_chunks`

### 10.4 SOP training fetch path

SOP training fetches from:

- `sop_chunks`
- `code_chunks`


## 11. Small Separation Diagram

```text
Code JSONL
  source: git history
  output: training_data/code/*.jsonl

Diagram JSONL
  source: diagram images -> image_chunks + code_chunks
  output: training_data/diagram/architecture_guard.jsonl

Doc JSONL
  source: doc_chunks + code_chunks
  output: training_data/docs/doc_guard.jsonl

SOP JSONL
  source: sop_chunks + code_chunks
  output: training_data/sops/sop_guard.jsonl
```


## 12. What a Final JSONL Row Contains

Most final rows contain:

- `messages`
- `adapter`
- metadata about where the example came from

### 12.1 Common row pattern

```text
system prompt
user context
assistant target
```

### 12.2 Metadata examples

Depending on the dataset, metadata can include:

- `repo`
- `source_type`
- `commit_hash`
- `file_path`
- `source_file`
- `doc_title`
- `section_header`
- `related_files`
- `verified`
- `synthetic`


## 13. Why the Data Is Separated

The data is separated because each dataset teaches a different skill.

If all sources were mixed together, it would be harder to:

- control quality
- understand provenance
- debug the training pipeline
- evaluate dataset quality by source type
- retrain only one dataset family

Separation makes the system cleaner and safer.


## 14. Training JSONL Output Summary

Current major outputs are:

### Code

- `training_data/code/bugfixer.jsonl`
- `training_data/code/unit_test_generator.jsonl`
- `training_data/code/docs_generator.jsonl`
- `training_data/code/code_styler.jsonl`

### Diagram

- `training_data/diagram/architecture_guard.jsonl`

### Docs

- `training_data/docs/doc_guard.jsonl`

### SOPs

- `training_data/sops/sop_guard.jsonl`


## 15. Quality and Validation

The project uses different quality mechanisms for different data families.

### 15.1 Code

Code training is the strongest because it is built from commit history and verified examples.

### 15.2 Diagram

Diagram rows are structurally valid but synthetic.

### 15.3 Docs and SOPs

Docs and SOPs are structurally valid and filtered through audit reports, but they are still synthetic rather than fully human-verified.


## 16. Developer Command Reference

Code training generation:

```powershell
.venv\Scripts\python.exe scripts\build_localstack_code_jsonl.py `
  --repo localstack `
  --repo-name localstack/localstack `
  --candidates-output notes/localstack_candidates.json `
  --output-dir training_data/code
```

Diagram training generation:

```powershell
.venv\Scripts\python.exe scripts\prepare_diagram_training_data.py `
  --diagram-dir diagram `
  --output-dir training_data/diagram `
  --candidates-output notes/diagram_candidates.json
```

Doc and SOP training generation:

```powershell
.venv\Scripts\python.exe scripts\build_doc_sop_training_jsonl.py
```


## 17. Final Summary

This project creates training JSONL in three different ways:

1. code JSONL from git history
2. diagram JSONL from image chunks plus code chunks
3. doc and SOP JSONL from text chunks plus code chunks

The separation is intentional and useful.

It makes the training-data system clearer, easier to validate, and easier to explain to both clients and engineers.

If someone asks where a training file came from, this is the answer:

- code files come from git-history candidates
- diagram files come from diagram images converted into image chunks
- document files come from `doc_chunks`
- SOP files come from `sop_chunks`

This is the complete high-level training JSONL creation logic for the current project.
