# Multimodal RAG Coding Agent Project Guide

## 1. Document Purpose

This document is the complete project guide for the multimodal RAG coding-agent system built in this repository.

It is written for two audiences at the same time:

- client and stakeholder readers who need the business and delivery explanation
- developer and engineering readers who need the technical workflow, scripts, structure, and data details

This document explains:

- what the project is
- why it was built
- what data is used
- how that data is collected
- how the data is chunked and stored
- how retrieval works
- how training JSONL is created
- what each training dataset means
- how the system is configured today
- what is already complete
- what still needs improvement


## 2. Executive Summary for Clients and Non-Technical Readers

This project is a multimodal knowledge and training pipeline for a coding assistant.

The system does not learn only from source code.
It also learns from:

- architecture diagrams
- product and engineering documents
- SOPs and runbooks

That matters because in real engineering work, the truth is not found in code alone.
Teams also rely on:

- diagrams to describe architecture
- documents to describe intended behavior
- SOPs to describe operational rules and testing practice

The purpose of this project is to combine all of those sources into one system so the coding agent can do work such as:

- explain how the system is designed
- retrieve the right technical context
- compare implementation against architecture or documentation
- suggest the smallest safe correction
- support debugging, review, testing, and implementation tasks

In short, this project builds the knowledge foundation for a coding agent that is more reliable than a code-only assistant.


## 3. Executive Summary for the Developer Team

Technically, this project is a multimodal RAG pipeline plus supervised training-data generation pipeline.

The current implementation supports:

- code ingestion
- document ingestion
- SOP ingestion
- image and diagram ingestion
- storage in Qdrant and BM25-compatible retrieval layers
- adapter-specific training JSONL generation

The system currently uses LocalStack as the main data source for:

- source code
- docs
- SOP-like engineering/testing docs

The local `diagram/` folder is used as the diagram source for architecture-based training data.


## 4. What the System Is Solving

Normal coding assistants often fail because they do not know:

- the expected architecture
- the internal documentation
- the operating procedures
- the project-specific implementation patterns

This project solves that by converting multiple source types into searchable, reusable knowledge and training data.

The central idea is:

- code tells us what exists now
- diagrams tell us what the design should look like
- docs tell us what should happen
- SOPs tell us what process should be followed

Then the system teaches the agent how to compare the expected state and the actual implementation.


## 5. End-to-End System Flow

The entire project flow can be understood in two large lanes:

1. retrieval lane
2. training-data lane

### 5.1 Retrieval lane

Raw project sources are ingested, chunked, embedded, and stored for search and grounding.

### 5.2 Training-data lane

Those stored chunks are later combined into supervised JSONL datasets for model training.

### 5.3 End-to-end flow diagram

```text
Raw Sources
  |
  |-- Code repository
  |-- Documents
  |-- SOPs / Runbooks
  |-- Architecture diagrams
  v
Ingestion Layer
  |
  |-- CodeIngestor
  |-- DocIngestor
  |-- ImageIngestor
  v
Chunking Layer
  |
  |-- code_chunks
  |-- doc_chunks
  |-- sop_chunks
  |-- image_chunks
  v
Storage Layer
  |
  |-- Qdrant vector collections
  |-- BM25 / keyword retrieval structures
  v
Retrieval + Reranking
  |
  |-- hybrid retrieval
  |-- adapter routing
  v
Runtime Coding Agent
  |
  |-- answer questions
  |-- review alignment
  |-- propose fixes
  v
Training Data Builders
  |
  |-- code JSONL
  |-- architecture_guard
  |-- doc_guard
  |-- sop_guard
  v
Fine-tuning / adapter training inputs
```


## 6. Repository Structure

Important folders in this repository are:

- `configs/`
- `core/`
- `ingestors/`
- `vectordb/`
- `retrieval/`
- `adapters/`
- `scripts/`
- `notes/`
- `training_data/`
- `diagram/`

Important training-data folders are:

- `training_data/code/`
- `training_data/diagram/`
- `training_data/docs/`
- `training_data/sops/`


## 7. Environment and Setup Completed So Far

The Python virtual environment was created at:

- `.venv`

Dependencies from `requirements.txt` were installed into this environment.

Typical PowerShell activation:

```powershell
.venv\Scripts\Activate.ps1
```

Typical direct execution:

```powershell
.venv\Scripts\python.exe <script>
```

The project also uses:

- local Qdrant storage
- local workspace files
- LocalStack repository content as the main project corpus


## 8. Main Source Types Used in This Project

This system works with four major categories of source material.

### 8.1 Code

Code is the strongest direct implementation source.
It is used for:

- runtime retrieval
- code-based supervised training
- pairing with diagrams, docs, and SOPs

### 8.2 Diagrams

Diagrams provide architecture, flow, and relationship knowledge that may not be explicit in source code.

They are used for:

- image ingestion
- architecture understanding
- architecture-to-code alignment
- `architecture_guard` training data

### 8.3 Documents

Documents provide descriptive and requirement-level context.
They are used for:

- retrieval
- documentation-to-code alignment
- `doc_guard` training data

### 8.4 SOPs

SOPs provide workflow, testing, operational, and runbook guidance.
They are used for:

- retrieval
- procedure-to-code alignment
- `sop_guard` training data


## 9. Vector Database Design

The vector database is Qdrant.

The project stores different chunk types in separate collections so that retrieval and training can stay organized.

The important collections are:

- `code_chunks`
- `image_chunks`
- `doc_chunks`
- `sop_chunks`

### 9.1 Why separate collections were important

This separation allows the system to:

- search code without mixing it with image text
- search docs separately from SOPs
- build training data from the correct source combinations
- keep metadata and quality checks specific to each modality

### 9.2 Role of each collection

#### `code_chunks`

Contains code segments such as functions, classes, and modules.

#### `image_chunks`

Contains diagram-derived structured text chunks and full-diagram descriptions.

#### `doc_chunks`

Contains general document sections and document-derived text chunks.

#### `sop_chunks`

Contains SOP and workflow-oriented chunks such as testing process, development setup, parity testing, and runbook-style material.


## 10. Retrieval Architecture

The project is not only a storage system.
It is a retrieval system.

The retrieval path is:

```text
User question
  -> adapter routing
  -> hybrid retrieval
  -> chunk scoring
  -> reranking
  -> grounded context selection
  -> final agent answer
```

The retrieval stack is designed so the agent can use:

- code context
- diagram context
- document context
- SOP context

in a single workflow.


## 11. Code Ingestion and Code Chunking

Code ingestion is handled primarily through:

- `ingestors/code_ingestor.py`
- `scripts/ingest_all.py`

The code ingestion process:

1. locates source code files
2. parses them
3. creates structured code chunks
4. attaches metadata
5. stores them in `code_chunks`

The code chunking strategy is designed to keep code semantically meaningful.
That means the chunking aims to preserve units like:

- functions
- classes
- modules

instead of splitting randomly by token count.

This matters because later training and retrieval rely on meaningful implementation units.


## 12. Document and SOP Ingestion

Document and SOP ingestion is handled through:

- `ingestors/doc_ingestor.py`
- `scripts/ingest_all.py`

The text formats supported include:

- `.docx`
- `.md`
- `.rst`
- `.txt`
- `.pdf`

### 12.1 What the document ingestor does

The ingestor:

1. reads document files
2. extracts text
3. splits text into chunkable sections
4. attaches document metadata
5. decides whether the chunk is a general document or an SOP
6. routes it into the correct collection

### 12.2 Why docs and SOPs were separated

Originally, docs and SOPs could have lived together as generic text.
That was not enough for this project.

We needed separate treatment because:

- docs describe intended behavior and concepts
- SOPs describe process, workflow, and testing rules

That is why the project was extended to create a dedicated:

- `sop_chunks`

collection in addition to:

- `doc_chunks`


## 13. LocalStack-Specific Document Ingestion

LocalStack documentation was added as a special ingestion path in:

- `scripts/ingest_all.py`

When the script is run with:

- `--localstack-dir localstack`
- `--ingest-localstack-docs`

it automatically discovers and ingests:

- `localstack/docs/`
- root-level LocalStack documents such as `README.md`, `DOCKER.md`, `AGENTS.md`, and similar supported files

This made the system capable of ingesting LocalStack docs without needing manual per-file setup.

The project note for this workflow is:

- `notes/localstack_doc_ingestion.md`


## 14. Image and Diagram Ingestion

Diagram and image ingestion is a major part of the multimodal design.

This area is described by:

- `ingestors/image_ingestor.py`
- `scripts/ingest_images.py`
- `scripts/prepare_diagram_training_data.py`
- `Image Ingestion Summary.docx`
- `notes/diagram_training_setup.md`

### 14.1 What image ingestion does

Images are not stored as opaque files only.
They are converted into structured technical text using a vision-language model.

This process allows architecture diagrams to participate in retrieval and training just like documents and code.

### 14.2 Supported image types

The image ingestor supports technical image formats such as:

- `.png`
- `.jpg`
- `.jpeg`
- `.webp`
- `.gif`
- `.bmp`

### 14.3 How the image description is produced

For each image:

1. the image is sent to a vision-language model
2. the model is prompted to produce a structured technical description
3. the response is parsed into sections
4. section-level chunks and a full-diagram chunk are created
5. those chunks are stored in `image_chunks`

The structured description includes sections such as:

- `DIAGRAM TYPE`
- `OVERVIEW`
- `COMPONENTS`
- `CONNECTIONS`
- `SYSTEM FLOW`
- `TRAINING NOTES`

### 14.4 What was improved in image ingestion

According to the image-ingestion summary, the diagram pipeline was improved to:

- parse header variations more reliably
- preserve system-flow information more consistently
- always store a full-diagram description in addition to section chunks

### 14.5 Why image ingestion matters

Without image ingestion, the system would miss architectural knowledge that exists only in diagrams and not in source code or docs.

That is why image ingestion is not optional from a project-value perspective.
It gives the coding agent access to design intent, system flow, and architecture structure.


## 15. One-Shot Ingestion Script

The main all-in-one ingestion entry point is:

- `scripts/ingest_all.py`

This script supports:

- code ingestion
- document ingestion
- SOP ingestion
- image ingestion
- LocalStack doc discovery

### 15.1 Main steps performed by `scripts/ingest_all.py`

The script performs these major stages:

1. vector DB setup
2. code ingestion
3. document and SOP ingestion
4. image and diagram ingestion unless skipped
5. summary reporting

### 15.2 Important options in `scripts/ingest_all.py`

- `--code-dir`
- `--docs-dir`
- `--sops-dir`
- `--extra-docs-dir`
- `--images-dir`
- `--diagram-dir`
- `--repo-name`
- `--localstack-dir`
- `--ingest-localstack-docs`
- `--skip-images`
- `--recreate`
- `--no-replace`

### 15.3 Typical commands

Full ingestion:

```powershell
.venv\Scripts\python.exe scripts\ingest_all.py
```

LocalStack code and docs:

```powershell
.venv\Scripts\python.exe scripts\ingest_all.py `
  --code-dir localstack `
  --localstack-dir localstack `
  --ingest-localstack-docs `
  --repo-name localstack/localstack `
  --skip-images
```

Docs and SOPs focused ingestion:

```powershell
.venv\Scripts\python.exe scripts\ingest_all.py `
  --code-dir data/raw/empty_code `
  --docs-dir data/raw/empty_docs `
  --sops-dir data/raw/sops `
  --localstack-dir localstack `
  --ingest-localstack-docs `
  --repo-name localstack/localstack `
  --skip-images
```


## 16. How Data Is Collected Overall

This section explains the total data-collection logic across all training types.

### 16.1 Code data collection

Code training data comes from repository history and code changes.

The important files involved are:

- `scripts/extract_repo_training_candidates.py`
- `notes/localstack_candidates.json`
- `scripts/write_code_training_jsonl.ps1`

The process is:

1. scan git history in the LocalStack repository
2. detect relevant commit hunks
3. classify them into adapter categories
4. write candidate examples to `notes/localstack_candidates.json`
5. write final code JSONL files into `training_data/code/`

### 16.2 Diagram data collection

Diagram training data comes from image files in:

- `diagram/`

Those images are described by the image ingestor and stored in `image_chunks`.
Then diagram-training scripts export training JSONL from those stored diagram descriptions plus related code chunks.

### 16.3 Document data collection

Document training data comes from LocalStack document sources stored into `doc_chunks`.

### 16.4 SOP data collection

SOP training data comes from LocalStack SOP-like and workflow-oriented docs stored into `sop_chunks`.


## 17. Training Data Folder Structure

The current `training_data/` folder contains:

- `training_data/code/`
- `training_data/diagram/`
- `training_data/docs/`
- `training_data/sops/`

This separation is important because each dataset teaches a different behavior and uses a different source-construction logic.


## 18. Code Training Data

The code training data is stored in:

- `training_data/code/`

Current files include:

- `bugfixer.jsonl`
- `unit_test_generator.jsonl`
- `docs_generator.jsonl`
- `code_styler.jsonl`
- `summary.json`

### 18.1 What each code training file teaches

#### `bugfixer.jsonl`

Task meaning:

- bug report and buggy code region -> corrected code and validation command

#### `unit_test_generator.jsonl`

Task meaning:

- implementation context -> generated tests

#### `docs_generator.jsonl`

Task meaning:

- code context -> developer-facing documentation

#### `code_styler.jsonl`

Task meaning:

- lower-quality code -> cleaned and better-structured code

### 18.2 How code training JSONL is created

The code JSONL process is different from doc/SOP generation.
It is commit-history-driven.

The flow is:

```text
Git history
  -> commit scan
  -> diff hunk extraction
  -> adapter classification
  -> candidate cache JSON
  -> adapter-specific JSONL writing
```

### 18.3 Code candidate extraction details

`scripts/extract_repo_training_candidates.py` scans git history and creates focused diff-hunk candidates.

It looks for adapter-specific signals such as:

- bug-fix language
- doc-related changes
- style or cleanup changes
- test-related patterns

It produces candidates in:

- `notes/localstack_candidates.json`

### 18.4 Code JSONL writing

The code JSONL files are then written from the candidate cache into:

- `training_data/code/`

This is done through the code-training writer flow referenced by:

- `scripts/write_code_training_jsonl.ps1`

### 18.5 Current code counts

Current code summary reports:

- `bugfixer`: 3618
- `unit_test_generator`: 3789
- `docs_generator`: 739
- `code_styler`: 701

These are the strongest currently available training datasets in the repository because they are based on verified commit-derived examples.


## 19. Diagram Training Data

The current main diagram-aligned training file is:

- `training_data/diagram/architecture_guard.jsonl`

### 19.1 Why architecture training exists

Diagram training teaches the model to reason about whether implementation matches architecture.

This is especially useful for future workflows like:

- "this architecture part is wrong"
- "does the code follow the diagram?"
- "where in the code is this component represented?"
- "what is the smallest safe architecture-aligned correction?"

### 19.2 Diagram training creation flow

The high-level flow is:

```text
Diagram image
  -> VLM description
  -> image_chunks in Qdrant
  -> diagram parsing and structured section extraction
  -> code chunk matching
  -> architecture review JSONL rows
  -> architecture_guard.jsonl
```

### 19.3 Diagram scripts involved

- `scripts/ingest_images.py`
- `scripts/build_diagram_training_jsonl.py`
- `scripts/prepare_diagram_training_data.py`

### 19.4 How `architecture_guard.jsonl` is created

The builder:

1. loads diagram-derived sources from `image_chunks`
2. parses diagram sections such as overview, components, connections, and flow
3. finds relevant code chunks
4. creates architecture review training examples

Each row teaches a pattern like:

- diagram context + implementation context -> architecture review answer

### 19.5 Example row meaning

An `architecture_guard` row contains:

- system prompt for architecture review
- user prompt with diagram context plus retrieved implementation context
- assistant response that describes how to review the architecture alignment

### 19.6 Current diagram status

Current summary shows:

- diagram count: 6
- aligned rows: 126
- code chunk count used for alignment: 17096

The file is structurally valid, but synthetic rather than human-verified.


## 20. Document Training Data

The document-aligned training file is:

- `training_data/docs/doc_guard.jsonl`

### 20.1 Meaning of `doc_guard`

This dataset teaches:

- document chunk + relevant code chunks -> review whether implementation matches documentation

This is not plain text summarization.
It is alignment training.

### 20.2 Why `doc_guard` matters

This lets the agent answer questions like:

- does the implementation match the docs?
- which code file is related to this document section?
- if there is a mismatch, what is the smallest safe fix?

### 20.3 How `doc_guard` is created

The flow is:

```text
LocalStack docs
  -> doc ingestion
  -> doc_chunks
  -> load code_chunks
  -> match document chunk to relevant code chunks
  -> filter weak matches
  -> write doc_guard.jsonl
```

### 20.4 Current `doc_guard` counts

Current summary shows:

- source collection: `doc_chunks`
- text chunks reviewed: 58
- code chunks available: 17096
- final rows written: 49
- audit kept: 51
- audit dropped: 7

### 20.5 Main fields inside `doc_guard.jsonl`

Typical metadata includes:

- `messages`
- `adapter`
- `repo`
- `source_type`
- `source_file`
- `doc_title`
- `section_header`
- `doc_category`
- `task_family`
- `related_files`
- `source_chunks`
- `code_context_count`
- `synthetic`
- `verified`

### 20.6 Meaning of one `doc_guard` row

The row structure is:

- `system`: instruct the model to act as an implementation reviewer
- `user`: provide the document section plus retrieved code evidence
- `assistant`: provide the target review structure


## 21. SOP Training Data

The SOP-aligned training file is:

- `training_data/sops/sop_guard.jsonl`

### 21.1 Meaning of `sop_guard`

This dataset teaches:

- SOP chunk + relevant code chunks -> review whether implementation follows workflow or operational guidance

### 21.2 Why `sop_guard` matters

This is useful for future behavior such as:

- verifying that implementation follows testing guidance
- checking whether a setup or workflow rule is being respected
- identifying the smallest safe correction when code and SOP differ

### 21.3 SOP training creation flow

```text
LocalStack SOP-like docs
  -> SOP ingestion
  -> sop_chunks
  -> load code_chunks
  -> match SOP chunk to relevant code/test chunks
  -> apply stricter filter
  -> write sop_guard.jsonl
```

### 21.4 Current `sop_guard` counts

Current summary shows:

- source collection: `sop_chunks`
- text chunks reviewed: 62
- code chunks available: 17096
- final rows written: 44
- audit kept: 50
- audit dropped: 12

### 21.5 Main fields inside `sop_guard.jsonl`

Typical metadata includes:

- `messages`
- `adapter`
- `repo`
- `source_type`
- `source_file`
- `doc_title`
- `section_header`
- `doc_category`
- `task_family`
- `related_files`
- `source_chunks`
- `code_context_count`
- `synthetic`
- `verified`


## 22. Doc and SOP Training Builder Script

The main script for these two text-alignment datasets is:

- `scripts/build_doc_sop_training_jsonl.py`

### 22.1 What this script produces

It creates:

- `training_data/docs/doc_guard.jsonl`
- `training_data/docs/summary.json`
- `training_data/docs/validation_report.json`
- `training_data/docs/audit_report.json`
- `training_data/sops/sop_guard.jsonl`
- `training_data/sops/summary.json`
- `training_data/sops/validation_report.json`
- `training_data/sops/audit_report.json`

### 22.2 How the script works step by step

The process is:

1. load text chunks from Qdrant
2. load code chunks from Qdrant
3. clean and normalize text
4. extract matching terms from:
   - source path
   - document title
   - section header
   - content
   - backticked identifiers
5. score candidate code chunks
6. select the strongest code context
7. apply a quality gate
8. write final rows only for stronger alignments
9. generate audit and validation files

### 22.3 Quality filtering that was added

The script now contains an alignment filter.

This filter checks:

- top code match strength
- exact path and symbol hits
- number of unique related files
- whether broad docs are being matched to unrelated code
- whether setup-oriented SOP sections are too weakly grounded
- whether SOP rows contain enough test and fixture evidence

### 22.4 Why the audit report exists

The audit report is the review layer between candidate generation and final training rows.

It tells us:

- what was kept
- what was dropped
- why it was dropped
- what files were involved

That makes the generator more trustworthy and more maintainable.


## 23. Training JSONL Types and What They Contain

This section explains all current major JSONL types in simple language.

### 23.1 `bugfixer.jsonl`

Contains:

- bug report
- buggy code region
- corrected code
- test command

Use:

- bug-fix fine-tuning

### 23.2 `unit_test_generator.jsonl`

Contains:

- implementation context
- generated test output

Use:

- teaching test-writing behavior

### 23.3 `docs_generator.jsonl`

Contains:

- code context
- documentation output

Use:

- teaching documentation generation

### 23.4 `code_styler.jsonl`

Contains:

- lower-quality code
- improved code output

Use:

- teaching formatting, cleanup, and style improvement

### 23.5 `architecture_guard.jsonl`

Contains:

- diagram context
- related code context
- architecture review answer

Use:

- architecture alignment reasoning

### 23.6 `doc_guard.jsonl`

Contains:

- document section
- related code context
- documentation alignment review

Use:

- requirement-to-implementation review

### 23.7 `sop_guard.jsonl`

Contains:

- SOP section
- related code and test context
- workflow/procedure alignment review

Use:

- process and operational compliance review


## 24. Example Training Semantics

The project is not simply storing text.
It is building supervised examples with clear transformation patterns.

### 24.1 Code transformation pattern

```text
bug report + buggy region -> fixed implementation
```

### 24.2 Diagram transformation pattern

```text
diagram architecture + related code -> architecture review
```

### 24.3 Document transformation pattern

```text
document section + related code -> documentation alignment review
```

### 24.4 SOP transformation pattern

```text
SOP section + related code/tests -> workflow alignment review
```


## 25. Validation and Quality Layer

The project includes multiple validation concepts.

### 25.1 Structural validation

Checks things like:

- valid JSON lines
- required fields
- assistant message presence
- duplicates

This exists today for:

- diagram
- docs
- sops

### 25.2 Audit filtering

This exists today for:

- docs
- sops

It is the semantic quality screen that decides whether a candidate pair is good enough to keep.

### 25.3 Verified vs synthetic meaning

`verified: true` means the row is stronger and closer to trusted training data.

`synthetic: true` means the row was generated from grounded inputs, but is not yet human-confirmed gold data.

Today:

- code datasets are the strongest and effectively the most trusted
- diagram, doc, and SOP datasets are still grounded synthetic supervision


## 26. Current Status of the Entire Training Folder

Current training-data status is:

### 26.1 Code

- strongest area
- verified rows
- primary training foundation

### 26.2 Diagram

- structurally good
- useful supporting supervision
- still synthetic

### 26.3 Docs

- cleaned with filtering
- useful for prototype alignment training
- still synthetic

### 26.4 SOPs

- improved with filtering
- usable for prototype training
- still the weakest among non-code data because broad rows can still survive


## 27. Why This Matters for the Final Coding Agent

The final value of the system is not only that it can answer code questions.
The value is that it can answer them with project-specific grounding.

That means future agent behavior can become:

- "show me where this architecture component exists in code"
- "this diagram part looks wrong, what should be fixed?"
- "does implementation follow the doc?"
- "does the workflow match the SOP?"
- "what is the smallest safe correction?"

This is the bridge from raw knowledge storage to actual engineering assistance.


## 28. Commands the Team Can Run

Activate environment:

```powershell
.venv\Scripts\Activate.ps1
```

Run ingestion:

```powershell
.venv\Scripts\python.exe scripts\ingest_all.py
```

Run image ingestion only:

```powershell
.venv\Scripts\python.exe scripts\ingest_images.py --diagram-dir diagram
```

Run diagram preparation:

```powershell
.venv\Scripts\python.exe scripts\prepare_diagram_training_data.py `
  --diagram-dir diagram `
  --output-dir training_data/diagram `
  --candidates-output notes/diagram_candidates.json
```

Run doc and SOP training generation:

```powershell
.venv\Scripts\python.exe scripts\build_doc_sop_training_jsonl.py
```

Query retrieval:

```powershell
.venv\Scripts\python.exe scripts\query.py "How does LocalStack testing workflow work?"
```


## 29. Recommended Next Steps

The best next engineering improvements are:

1. refresh current code validation reporting
2. prune remaining broad SOP rows
3. make assistant targets less template-like
4. create a small human-reviewed verified subset for diagram, doc, and SOP training
5. continue improving cross-modal grounding between architecture, docs, SOPs, and implementation


## 30. Final Summary

This project now contains a real multimodal coding-agent foundation.

It includes:

- code retrieval and code training
- diagram ingestion and architecture training
- document ingestion and documentation alignment training
- SOP ingestion and workflow alignment training
- vector storage
- training-data generation
- filtering and auditing for quality improvement

The system now supports both runtime intelligence and future fine-tuning.

In simple business language:

- it helps the coding agent understand what the system is, how it should behave, and how it is actually implemented

In technical language:

- it turns multimodal project knowledge into retrievable chunks and adapter-ready JSONL supervision

That is the current state of the project and the basis for the next phase of development.
