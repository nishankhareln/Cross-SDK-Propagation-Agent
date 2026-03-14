# Multimodal RAG Pipeline — Coding Agent

Complete RAG system to power domain-adaptive QLoRA adapters (Bug Fixer, Code Writer, Test Generator, Docs Writer, API Connector).

---

## What This Does

```
Your Code/Docs/Diagrams
        ↓
  [Ingestors]           ← AST chunker (code), text chunker (docs), VLM (images)
        ↓
  [Vector DB]           ← Qdrant: BM25 + Dense embeddings, per-chunk metadata
        ↓
  [Retriever]           ← Hybrid BM25 + Dense search → Cross-encoder rerank
        ↓
  [Adapter Router]      ← Classifies prompt → picks right adapter
        ↓
  [JSONL Builder]       ← Exports training pairs for QLoRA fine-tuning
```

---

## Project Structure

```
multimodal_rag/
├── configs/
│   └── settings.py          # All config in one place (paths, model names, params)
├── core/
│   └── models.py            # Shared data models (Chunk, RetrievedChunk, etc.)
├── ingestors/
│   ├── code_ingestor.py     # AST-based code chunker using tree-sitter
│   ├── doc_ingestor.py      # Text chunker for wikis, SOPs, Word docs, PDFs
│   └── image_ingestor.py    # VLM image describer for diagrams & flowcharts
├── vectordb/
│   ├── schema.py            # Qdrant collection schema & field definitions
│   ├── client.py            # Vector DB connection & collection management
│   └── indexer.py           # Upsert, delete, and batch-index chunks
├── retrieval/
│   ├── embedder.py          # Sentence-transformer embedding (locked model version)
│   ├── bm25_index.py        # BM25 keyword index (parallel to vector DB)
│   ├── hybrid_retriever.py  # Combine BM25 + dense → fused results
│   └── reranker.py          # Cross-encoder reranker (Cohere or local)
├── adapters/
│   ├── router.py            # Prompt classifier → adapter name
│   └── jsonl_builder.py     # Export JSONL training pairs per adapter type
├── utils/
│   ├── secrets_scanner.py   # TruffleHog-style regex scan before ingestion
│   ├── git_hook.py          # Incremental update on git commit
│   └── logger.py            # Structured logging
├── scripts/
│   ├── ingest_all.py        # One-shot: ingest everything from data/raw/
│   ├── export_training.py   # Export JSONL datasets for adapter training
│   └── query.py             # Interactive query tool for testing retrieval
├── tests/
│   ├── test_ingestors.py
│   ├── test_retrieval.py
│   └── test_jsonl_builder.py
├── data/
│   ├── raw/
│   │   ├── code/            # Put your .py .java .ts .go files here
│   │   ├── docs/            # Put your .md .txt .pdf .docx files here
│   │   └── images/          # Put your diagrams/screenshots here
│   └── processed/           # Auto-generated BM25 index & metadata cache
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Start Qdrant (local, via Docker)
```bash
docker run -p 6333:6333 -v $(pwd)/qdrant_storage:/qdrant/storage qdrant/qdrant
```

### 3. Drop your files into data/raw/
```
data/raw/code/      ← .py, .java, .ts, .go, .js, .cpp files
data/raw/docs/      ← .md, .txt, .pdf, .docx, wiki exports
data/raw/images/    ← .png, .jpg architecture diagrams, flowcharts
```

### 4. Ingest everything
```bash
python scripts/ingest_all.py
```

### 5. Test retrieval
```bash
python scripts/query.py "fix the login timeout bug"
```

### 6. Export JSONL for adapter training
```bash
python scripts/export_training.py --adapter bugfixer --output data/training/bugfixer.jsonl
```

---

## Adapter Types

| Adapter | What it learns | Training data format |
|---|---|---|
| `bugfixer` | Bug report → code patch + test | issue_text → diff + test_command |
| `unit_test_generator` | Function → unit tests | function_body → test_file |
| `docs_generator` | Code → docstring/docs | undocumented_fn → documented_fn |
| `api_integrator` | API spec → integration code | api_description → implementation |
| `code_styler` | Messy code → clean code | bad_style_fn → good_style_fn |

---

## Key Design Decisions

- **Locked embedding model**: `all-MiniLM-L6-v2` — never change without full re-index
- **AST chunking**: Functions/classes are never split mid-body (tree-sitter)
- **Hybrid search**: BM25 catches exact function names; dense catches semantic meaning
- **No private data in training**: RAG index only — never exported to JSONL as training targets
- **Incremental updates**: Git hook re-chunks only changed files on commit
