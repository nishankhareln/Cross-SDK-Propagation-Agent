# Multimodal RAG Pipeline — Coding Agent

Retrieval system over a real codebase, built to ground answers in source and to feed domain-adaptive QLoRA adapters (Bug Fixer, Code Writer, Test Generator, Docs Writer, API Connector).

Runs entirely on local hardware. No paid API at query time.

---

## What This Does

```
Your Code / Docs / Diagrams
        ↓
  [Ingestors]        AST chunker (code) · text chunker (docs) · VLM (images)
        ↓            + metadata header + semantic summary per chunk
  [Vector DB]        Qdrant — dense vectors + per-chunk metadata
        ↓
  [Lexical Index]    BM25 over path + symbol + summary + body
        ↓
  [Retriever]        Hybrid: dense ⊕ BM25 fused with Reciprocal Rank Fusion
        ↓
  [Evaluation]       Golden set → hit@k / MRR, gates every change
        ↓
  [Adapter Router]   Classifies prompt → picks adapter
        ↓
  [JSONL Builder]    Exports training pairs for QLoRA fine-tuning
```

---

## Current Status — Reference Implementation

Built and measured against the Flagsmith codebase (Python, Go, Java, JS/TS + docs + SOPs).

| | |
|---|---|
| Indexed chunks | 11,449 across 2,413 files |
| Repos / languages | 6 repos, 4 languages |
| Embedding model | `BAAI/bge-m3`, 1024-dim, cosine |
| Lexical index | 31,832 terms, 6.4 MB |
| Generator | Qwen2.5-Coder-1.5B-Instruct (local) |

**Retrieval accuracy** (33-question labelled golden set):

| Configuration | hit@1 | hit@5 | MRR |
|---|---|---|---|
| Dense only | 36.4% | 60.6% | 0.463 |
| + scope routing | 42.4% | 72.7% | 0.554 |
| **+ hybrid BM25 fusion** | **54.5%** | **87.9%** | **0.659** |

By content type — docs 100%, deployment SOPs 100% (MRR 1.000), Python code 85.7%, Go/Java 100%, long multi-sentence questions 50%.

---

## Project Structure

```
multimodal_rag/
├── configs/
│   └── settings.py            # All config in one place (paths, model names, params)
├── core/
│   └── models.py              # Shared data models (Chunk, RetrievedChunk, etc.)
├── ingestors/
│   ├── code_ingestor.py       # AST-based code chunker using tree-sitter
│   ├── doc_ingestor.py        # Text chunker for wikis, SOPs, Word docs, PDFs
│   └── image_ingestor.py      # VLM image describer for diagrams & flowcharts
├── vectordb/
│   ├── schema.py              # Qdrant collection schema & field definitions
│   ├── client.py              # Vector DB connection & collection management
│   └── indexer.py             # Upsert, delete, and batch-index chunks
├── retrieval/
│   ├── embedder.py            # Sentence-transformer embedding (locked model version)
│   ├── bm25_index.py          # BM25 keyword index, built from stored payloads
│   ├── hybrid_retriever.py    # RRF fusion of dense + BM25, scope routing, test demotion
│   └── reranker.py            # Cross-encoder — OPTIONAL, see "Why no reranker"
├── evaluation/
│   ├── golden_set.json        # Labelled questions → expected source files
│   └── evaluate_retrieval.py  # hit@k, MRR, per-category, pollution diagnostics
├── adapters/
│   ├── router.py              # Prompt classifier → adapter name
│   ├── trainer.py             # QLoRA fine-tuning entrypoint            [planned]
│   └── jsonl_builder.py       # Export JSONL training pairs per adapter type
├── utils/
│   ├── secrets_scanner.py     # TruffleHog-style regex scan before ingestion
│   ├── git_hook.py            # Incremental update on git commit
│   └── logger.py              # Structured logging
├── scripts/
│   ├── ingest_all.py          # One-shot: ingest everything from data/raw/
│   ├── build_bm25.py          # Build lexical index (run after any re-index)
│   ├── evaluate.py            # Run the retrieval evaluation
│   ├── export_training.py     # Export JSONL datasets for adapter training
│   └── query.py               # Interactive query tool for testing retrieval
├── app.py                     # Streamlit chat UI (scope selector + cited sources)
├── tests/
│   ├── test_ingestors.py
│   ├── test_retrieval.py
│   └── test_jsonl_builder.py
├── data/
│   ├── raw/
│   │   ├── code/              # .py .java .ts .go files
│   │   ├── docs/              # .md .txt .pdf .docx
│   │   └── images/            # diagrams / screenshots
│   └── processed/             # BM25 index & metadata cache (regenerable)
├── requirements.txt
└── README.md
```

---

## Quick Start

**1. Install**

```bash
pip install -r requirements.txt
```

**2. Start Qdrant**

Embedded mode needs no server — point it at a local folder. For a shared/server deployment:

```bash
docker run -p 6333:6333 -v $(pwd)/qdrant_storage:/qdrant/storage qdrant/qdrant
```

**3. Drop files into `data/raw/`**

```
data/raw/code/      ← .py, .java, .ts, .go, .js, .cpp files
data/raw/docs/      ← .md, .txt, .pdf, .docx, wiki exports
data/raw/images/    ← .png, .jpg architecture diagrams, flowcharts
```

**4. Ingest and index**

```bash
python scripts/ingest_all.py
```

**5. Build the lexical index** — required for hybrid search, and after every re-index

```bash
python scripts/build_bm25.py
```

**6. Check retrieval quality before trusting it**

```bash
python scripts/evaluate.py --hybrid --route-code
```

**7. Query**

```bash
python scripts/query.py "how are webhooks sent when a flag changes"
```

**8. Chat UI**

```bash
streamlit run app.py
```

**9. Export JSONL for adapter training**

```bash
python scripts/export_training.py --adapter bugfixer --output data/training/bugfixer.jsonl
```

---

## Retrieval Design

**Three-layer chunks.** Every chunk carries a metadata header (file, repo, imports, calls), a one-line semantic summary, and the body. All three are embedded together, so a plain-English question can match a code chunk.

**Hybrid, because dense alone fails on code.** Dense embeddings match meaning, which is why docs score 100%. But code answers are often a file named after the thing you asked about, and dense retrieval misses that entirely — a question about webhooks never returned `webhooks.py`, not even in the top 10. BM25 fixes it. The lexical index covers the **file path, symbol name, summary and body**, and the tokenizer splits identifiers both ways so `webhook` matches `webhooks.py` and `send_webhook`, and `feature state` matches `FeatureState`.

**Fusion parameters** (swept against the golden set, not guessed):

| Parameter | Value | Note |
|---|---|---|
| RRF constant `k` | 20 | lower = top ranks dominate |
| Dense weight | 2.0 | primary signal |
| Lexical weight | 1.0 | rescues recall failures dense can't see |
| Test-file penalty | 0.60 | auto-disabled when the query mentions tests |

1:1 weighting reaches hit@5 90.9% but costs top-1 accuracy; 2:1 gives 87.9% with much better ranking, which reads better to a user scanning cited sources.

**Scope routing.** Code questions are scoped to code chunks. Without it, prose that *discusses* a topic outranks the code that *implements* it — this alone moved code retrieval from 43% to 64%.

**Why no reranker.** Measured `hit@5 == hit@10`: when retrieval fails, the correct file isn't in the top 10 at all. A reranker only reorders what was already retrieved, so it cannot fix a recall failure. The module is kept for future use but is off by default — this decision is evidence-based, not preference.

---

## Evaluation

Retrieval is evaluated before generation, because most RAG failures are retrieval failures — if the wrong file is fetched, no model can recover.

The golden set pairs each question with the source file(s) that should be retrieved. The harness **validates every label against the live index** and warns on labels matching nothing, so the eval can't silently rot.

```bash
python scripts/evaluate.py --hybrid --route-code
```

Reports `hit@1/3/5/10`, MRR, per-category breakdown, plus pollution diagnostics (test files ranked first, self-referential docs in results). Needs no LLM and no API key.

Run it after any change to chunking, embeddings, fusion weights, or the index.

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

## Model Training  *(planned)*

RAG grounds answers in retrieved source. Fine-tuning teaches the model the *shape* of the work — how a patch is structured, how this codebase names things, what a good test looks like. The two are complementary: retrieval supplies facts, the adapter supplies form.

**Target base models**

| Model | Size | Role |
|---|---|---|
| `Qwen/Qwen2.5-Coder-32B-Instruct` | 32B | Primary — strongest open coding model at this scale |
| `deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct` | 16B (2.4B active, MoE) | Secondary — cheaper to serve, MoE routing |
| `Qwen/Qwen2.5-Coder-7B-Instruct` | 7B | Fallback for single-GPU inference |

**Method:** QLoRA — 4-bit NF4 base, double quantization, bf16 compute, LoRA adapters on attention and MLP projections. One adapter per task type, hot-swapped at inference over a single shared base.

**Hardware:** QLoRA on a 32B base needs a 24 GB+ GPU (A100 / H100 / 4090). It will not fit on a 6 GB laptop card — that tier tops out around 7B. Plan for rented GPU time on the 32B runs.

**Training data** comes from `scripts/export_training.py`, which pulls task-shaped pairs from the indexed corpus and git history. Retrieved private context is never exported as a training target — the index stays the boundary.

**Results** *(to be filled after the run)*

| Adapter | Base model | Eval | Target | Measured |
|---|---|---|---|---|
| `bugfixer` | Qwen2.5-Coder-32B | patch applies + tests pass | **65%** | *pending* |
| `unit_test_generator` | Qwen2.5-Coder-32B | generated tests pass | — | *pending* |
| `docs_generator` | Qwen2.5-Coder-7B | human rating | — | *pending* |

> Replace *pending* with measured values once training completes, and state the eval set size alongside each number — an accuracy figure without its denominator isn't reviewable.

---

## Key Design Decisions

- **Locked embedding model**: `BAAI/bge-m3`, 1024-dim — changing it invalidates the entire index and requires a full re-index. Version is pinned.
- **AST chunking**: functions and classes are never split mid-body (tree-sitter).
- **Hybrid search**: BM25 catches exact identifiers and filenames; dense catches meaning. Neither is sufficient alone — proven, not assumed.
- **Evaluation gates changes**: no retrieval change ships without a golden-set run.
- **BM25 rebuilt from stored payloads**: the lexical index is derived from text already in the vector DB, so it can always be rebuilt without the original chunk files.
- **No private data in training**: RAG index only — never exported to JSONL as training targets.
- **Incremental updates**: git hook re-chunks only changed files on commit.
- **Everything local at query time**: embedding, retrieval and generation run on your hardware. Note that LLM-written chunk summaries are a *build-time* step — use a local model there if the deployment must be fully air-gapped.

---

## Known Limitations

- **Long multi-sentence questions retrieve at ~50%.** When a question names a domain object more prominently than the mechanism ("who can change a **feature flag**"), both retrievers latch onto the wrong noun. Query rewriting or decomposition is the fix, not more index work.
- **Test files can crowd out source** on topics where tests outnumber implementation. Mitigated with a soft penalty, not eliminated.
- **Generation is the current quality ceiling**, not retrieval. A 1.5B generator garbles identifiers even when the correct chunks are retrieved and cited.
- **Chunk summaries currently require an LLM at build time.** Offline mode falls back to docstrings, at some cost to retrieval quality.