"""
vectordb/schema.py

Qdrant collection schema.
Defines the shape of each collection, the vector config, and all metadata fields.

We use 3 collections — one per content type — so we can:
  - Search code-only, docs-only, or all at once
  - Apply different indexing strategies per type
  - Delete/re-index one type without touching others
"""
from qdrant_client.models import (
    VectorParams,
    Distance,
    PayloadSchemaType,
    CreateAliasOperation,
    OptimizersConfigDiff,
)
from configs import settings


# ── Collection names ─────────────────────────────────────────────────────────
CODE_COLLECTION  = settings.qdrant.code_collection    # "code_chunks"
DOCS_COLLECTION  = settings.qdrant.docs_collection    # "doc_chunks"
SOPS_COLLECTION  = settings.qdrant.sops_collection    # "sop_chunks"
IMAGE_COLLECTION = settings.qdrant.images_collection  # "image_chunks"

ALL_COLLECTIONS = [CODE_COLLECTION, DOCS_COLLECTION, SOPS_COLLECTION, IMAGE_COLLECTION]


# ── Vector config ─────────────────────────────────────────────────────────────
# all-MiniLM-L6-v2 → 384 dimensions, cosine similarity
VECTOR_CONFIG = VectorParams(
    size=settings.qdrant.vector_dim,      # 384
    distance=Distance.COSINE,
)


# ── Payload (metadata) fields indexed for fast filtering ─────────────────────
# These are the fields you can filter on during retrieval.
# Example: retriever.search(query, filters={"language": "python", "source_repo": "auth-service"})

CODE_PAYLOAD_SCHEMA = {
    "chunk_type":               PayloadSchemaType.KEYWORD,
    "language":                 PayloadSchemaType.KEYWORD,
    "source_file":              PayloadSchemaType.KEYWORD,
    "source_repo":              PayloadSchemaType.KEYWORD,
    "function_name":            PayloadSchemaType.TEXT,     # Full-text search on names
    "class_name":               PayloadSchemaType.TEXT,
    "commit_hash":              PayloadSchemaType.KEYWORD,
    "embedding_model":          PayloadSchemaType.KEYWORD,
    "embedding_model_version":  PayloadSchemaType.KEYWORD,
    "line_start":               PayloadSchemaType.INTEGER,
    "line_end":                 PayloadSchemaType.INTEGER,
}

DOCS_PAYLOAD_SCHEMA = {
    "chunk_type":               PayloadSchemaType.KEYWORD,
    "source_file":              PayloadSchemaType.KEYWORD,
    "source_repo":              PayloadSchemaType.KEYWORD,
    "doc_category":             PayloadSchemaType.KEYWORD,
    "doc_title":                PayloadSchemaType.TEXT,
    "section_header":           PayloadSchemaType.TEXT,
    "page_number":              PayloadSchemaType.INTEGER,
    "embedding_model":          PayloadSchemaType.KEYWORD,
    "embedding_model_version":  PayloadSchemaType.KEYWORD,
}

SOPS_PAYLOAD_SCHEMA = {
    "chunk_type":               PayloadSchemaType.KEYWORD,
    "source_file":              PayloadSchemaType.KEYWORD,
    "source_repo":              PayloadSchemaType.KEYWORD,
    "doc_category":             PayloadSchemaType.KEYWORD,
    "doc_title":                PayloadSchemaType.TEXT,
    "section_header":           PayloadSchemaType.TEXT,
    "page_number":              PayloadSchemaType.INTEGER,
    "embedding_model":          PayloadSchemaType.KEYWORD,
    "embedding_model_version":  PayloadSchemaType.KEYWORD,
}

IMAGE_PAYLOAD_SCHEMA = {
    "chunk_type":               PayloadSchemaType.KEYWORD,
    "source_file":              PayloadSchemaType.KEYWORD,
    "source_repo":              PayloadSchemaType.KEYWORD,
    "image_path":               PayloadSchemaType.KEYWORD,
    "doc_title":                PayloadSchemaType.TEXT,
    "section_header":           PayloadSchemaType.TEXT,
    "embedding_model":          PayloadSchemaType.KEYWORD,
    "embedding_model_version":  PayloadSchemaType.KEYWORD,
}

PAYLOAD_SCHEMAS = {
    CODE_COLLECTION:  CODE_PAYLOAD_SCHEMA,
    DOCS_COLLECTION:  DOCS_PAYLOAD_SCHEMA,
    SOPS_COLLECTION:  SOPS_PAYLOAD_SCHEMA,
    IMAGE_COLLECTION: IMAGE_PAYLOAD_SCHEMA,
}


# ── Optimizer config (performance tuning) ────────────────────────────────────
# For a small team (8-10 engineers), a single shard with these settings is fine.
OPTIMIZER_CONFIG = OptimizersConfigDiff(
    indexing_threshold=20_000,    # Build HNSW index after 20k vectors
    memmap_threshold=50_000,      # Use mmap for large collections
)
