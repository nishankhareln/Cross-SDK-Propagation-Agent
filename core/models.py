"""
core/models.py
Shared data models used everywhere in the pipeline.
Think of these as the 'shape' of data at each stage.
"""
from dataclasses import dataclass, field
from typing import Optional, Literal
from enum import Enum
import uuid
import json
from datetime import datetime


# ── Chunk types ──────────────────────────────────────────────────────────────

class ChunkType(str, Enum):
    CODE_FUNCTION  = "code_function"   # A single function extracted via AST
    CODE_CLASS     = "code_class"      # A full class extracted via AST
    CODE_MODULE    = "code_module"     # Whole file (small files only)
    DOC_SECTION    = "doc_section"     # A paragraph/section from a wiki or SOP
    DOC_PAGE       = "doc_page"        # A full page (short pages)
    SOP_SECTION    = "sop_section"     # A paragraph/section from an SOP or runbook
    SOP_PAGE       = "sop_page"        # A full SOP page (short pages)
    IMAGE_DESC     = "image_desc"      # VLM-generated description of a diagram


@dataclass
class Chunk:
    """
    The universal unit of data in this pipeline.
    Everything — code, docs, image descriptions — becomes a Chunk before indexing.
    """
    # ── Identity ──────────────────────────────────────────────────────────
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    chunk_type: ChunkType = ChunkType.DOC_SECTION

    # ── Content ───────────────────────────────────────────────────────────
    text: str = ""                      # The actual text to embed and search
    raw_content: str = ""               # Original content before any processing

    # ── Source provenance ─────────────────────────────────────────────────
    source_file: str = ""               # Relative path to the source file
    source_repo: str = ""               # Repository name
    commit_hash: str = ""               # Git commit hash at time of indexing

    # ── Code-specific metadata (populated for code chunks) ────────────────
    language: Optional[str] = None      # python, java, typescript, etc.
    function_name: Optional[str] = None
    class_name: Optional[str] = None
    line_start: Optional[int] = None
    line_end: Optional[int] = None
    ast_node_type: Optional[str] = None   # function_definition, class_definition
    docstring: Optional[str] = None
    function_signature: Optional[str] = None
    imports: list = field(default_factory=list)   # Top-level imports in the file

    # ── Doc-specific metadata ─────────────────────────────────────────────
    doc_title: Optional[str] = None     # Document or page title
    section_header: Optional[str] = None
    page_number: Optional[int] = None
    doc_category: Optional[str] = None  # doc or sop

    # ── Image-specific metadata ───────────────────────────────────────────
    image_path: Optional[str] = None
    image_description: Optional[str] = None  # VLM output

    # ── Embedding metadata (set at index time) ────────────────────────────
    embedding_model: str = ""           # Model name — locked, never changes
    embedding_model_version: str = ""
    indexed_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())

    def to_dict(self) -> dict:
        """Convert to plain dict for Qdrant payload storage."""
        return {k: v for k, v in self.__dict__.items() if v is not None and v != ""}

    def assign_stable_id(self) -> str:
        """
        Derive a deterministic ID from chunk identity and content.
        This keeps re-ingestion stable across Qdrant and BM25.
        """
        identity = {
            "chunk_type": str(self.chunk_type),
            "source_file": self.source_file,
            "source_repo": self.source_repo,
            "language": self.language,
            "function_name": self.function_name,
            "class_name": self.class_name,
            "line_start": self.line_start,
            "line_end": self.line_end,
            "doc_title": self.doc_title,
            "section_header": self.section_header,
            "page_number": self.page_number,
            "image_path": self.image_path,
            "raw_content": self.raw_content,
            "text": self.text,
        }
        identity_text = json.dumps(identity, sort_keys=True, ensure_ascii=True)
        # Qdrant local backend expects UUID-compatible point IDs for string IDs.
        self.id = str(uuid.uuid5(uuid.NAMESPACE_URL, identity_text))
        return self.id

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class RetrievedChunk:
    """A chunk returned by retrieval, with its relevance scores."""
    chunk: Chunk
    dense_score: float = 0.0       # Cosine similarity from vector search
    bm25_score: float = 0.0        # BM25 keyword score
    rrf_score: float = 0.0         # Reciprocal Rank Fusion combined score
    rerank_score: Optional[float] = None   # Cross-encoder rerank score (final)

    @property
    def final_score(self) -> float:
        """The score to use for final ranking."""
        return self.rerank_score if self.rerank_score is not None else self.rrf_score


# ── Training data models ─────────────────────────────────────────────────────

@dataclass
class TrainingExample:
    """
    One JSONL training example for adapter fine-tuning.
    Format matches HuggingFace chat template.
    """
    adapter_type: str              # bugfixer, unit_test_generator, etc.
    system_prompt: str
    user_message: str              # The input (bug report, function, etc.)
    assistant_response: str        # The target output (patch, tests, docs, etc.)

    # ── Quality metadata ──────────────────────────────────────────────────
    source_chunks: list = field(default_factory=list)   # Chunk IDs used
    test_command: Optional[str] = None    # For bugfixer: verify command
    pass_rate: Optional[float] = None     # 1.0 = verified passing
    verified: bool = False                # Was this manually or programmatically verified?

    def to_jsonl(self) -> dict:
        """Export in HuggingFace chat format for adapter fine-tuning."""
        return {
            "messages": [
                {"role": "system",    "content": self.system_prompt},
                {"role": "user",      "content": self.user_message},
                {"role": "assistant", "content": self.assistant_response},
            ],
            "adapter": self.adapter_type,
            "test_command": self.test_command,
            "pass_rate": self.pass_rate,
            "verified": self.verified,
            "source_chunks": self.source_chunks,
        }


# ── Router models ─────────────────────────────────────────────────────────────

@dataclass
class RouterPrediction:
    """Output from the adapter router classifier."""
    adapter_name: str
    confidence: float
    fallback_to_base: bool = False   # True if confidence < threshold
    reasoning: Optional[str] = None
