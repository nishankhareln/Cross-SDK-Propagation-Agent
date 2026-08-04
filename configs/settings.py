"""
configs/settings.py
All configuration in one place.

WHAT YOU NEED TO SET:
  1. Set your OpenAI API key as an environment variable:
       export OPENAI_API_KEY="sk-..."
     OR create a .env file in the project root:
       OPENAI_API_KEY=sk-...

  2. Make sure Qdrant is running:
       docker run -p 6333:6333 qdrant/qdrant

  3. Everything else works with defaults.
"""
import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

# â”€â”€ Load .env file if it exists â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# â”€â”€ Base paths â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_CODE_DIR = DATA_DIR / "raw" / "code"
RAW_DOCS_DIR = DATA_DIR / "raw" / "docs"
RAW_SOPS_DIR = DATA_DIR / "raw" / "sops"
RAW_IMAGES_DIR = DATA_DIR / "raw" / "images"
RAW_DIAGRAM_DIR = BASE_DIR / "diagram"
PROCESSED_DIR = DATA_DIR / "processed"
TRAINING_DIR = DATA_DIR / "training"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
CHECKPOINTS_DIR = ARTIFACTS_DIR / "checkpoints"
ADAPTER_ARTIFACTS_DIR = ARTIFACTS_DIR / "adapters"
REPORTS_DIR = ARTIFACTS_DIR / "reports"

# Auto-create directories
for d in [
    RAW_CODE_DIR,
    RAW_DOCS_DIR,
    RAW_SOPS_DIR,
    RAW_DIAGRAM_DIR,
    PROCESSED_DIR,
    TRAINING_DIR,
    ARTIFACTS_DIR,
    CHECKPOINTS_DIR,
    ADAPTER_ARTIFACTS_DIR,
    REPORTS_DIR,
]:
    d.mkdir(parents=True, exist_ok=True)


# â”€â”€ Qdrant Vector DB â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
@dataclass
class QdrantConfig:
    host: str = "localhost"
    port: int = 6333
    path: str = str(BASE_DIR / "qdrant_storage")
    code_collection: str = "code_chunks"
    docs_collection: str = "doc_chunks"
    sops_collection: str = "sop_chunks"
    images_collection: str = "image_chunks"
    vector_dim: int = 384


# â”€â”€ Embedding Model â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
@dataclass
class EmbeddingConfig:
    # CRITICAL: Never change this model after indexing without full re-index
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    # Model version tag for metadata tracking
    model_version: str = "v1.0"
    batch_size: int = 64
    device: str = "cpu"   # Change to "cuda" if GPU available


# â”€â”€ AST Code Chunking â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
@dataclass
class CodeChunkConfig:
    # Supported languages and their file extensions
    language_extensions: dict = field(default_factory=lambda: {
        "python":     [".py"],
        "java":       [".java"],
        "javascript": [".js", ".jsx"],
        "typescript": [".ts", ".tsx"],
        "go":         [".go"],
        "rust":       [".rs"],
        "cpp":        [".cpp", ".cc", ".cxx", ".h", ".hpp"],
    })
    # Max tokens per chunk (to stay within embedding model limits)
    max_chunk_tokens: int = 512
    # Include surrounding class context in function chunks
    include_class_context: bool = True
    # Overlap between adjacent chunks (in lines)
    overlap_lines: int = 5


# â”€â”€ Document Chunking â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
@dataclass
class DocChunkConfig:
    chunk_size: int = 400          # tokens per chunk
    chunk_overlap: int = 50        # overlap between chunks
    supported_formats: list = field(default_factory=lambda: [
        ".md", ".txt", ".pdf", ".docx", ".rst"
    ])
    sop_path_keywords: list = field(default_factory=lambda: [
        "sop",
        "runbook",
        "playbook",
        "workflow",
        "procedure",
        "operations",
        "operational",
        "incident",
        "troubleshoot",
        "troubleshooting",
        "checklist",
        "oncall",
        "testing",
        "test-types",
        "integration-tests",
        "parity-testing",
        "terraform-tests",
        "development-environment-setup",
    ])


# â”€â”€ Image / VLM (OpenAI vision) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
@dataclass
class VLMConfig:
    # "openai" â†’ OpenAI vision-capable model via API (requires OPENAI_API_KEY env var)
    # "local"  â†’ QwenVL on your GPU (no API key, needs ~16GB VRAM)
    provider: str = "openai"

    openai_model: str = "gpt-5.4"
    # API key is read from environment â€” NEVER hardcode it here
    openai_api_key: str = field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY", "")
    )
    local_model: str = "Qwen/Qwen2-VL-7B-Instruct"

    description_prompt: str = (
        "You are a technical documentation assistant analyzing a software engineering diagram or image. "
        "Return plain text only using exactly these section headings:\n"
        "DIAGRAM TYPE:\n"
        "OVERVIEW:\n"
        "COMPONENTS:\n"
        "CONNECTIONS:\n"
        "SYSTEM FLOW:\n"
        "TRAINING NOTES:\n"
        "Rules:\n"
        "- Identify whether this is an architecture diagram, component diagram, class diagram, "
        "  sequence diagram, data-flow diagram, flowchart, ERD, screenshot, or other.\n"
        "- In COMPONENTS, list every service, actor, module, class, datastore, queue, API, or label.\n"
        "- In CONNECTIONS, describe every arrow, dependency, relationship, and direction.\n"
        "- In SYSTEM FLOW, explain the end-to-end execution or data movement step by step.\n"
        "- In TRAINING NOTES, summarize the key concepts, vocabulary, responsibilities, and retrieval keywords.\n"
        "- If visible text exists, transcribe it where relevant.\n"
        "- Be specific and exhaustive, but keep each section readable."
    )
    max_tokens: int = 1024
    supported_formats: list = field(default_factory=lambda: [
        ".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"
    ])


# â”€â”€ BM25 â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
@dataclass
class BM25Config:
    index_path: Path = PROCESSED_DIR / "bm25_index.pkl"
    # BM25 parameters
    k1: float = 1.5   # Term frequency saturation
    b: float = 0.75   # Length normalization


# â”€â”€ Retrieval â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
@dataclass
class RetrievalConfig:
    # How many results to fetch from each (BM25 and dense) before fusion
    top_k_bm25: int = 20
    top_k_dense: int = 20
    # Final results after reranking
    top_k_final: int = 10
    # RRF (Reciprocal Rank Fusion) parameter
    rrf_k: int = 60
    # Reranker â€” "local" works without any API key
    # "local"  â†’ cross-encoder runs on CPU, no API key needed
    # "cohere" â†’ better quality, requires COHERE_API_KEY env var
    reranker_provider:    str = "local"
    cohere_model: str = "rerank-english-v3.0"
    local_reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"


# â”€â”€ Adapter Router â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
@dataclass
class RouterConfig:
    # Adapter names â€” must match exactly
    adapter_names: list = field(default_factory=lambda: [
        "bugfixer",
        "unit_test_generator",
        "docs_generator",
        "api_integrator",
        "code_styler",
        "architecture_guard",
    ])
    # Router model type: "sklearn" (fast) or "llm" (accurate)
    router_type: str = "sklearn"
    router_model_path: Path = PROCESSED_DIR / "router_classifier.pkl"
    # Confidence threshold â€” below this, fall back to base model
    confidence_threshold: float = 0.65


# â”€â”€ JSONL Export (Training Data) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
@dataclass
class TrainingConfig:
    # System prompt injected into every training sample
    system_prompts: dict = field(default_factory=lambda: {
        "bugfixer": (
            "You are an expert software engineer. You are given a bug report "
            "and the relevant code context. Write the minimal code patch that "
            "fixes the bug. Then provide the test command to verify the fix."
        ),
        "unit_test_generator": (
            "You are an expert software engineer specializing in testing. "
            "You are given a function or class. Write comprehensive unit tests "
            "that cover normal cases, edge cases, and error conditions."
        ),
        "docs_generator": (
            "You are a technical writer and software engineer. "
            "You are given a function or class with no documentation. "
            "Write a clear, accurate docstring following the project's style."
        ),
        "api_integrator": (
            "You are a software engineer. You are given an API specification "
            "and need to write the integration code that correctly calls this API, "
            "including error handling and edge cases."
        ),
        "code_styler": (
            "You are a senior software engineer doing code review. "
            "You are given code that does not follow best practices. "
            "Rewrite it to be clean, idiomatic, and production-ready. "
            "Do not change the logic, only the style and structure."
        ),
        "architecture_guard": (
            "You are an expert software architecture reviewer. "
            "You are given diagram context and implementation context. "
            "Check whether the code matches the intended architecture, identify likely mismatches "
            "or missing pipeline steps, point to the most relevant files or symbols, and propose "
            "the smallest safe update plan plus validation steps."
        ),
    })
    # Max tokens for training input context
    max_context_tokens: int = 3000
    code_adapter_names: list = field(default_factory=lambda: [
        "bugfixer",
        "unit_test_generator",
        "docs_generator",
        "code_styler",
    ])
    review_adapter_names: list = field(default_factory=lambda: [
        "architecture_guard",
        "doc_guard",
        "sop_guard",
    ])


@dataclass
class LocalGenerationConfig:
    config_path: Path = BASE_DIR / "configs" / "fine_tune_code_adapters.yaml"
    adapter_root: Path = ADAPTER_ARTIFACTS_DIR / "code"
    merged_adapter_root: Path = ADAPTER_ARTIFACTS_DIR / "merged"
    report_root: Path = REPORTS_DIR / "training"
    max_input_tokens: int = 4096
    max_new_tokens: int = 768
    temperature: float = 0.0
    top_p: float = 0.95
    repetition_penalty: float = 1.05
    do_sample: bool = False


# â”€â”€ Instantiated configs (import these) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
qdrant = QdrantConfig()
embedding = EmbeddingConfig()
code_chunk = CodeChunkConfig()
doc_chunk = DocChunkConfig()
vlm = VLMConfig()
bm25 = BM25Config()
retrieval = RetrievalConfig()
router = RouterConfig()
training = TrainingConfig()
local_generation = LocalGenerationConfig()


