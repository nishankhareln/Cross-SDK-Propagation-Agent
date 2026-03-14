"""
adapters/base_adapter.py

Base class for all RAG-powered adapters.

WHAT AN ADAPTER IS:
  An adapter is NOT the QLoRA model weight yet (we haven't trained yet).
  Right now, an adapter = a RAG pipeline tuned for one specific task.

  When you call bugfixer.run("fix the login timeout bug"), it:
    1. Retrieves the most relevant code + docs + image descriptions from Qdrant
    2. Builds a focused prompt for that specific task (bug fixing)
    3. Returns the context — ready to be sent to any LLM

  Later, when you have trained QLoRA weights:
    → You load the fine-tuned adapter weights
    → The same retrieval pipeline feeds context into the fine-tuned model
    → The model generates better answers because it was trained on your team's patterns

TODAY:
  RAG context is built and returned. You can pipe it to GPT-4o, Claude, or any LLM.
AFTER TRAINING:
  You attach the QLoRA adapter weights and the fine-tuned model handles generation.
"""
from dataclasses import dataclass
from retrieval.hybrid_retriever import HybridRetriever
from core.models import RetrievedChunk
from configs import settings
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class AdapterResponse:
    """
    What every adapter returns when you call .run(prompt).
    Contains the retrieved context ready to send to an LLM.
    """
    adapter_name:    str
    prompt:          str                       # The original developer query
    system_prompt:   str                       # Task-specific system instruction
    context_chunks:  list[RetrievedChunk]      # Retrieved code/doc/image chunks
    built_prompt:    str                       # Full prompt = system + context + query
    router_confidence: float = 0.0

    def to_llm_messages(self) -> list[dict]:
        """
        Format as OpenAI/Anthropic chat messages.
        Pipe this directly to any LLM API.

        Example:
            response = adapter.run("fix the login bug")
            messages = response.to_llm_messages()
            openai_client.chat.completions.create(model="gpt-4o", messages=messages)
        """
        return [
            {"role": "system",    "content": self.system_prompt},
            {"role": "user",      "content": self.built_prompt},
        ]

    def context_summary(self) -> str:
        """Human-readable summary of what was retrieved."""
        lines = [f"Retrieved {len(self.context_chunks)} chunks:"]
        for i, rc in enumerate(self.context_chunks, 1):
            c = rc.chunk
            score = f"{rc.final_score:.3f}"
            if c.function_name:
                lines.append(f"  [{i}] {score} | function: {c.function_name} | {c.source_file}")
            elif c.doc_title:
                lines.append(f"  [{i}] {score} | doc: {c.doc_title} > {c.section_header or ''}")
            elif c.chunk_type and "image" in str(c.chunk_type):
                lines.append(f"  [{i}] {score} | image: {c.image_path}")
            else:
                lines.append(f"  [{i}] {score} | {c.source_file}")
        return "\n".join(lines)


class BaseAdapter:
    """
    Base class for all task-specific adapters.
    Subclasses override:
      - adapter_name: the identifier string
      - _build_system_prompt(): returns the system instruction
      - _build_user_prompt(): formats query + retrieved context into final prompt
      - retrieval_filters: optional dict to scope search (e.g. {"language": "python"})
    """

    adapter_name: str = "base"
    retrieval_filters = {}
    retrieval_collections: list[str] | None = None

    def __init__(self):
        self.retriever = HybridRetriever()
        self.system_prompt = settings.training.system_prompts.get(
            self.adapter_name, "You are a helpful software engineering assistant."
        )

    def run(
        self,
        prompt: str,
        top_k: int = 8,
        filters: dict = None,
        collections: list[str] | None = None,
        skip_rerank: bool = False,
    ) -> AdapterResponse:
        """
        Main entry point. Given a developer prompt, retrieve context and build the full prompt.
        """
        # Merge adapter-level filters with call-level filters
        existing = getattr(self, 'retrieval_filters', {})
        if not isinstance(existing, dict):
            existing = {}
        merged_filters = {**existing, **(filters or {})}
        merged_collections = collections or self.retrieval_collections

        # Retrieve relevant chunks
        chunks = self.retriever.search(
            query=prompt,
            top_k=top_k,
            collections=merged_collections,
            filters=merged_filters or None,
            skip_rerank=skip_rerank,
        )

        # Build the full prompt
        user_prompt = self._build_user_prompt(prompt, chunks)
        system = self._build_system_prompt()

        return AdapterResponse(
            adapter_name=self.adapter_name,
            prompt=prompt,
            system_prompt=system,
            context_chunks=chunks,
            built_prompt=user_prompt,
        )

    def _build_system_prompt(self) -> str:
        """Override in subclasses to customize the system instruction."""
        return self.system_prompt

    def _build_user_prompt(self, query: str, chunks: list[RetrievedChunk]) -> str:
        """
        Default prompt builder. Subclasses override this to format context differently.
        """
        context_block = self._format_context(chunks)
        return f"{context_block}\n\n---\n\n{query}"

    def _format_context(self, chunks: list[RetrievedChunk]) -> str:
        """
        Format retrieved chunks into a readable context block.
        Code chunks get code fences. Doc/image chunks get plain text blocks.
        """
        if not chunks:
            return "No relevant context found in the codebase."

        parts = ["## Relevant Context from Codebase\n"]

        for i, rc in enumerate(chunks, 1):
            c = rc.chunk
            chunk_type = str(c.chunk_type).replace("ChunkType.", "")

            if "code" in chunk_type.lower():
                lang = c.language or "python"
                name = c.function_name or c.class_name or "unknown"
                parts.append(
                    f"### [{i}] {name} — `{c.source_file}` (lines {c.line_start}–{c.line_end})\n"
                    f"```{lang}\n{c.raw_content}\n```\n"
                )
            elif "image" in chunk_type.lower():
                parts.append(
                    f"### [{i}] Architecture Diagram — `{c.image_path}`\n"
                    f"{c.image_description or c.raw_content}\n"
                )
            else:
                title = c.doc_title or c.source_file or "Document"
                section = f" › {c.section_header}" if c.section_header else ""
                parts.append(
                    f"### [{i}] {title}{section}\n"
                    f"{c.raw_content or c.text}\n"
                )

        return "\n".join(parts)
