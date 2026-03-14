"""
adapters/adapters.py

Concrete RAG adapters, one per task type.
"""
from adapters.base_adapter import BaseAdapter, AdapterResponse
from core.models import RetrievedChunk
from vectordb.schema import CODE_COLLECTION, DOCS_COLLECTION, SOPS_COLLECTION, IMAGE_COLLECTION
from utils.logger import get_logger

logger = get_logger(__name__)


class BugFixerAdapter(BaseAdapter):
    """
    Retrieves code, docs, and image descriptions.
    Prompt format: bug report -> fix with test command.
    """

    adapter_name = "bugfixer"
    retrieval_collections = [CODE_COLLECTION, DOCS_COLLECTION, SOPS_COLLECTION, IMAGE_COLLECTION]

    def _build_system_prompt(self) -> str:
        return (
            "You are an expert software engineer specializing in debugging. "
            "You are given a bug report and all relevant code context from the codebase. "
            "Analyze the code carefully, identify the root cause, and provide:\n"
            "1. Root cause explanation (1-2 sentences)\n"
            "2. The minimal code fix (as a diff or complete fixed function)\n"
            "3. The exact test command to verify the fix works\n"
            "Be precise. Only fix what is broken - do not refactor unrelated code."
        )

    def _build_user_prompt(self, query: str, chunks: list[RetrievedChunk]) -> str:
        context = self._format_context(chunks)
        return (
            f"{context}\n\n"
            f"---\n\n"
            f"## Bug Report\n\n"
            f"{query}\n\n"
            f"Provide: root cause, fixed code, and test command."
        )

    def run(
        self,
        prompt: str,
        top_k: int = 8,
        filters: dict = None,
        collections: list[str] | None = None,
        skip_rerank: bool = False,
    ) -> AdapterResponse:
        return super().run(
            prompt,
            top_k=top_k,
            filters=filters,
            collections=collections,
            skip_rerank=skip_rerank,
        )


class UnitTestAdapter(BaseAdapter):
    """
    Retrieves code functions and classes.
    Prompt format: function -> comprehensive test file.
    """

    adapter_name = "unit_test_generator"
    retrieval_collections = [CODE_COLLECTION]

    def _build_system_prompt(self) -> str:
        return (
            "You are an expert software engineer specializing in test-driven development. "
            "You are given a function or class and its codebase context. "
            "Write a comprehensive test file that covers:\n"
            "- Normal / happy path cases\n"
            "- Edge cases (empty inputs, boundary values, None/null)\n"
            "- Error cases (exceptions, invalid inputs)\n"
            "- Any integration points visible in the context\n"
            "Use the testing framework appropriate for the language "
            "(pytest for Python, JUnit for Java, Jest for JavaScript/TypeScript). "
            "Each test must have a descriptive name. Add a brief comment explaining what each test covers."
        )

    def _build_user_prompt(self, query: str, chunks: list[RetrievedChunk]) -> str:
        code_chunks = [rc for rc in chunks if "code" in str(rc.chunk.chunk_type).lower()]
        other_chunks = [rc for rc in chunks if rc not in code_chunks]

        context = self._format_context(code_chunks + other_chunks[:2])
        return (
            f"{context}\n\n"
            f"---\n\n"
            f"## Task\n\n"
            f"{query}\n\n"
            f"Write a complete test file with all imports included."
        )

    def run(
        self,
        prompt: str,
        top_k: int = 8,
        filters: dict = None,
        collections: list[str] | None = None,
        skip_rerank: bool = False,
    ) -> AdapterResponse:
        return super().run(
            prompt,
            top_k=top_k,
            filters=filters,
            collections=collections,
            skip_rerank=skip_rerank,
        )


class DocsGeneratorAdapter(BaseAdapter):
    """
    Retrieves code chunks and documentation style examples.
    Prompt format: undocumented code -> complete docstring.
    """

    adapter_name = "docs_generator"
    retrieval_collections = [CODE_COLLECTION]

    def _build_system_prompt(self) -> str:
        return (
            "You are a technical writer and senior software engineer. "
            "You are given a function or class with no documentation, plus examples "
            "of existing documentation style from the same codebase. "
            "Write a complete, accurate docstring that matches the team's style. "
            "Include: what the function does, all parameters with types, "
            "return value, and any exceptions raised. "
            "Do not change the code - only add the docstring."
        )

    def _build_user_prompt(self, query: str, chunks: list[RetrievedChunk]) -> str:
        documented = [rc for rc in chunks if rc.chunk.docstring]
        undocumented = [rc for rc in chunks if not rc.chunk.docstring]

        style_examples = self._format_context(documented[:3])
        target_context = self._format_context(undocumented[:5])

        return (
            f"## Documentation Style Examples (from the same codebase)\n\n"
            f"{style_examples}\n\n"
            f"---\n\n"
            f"## Code to Document\n\n"
            f"{target_context}\n\n"
            f"---\n\n"
            f"Task: {query}\n\n"
            f"Write the docstring following the exact same style as the examples above."
        )


class APIIntegratorAdapter(BaseAdapter):
    """
    Retrieves API docs, image descriptions, and existing integration code.
    Prompt format: API spec + existing patterns -> new integration code.
    """

    adapter_name = "api_integrator"
    retrieval_collections = [CODE_COLLECTION, DOCS_COLLECTION, SOPS_COLLECTION, IMAGE_COLLECTION]

    def _build_system_prompt(self) -> str:
        return (
            "You are an expert software engineer specializing in API integrations. "
            "You are given API documentation and examples of how similar integrations "
            "are done in the same codebase. "
            "Write production-ready integration code that:\n"
            "- Follows the patterns already used in this codebase\n"
            "- Includes proper error handling (network errors, HTTP errors, timeouts)\n"
            "- Uses the same authentication approach as other integrations\n"
            "- Includes retry logic where appropriate\n"
            "Match the coding style visible in the context."
        )

    def _build_user_prompt(self, query: str, chunks: list[RetrievedChunk]) -> str:
        doc_chunks = [rc for rc in chunks if "doc" in str(rc.chunk.chunk_type).lower()]
        code_chunks = [rc for rc in chunks if "code" in str(rc.chunk.chunk_type).lower()]
        img_chunks = [rc for rc in chunks if "image" in str(rc.chunk.chunk_type).lower()]

        api_docs = self._format_context(doc_chunks + img_chunks)
        code_examples = self._format_context(code_chunks)

        return (
            f"## API Documentation\n\n{api_docs}\n\n"
            f"---\n\n"
            f"## Existing Integration Examples (same codebase)\n\n{code_examples}\n\n"
            f"---\n\n"
            f"## Task\n\n{query}\n\n"
            f"Write complete, production-ready integration code."
        )


class CodeStylerAdapter(BaseAdapter):
    """
    Retrieves well-written code examples from the same repo as style reference.
    Prompt format: messy code + style examples -> clean code.
    """

    adapter_name = "code_styler"
    retrieval_collections = [CODE_COLLECTION]

    def _build_system_prompt(self) -> str:
        return (
            "You are a senior software engineer doing a code quality review. "
            "You are given code to improve, plus examples of well-written code "
            "from the same codebase that define the team's style. "
            "Rewrite the code to match the team's style. Rules:\n"
            "- Do NOT change the logic or behaviour\n"
            "- Match naming conventions visible in the examples\n"
            "- Apply the same error handling patterns\n"
            "- Improve readability: extract magic numbers, improve variable names\n"
            "- Add type hints if the language supports them and examples use them\n"
            "Show the complete rewritten code, not a diff."
        )

    def _build_user_prompt(self, query: str, chunks: list[RetrievedChunk]) -> str:
        style_examples = self._format_context(chunks[:4])
        return (
            f"## Style Reference (well-written code from the same codebase)\n\n"
            f"{style_examples}\n\n"
            f"---\n\n"
            f"## Code to Improve\n\n"
            f"{query}\n\n"
            f"Rewrite this to match the style shown in the examples above."
        )


class ArchitectureGuardAdapter(BaseAdapter):
    """
    Retrieves diagram descriptions plus the most relevant implementation context.
    Prompt format: architecture/diagram concern -> mismatch analysis + minimal update plan.
    """

    adapter_name = "architecture_guard"
    retrieval_collections = [IMAGE_COLLECTION, CODE_COLLECTION, DOCS_COLLECTION, SOPS_COLLECTION]

    def _build_system_prompt(self) -> str:
        return (
            "You are an expert software architecture reviewer. "
            "Use the provided diagram context and implementation context to determine whether the code matches "
            "the intended architecture. Provide:\n"
            "1. Expected architecture behavior from the diagram\n"
            "2. Observed implementation evidence from the codebase\n"
            "3. Likely mismatch or missing pipeline/component\n"
            "4. The smallest safe update plan\n"
            "5. Validation steps"
        )

    def _build_user_prompt(self, query: str, chunks: list[RetrievedChunk]) -> str:
        image_chunks = [rc for rc in chunks if "image" in str(rc.chunk.chunk_type).lower()]
        code_chunks = [rc for rc in chunks if "code" in str(rc.chunk.chunk_type).lower()]
        doc_chunks = [rc for rc in chunks if rc not in image_chunks and rc not in code_chunks]

        diagram_context = self._format_context(image_chunks)
        code_context = self._format_context(code_chunks[:6])
        doc_context = self._format_context(doc_chunks[:2]) if doc_chunks else "No additional documentation context."

        return (
            f"## Diagram Context\n\n{diagram_context}\n\n"
            f"---\n\n"
            f"## Implementation Context\n\n{code_context}\n\n"
            f"---\n\n"
            f"## Supporting Documentation\n\n{doc_context}\n\n"
            f"---\n\n"
            f"## Architecture Review Task\n\n"
            f"{query}\n\n"
            f"Review the implementation against the architecture and return a focused change plan."
        )


ADAPTER_REGISTRY: dict[str, type] = {
    "bugfixer": BugFixerAdapter,
    "unit_test_generator": UnitTestAdapter,
    "docs_generator": DocsGeneratorAdapter,
    "api_integrator": APIIntegratorAdapter,
    "code_styler": CodeStylerAdapter,
    "architecture_guard": ArchitectureGuardAdapter,
}


def get_adapter(adapter_name: str) -> BaseAdapter:
    """Get an adapter instance by name."""
    cls = ADAPTER_REGISTRY.get(adapter_name)
    if cls is None:
        raise ValueError(
            f"Unknown adapter: '{adapter_name}'. "
            f"Available: {list(ADAPTER_REGISTRY.keys())}"
        )
    return cls()
