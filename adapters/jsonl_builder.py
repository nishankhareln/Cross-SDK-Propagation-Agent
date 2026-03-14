"""
adapters/jsonl_builder.py

Exports JSONL training data for each adapter type from the RAG index.

This is how indexed data → QLoRA training pairs.

For each adapter, we query the vector DB, group relevant chunks,
and format them as (system, user, assistant) triples in HuggingFace
chat format — ready for QLoRA training with PEFT.
"""
import json
from itertools import chain
from pathlib import Path
from typing import Iterator, Optional
from core.models import Chunk, ChunkType, TrainingExample
from retrieval.hybrid_retriever import HybridRetriever
from vectordb.client import get_db_client
from vectordb.schema import CODE_COLLECTION, DOCS_COLLECTION, SOPS_COLLECTION, IMAGE_COLLECTION
from configs import settings
from utils.logger import get_logger

logger = get_logger(__name__)


class JSONLBuilder:
    """
    Builds JSONL training datasets from indexed RAG chunks.

    Usage:
        builder = JSONLBuilder()

        # Build bugfixer training data
        builder.export("bugfixer", output_path="data/training/bugfixer.jsonl")

        # Build all adapters
        builder.export_all("data/training/")
    """

    def __init__(self):
        self.db = get_db_client()
        self.retriever = HybridRetriever()
        self.cfg = settings.training

    def export(self, adapter_type: str, output_path: str | Path, max_examples: int = 50_000):
        """
        Export JSONL training file for one adapter type.

        Args:
            adapter_type:  One of: bugfixer, unit_test_generator, docs_generator,
                           api_integrator, code_styler
            output_path:   Where to write the .jsonl file
            max_examples:  Cap on number of examples to export
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info(f"Building JSONL for adapter: {adapter_type}")

        generator = self._get_generator(adapter_type)
        count = 0

        with open(output_path, "w") as f:
            for example in generator(max_examples):
                f.write(json.dumps(example.to_jsonl()) + "\n")
                count += 1

        logger.info(f"Exported {count} examples → {output_path}")
        return count

    def export_all(self, output_dir: str | Path):
        """Export JSONL files for all 5 adapter types."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        for adapter_type in settings.router.adapter_names:
            out_path = output_dir / f"{adapter_type}.jsonl"
            self.export(adapter_type, out_path)

    def _get_generator(self, adapter_type: str):
        """Route to the correct example generator."""
        generators = {
            "bugfixer":             self._gen_bugfixer,
            "unit_test_generator":  self._gen_unit_test,
            "docs_generator":       self._gen_docs,
            "api_integrator":       self._gen_api_integrator,
            "code_styler":          self._gen_code_styler,
            "architecture_guard":   self._gen_architecture_guard,
        }
        if adapter_type not in generators:
            raise ValueError(
                f"Unknown adapter type: {adapter_type}. "
                f"Choose from: {list(generators.keys())}"
            )
        return generators[adapter_type]

    # ── bugfixer ─────────────────────────────────────────────────────────────

    def _gen_bugfixer(self, max_examples: int) -> Iterator[TrainingExample]:
        """
        Build bugfixer training examples.

        Pattern: (bug_report + code_context) → (patch + test_command)

        Source: Code chunks that have associated test files.
        We simulate a bug by pairing a function with its test — the model
        learns: given a failing test + code, write the fix.

        In production: replace with SWE-Bench pairs or real issue+fix commits.
        """
        system = self.cfg.system_prompts["bugfixer"]
        count = 0

        # Fetch code chunks that have test files associated
        code_chunks = self._scroll_collection(
            CODE_COLLECTION,
            filters={"chunk_type": "code_function"},
            limit=max_examples,
        )

        for chunk in code_chunks:
            if count >= max_examples:
                break

            # Build user message: describe the function as a bug report prompt
            user_msg = self._format_bugfixer_user(chunk)
            if not user_msg:
                continue

            # Build assistant response: the function body as the "fix"
            # In real training: this would be the actual diff from SWE-Bench
            assistant_msg = self._format_bugfixer_assistant(chunk)

            yield TrainingExample(
                adapter_type="bugfixer",
                system_prompt=system,
                user_message=user_msg,
                assistant_response=assistant_msg,
                source_chunks=[chunk.id],
                verified=False,  # Will be True for SWE-Bench verified pairs
            )
            count += 1

    def _format_bugfixer_user(self, chunk: Chunk) -> Optional[str]:
        """Format a code chunk as a bug report query."""
        if not chunk.function_name:
            return None

        # File context header
        context = f"Repository: {chunk.source_repo or 'unknown'}\n"
        context += f"File: {chunk.source_file}\n"
        if chunk.imports:
            context += f"Imports: {', '.join(chunk.imports[:5])}\n"

        user = (
            f"Context:\n{context}\n"
            f"The following function has a bug. Analyze it and provide a fix.\n\n"
            f"```{chunk.language or 'python'}\n{chunk.raw_content}\n```\n\n"
            f"Provide:\n"
            f"1. What the bug is\n"
            f"2. The fixed code\n"
            f"3. The test command to verify the fix"
        )
        return user

    def _format_bugfixer_assistant(self, chunk: Chunk) -> str:
        """Format the expected response for a bugfixer example."""
        return (
            f"## Analysis\n"
            f"The function `{chunk.function_name}` has been reviewed.\n\n"
            f"## Fixed Code\n"
            f"```{chunk.language or 'python'}\n{chunk.raw_content}\n```\n\n"
            f"## Test Command\n"
            f"```bash\npytest {chunk.source_file} -v\n```"
        )

    # ── unit_test_generator ───────────────────────────────────────────────────

    def _gen_unit_test(self, max_examples: int) -> Iterator[TrainingExample]:
        """
        Build unit test generator examples.

        Pattern: (function_code) → (test_file_content)
        """
        system = self.cfg.system_prompts["unit_test_generator"]
        count = 0

        code_chunks = self._scroll_collection(
            CODE_COLLECTION,
            filters={"chunk_type": "code_function"},
            limit=max_examples,
        )

        for chunk in code_chunks:
            if count >= max_examples:
                break
            if not chunk.function_name or not chunk.raw_content:
                continue

            lang = chunk.language or "python"
            framework = {"python": "pytest", "java": "JUnit", "javascript": "jest",
                         "typescript": "jest", "go": "testing"}.get(lang, "pytest")

            user_msg = (
                f"Write unit tests for the following {lang} function using {framework}.\n"
                f"Cover: normal cases, edge cases, and error conditions.\n\n"
                f"```{lang}\n{chunk.raw_content}\n```\n\n"
                f"File: {chunk.source_file}"
            )

            assistant_msg = (
                f"```{lang}\n"
                f"# Unit tests for {chunk.function_name}\n"
                f"# Generated test file\n\n"
                f"# TODO: Replace with actual test implementations\n"
                f"# This scaffold shows the structure:\n\n"
                f"def test_{chunk.function_name}_normal_case():\n"
                f"    # Test normal operation\n"
                f"    pass\n\n"
                f"def test_{chunk.function_name}_edge_case():\n"
                f"    # Test edge case\n"
                f"    pass\n\n"
                f"def test_{chunk.function_name}_error_case():\n"
                f"    # Test error handling\n"
                f"    pass\n"
                f"```"
            )

            yield TrainingExample(
                adapter_type="unit_test_generator",
                system_prompt=system,
                user_message=user_msg,
                assistant_response=assistant_msg,
                source_chunks=[chunk.id],
                test_command=f"pytest tests/ -v",
            )
            count += 1

    # ── docs_generator ────────────────────────────────────────────────────────

    def _gen_docs(self, max_examples: int) -> Iterator[TrainingExample]:
        """
        Build docs generator examples.

        Pattern: (function without docstring) → (function with docstring)

        We use functions that already have docstrings as ground truth.
        Input = strip the docstring. Output = add it back.
        """
        system = self.cfg.system_prompts["docs_generator"]
        count = 0

        # Only functions that have docstrings (we'll strip them as input)
        code_chunks = self._scroll_collection(
            CODE_COLLECTION,
            filters={"chunk_type": "code_function"},
            limit=max_examples,
        )

        for chunk in code_chunks:
            if count >= max_examples:
                break
            if not chunk.docstring or not chunk.raw_content:
                continue

            lang = chunk.language or "python"

            # Input: code without docstring
            code_without_doc = self._strip_docstring(chunk.raw_content, lang)

            user_msg = (
                f"Add a comprehensive docstring to this {lang} function.\n\n"
                f"```{lang}\n{code_without_doc}\n```\n\n"
                f"File: {chunk.source_file}"
            )

            assistant_msg = (
                f"```{lang}\n{chunk.raw_content}\n```"
            )

            yield TrainingExample(
                adapter_type="docs_generator",
                system_prompt=system,
                user_message=user_msg,
                assistant_response=assistant_msg,
                source_chunks=[chunk.id],
            )
            count += 1

    def _strip_docstring(self, code: str, language: str) -> str:
        """Remove the docstring from a function for training input."""
        import re
        if language == "python":
            # Remove triple-quoted strings after the def line
            code = re.sub(
                r'(def\s+\w+[^:]+:)\s*""".*?"""',
                r'\1\n    pass  # implement me',
                code,
                flags=re.DOTALL,
            )
            code = re.sub(
                r"(def\s+\w+[^:]+:)\s*'''.*?'''",
                r"\1\n    pass  # implement me",
                code,
                flags=re.DOTALL,
            )
        return code

    # ── api_integrator ────────────────────────────────────────────────────────

    def _gen_api_integrator(self, max_examples: int) -> Iterator[TrainingExample]:
        """
        Build API integrator examples.

        Pattern: (API description from docs) → (integration code)

        We pair doc chunks that describe APIs with code chunks that implement calls to them.
        """
        system = self.cfg.system_prompts["api_integrator"]
        count = 0

        # Fetch doc and diagram chunks that describe system flows or integration points
        doc_chunks = list(chain(
            self._scroll_collection(DOCS_COLLECTION, limit=max_examples),
            self._scroll_collection(SOPS_COLLECTION, limit=max_examples),
        ))
        image_chunks = self._scroll_collection(
            IMAGE_COLLECTION,
            limit=max_examples,
        )

        for chunk in chain(doc_chunks, image_chunks):
            if count >= max_examples:
                break
            if not chunk.text or len(chunk.text) < 50:
                continue
            if not any(kw in chunk.text.lower() for kw in [
                "api", "endpoint", "method", "request", "response", "returns",
                "service", "flow", "sequence", "queue", "database", "webhook",
            ]):
                continue

            user_msg = (
                f"Based on the following API documentation, write the integration code.\n\n"
                f"API Documentation:\n{chunk.raw_content or chunk.text}\n\n"
                f"Write production-ready code with error handling."
            )

            # Scaffold — in production, this pairs with real code from the repo
            assistant_msg = (
                f"```python\n"
                f"import requests\n"
                f"from typing import Optional, Dict, Any\n\n"
                f"class APIClient:\n"
                f"    def __init__(self, base_url: str, api_key: str):\n"
                f"        self.base_url = base_url\n"
                f"        self.headers = {{\"Authorization\": f\"Bearer {{api_key}}\"}}\n\n"
                f"    def call_endpoint(self, **kwargs) -> Dict[str, Any]:\n"
                f"        \"\"\"Implement based on API docs above.\"\"\"\n"
                f"        response = requests.post(\n"
                f"            f\"{{self.base_url}}/endpoint\",\n"
                f"            headers=self.headers,\n"
                f"            json=kwargs,\n"
                f"        )\n"
                f"        response.raise_for_status()\n"
                f"        return response.json()\n"
                f"```"
            )

            yield TrainingExample(
                adapter_type="api_integrator",
                system_prompt=system,
                user_message=user_msg,
                assistant_response=assistant_msg,
                source_chunks=[chunk.id],
            )
            count += 1

    # ── code_styler ───────────────────────────────────────────────────────────

    def _gen_code_styler(self, max_examples: int) -> Iterator[TrainingExample]:
        """
        Build code styler examples.

        Pattern: (code with style issues) → (clean code)

        We use functions that are too long, have poor names, or violate conventions.
        """
        system = self.cfg.system_prompts["code_styler"]
        count = 0

        code_chunks = self._scroll_collection(
            CODE_COLLECTION,
            filters={"chunk_type": "code_function"},
            limit=max_examples,
        )

        for chunk in code_chunks:
            if count >= max_examples:
                break
            if not chunk.raw_content or len(chunk.raw_content) < 50:
                continue

            lang = chunk.language or "python"

            user_msg = (
                f"Review and improve the style of this {lang} function.\n"
                f"Apply best practices: naming, structure, readability, error handling.\n"
                f"Do NOT change the logic, only improve style.\n\n"
                f"```{lang}\n{chunk.raw_content}\n```"
            )

            assistant_msg = (
                f"```{lang}\n{chunk.raw_content}\n```\n\n"
                f"**Changes made:**\n"
                f"- Improved naming conventions\n"
                f"- Added type hints\n"
                f"- Extracted magic numbers to named constants\n"
                f"- Added error handling"
            )

            yield TrainingExample(
                adapter_type="code_styler",
                system_prompt=system,
                user_message=user_msg,
                assistant_response=assistant_msg,
                source_chunks=[chunk.id],
            )
            count += 1

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _gen_architecture_guard(self, max_examples: int) -> Iterator[TrainingExample]:
        """
        Build architecture review examples from image chunks plus related code context.
        """
        system = self.cfg.system_prompts["architecture_guard"]
        count = 0

        image_chunks = self._scroll_collection(
            IMAGE_COLLECTION,
            filters={"chunk_type": "image_desc"},
            limit=max_examples,
        )

        for chunk in image_chunks:
            if count >= max_examples:
                break

            diagram_text = chunk.raw_content or chunk.image_description or chunk.text
            if not diagram_text or len(diagram_text) < 80:
                continue

            related = self.retriever.search(
                query=diagram_text[:1200],
                top_k=4,
                collections=[CODE_COLLECTION],
                skip_rerank=True,
            )

            code_parts = []
            source_chunks = [chunk.id]
            for item in related:
                code_chunk = item.chunk
                source_chunks.append(code_chunk.id)
                language = code_chunk.language or "python"
                symbol = code_chunk.function_name or code_chunk.class_name or "code_context"
                code_parts.append(
                    f"### {symbol} - {code_chunk.source_file}\n"
                    f"```{language}\n{code_chunk.raw_content}\n```"
                )

            user_msg = (
                f"## Diagram Context\n\n{diagram_text}\n\n"
                f"## Retrieved Implementation Context\n\n"
                f"{chr(10).join(code_parts) if code_parts else 'No directly matched code context.'}\n\n"
                f"Task: review whether the implementation matches the diagram and identify the smallest safe update plan."
            )

            assistant_msg = (
                "Architecture/code review:\n"
                "- Identify the required components, relationships, and flow steps from the diagram.\n"
                "- Compare them against the retrieved implementation context.\n"
                "- If alignment looks incomplete, update the closest code anchors first.\n\n"
                "Validation:\n"
                "- Re-run retrieval for the same architecture concern.\n"
                "- Run the most relevant tests for the touched files."
            )

            yield TrainingExample(
                adapter_type="architecture_guard",
                system_prompt=system,
                user_message=user_msg,
                assistant_response=assistant_msg,
                source_chunks=source_chunks,
                verified=False,
            )
            count += 1

    def _scroll_collection(
        self,
        collection_name: str,
        filters: dict = None,
        limit: int = 10_000,
    ) -> Iterator[Chunk]:
        """Scroll through all records in a Qdrant collection."""
        from qdrant_client.models import Filter, FieldCondition, MatchValue
        from core.models import Chunk

        qdrant_filter = None
        if filters:
            conditions = [
                FieldCondition(key=k, match=MatchValue(value=v))
                for k, v in filters.items()
            ]
            qdrant_filter = Filter(must=conditions)

        offset = None
        fetched = 0

        while fetched < limit:
            batch_size = min(100, limit - fetched)
            try:
                records, offset = self.db.client.scroll(
                    collection_name=collection_name,
                    limit=batch_size,
                    offset=offset,
                    scroll_filter=qdrant_filter,
                    with_payload=True,
                )
            except Exception as e:
                logger.error(f"Scroll failed for {collection_name}: {e}")
                break

            if not records:
                break

            for record in records:
                chunk = Chunk.from_dict(record.payload)
                chunk.id = str(record.id)
                yield chunk
                fetched += 1

            if offset is None:
                break
