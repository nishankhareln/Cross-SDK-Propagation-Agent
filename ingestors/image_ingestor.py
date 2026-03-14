"""
ingestors/image_ingestor.py

Multimodal ingestor for architecture diagrams, flowcharts, screenshots,
and other technical images.
"""
import base64
from pathlib import Path
import re
from typing import Iterator, Optional

from core.models import Chunk, ChunkType
from configs import settings
from utils.logger import get_logger

logger = get_logger(__name__)


SECTION_HEADERS = (
    "DIAGRAM TYPE",
    "OVERVIEW",
    "COMPONENTS",
    "CONNECTIONS",
    "SYSTEM FLOW",
    "TRAINING NOTES",
)

HEADER_ALIASES = {
    "DIAGRAM TYPE": (
        "DIAGRAM TYPE",
        "TYPE",
        "DIAGRAM CATEGORY",
    ),
    "OVERVIEW": (
        "OVERVIEW",
        "SUMMARY",
        "DESCRIPTION",
    ),
    "COMPONENTS": (
        "COMPONENTS",
        "COMPONENT",
        "NODES",
        "ENTITIES",
    ),
    "CONNECTIONS": (
        "CONNECTIONS",
        "RELATIONSHIPS",
        "LINKS",
        "EDGES",
        "DEPENDENCIES",
    ),
    "SYSTEM FLOW": (
        "SYSTEM FLOW",
        "FLOW",
        "WORKFLOW",
        "DATA FLOW",
        "PROCESS FLOW",
    ),
    "TRAINING NOTES": (
        "TRAINING NOTES",
        "NOTES",
        "KEYWORDS",
        "INSIGHTS",
    ),
}


def _normalize_header_key(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().upper())


HEADER_LOOKUP = {}
for canonical, aliases in HEADER_ALIASES.items():
    HEADER_LOOKUP[_normalize_header_key(canonical)] = canonical
    for alias in aliases:
        HEADER_LOOKUP[_normalize_header_key(alias)] = canonical


class ImageIngestor:
    """
    Converts images to searchable text chunks using a Vision Language Model.
    """

    def __init__(self, api_key: Optional[str] = None):
        self.cfg = settings.vlm
        self.api_key = api_key or self.cfg.openai_api_key
        self._client = None
        self._resolved_openai_model: Optional[str] = None

    def _get_client(self):
        """Lazy-load the VLM client."""
        if self._client is not None:
            return self._client

        if self.cfg.provider == "openai":
            try:
                from openai import OpenAI
                key = self._sanitize_api_key(self.api_key)
                if not key:
                    raise ValueError(
                        "OpenAI API key not found.\n"
                        "Set it with: export OPENAI_API_KEY='sk-...'\n"
                        "Or add OPENAI_API_KEY=sk-... to your .env file"
                    )
                # Force official OpenAI API endpoint to avoid accidental
                # OPENAI_BASE_URL overrides pointing to non-vision backends.
                self._client = OpenAI(
                    api_key=key,
                    base_url="https://api.openai.com/v1",
                )
            except ImportError:
                raise ImportError("openai not installed. Run: pip install openai")
        elif self.cfg.provider == "local":
            self._client = LocalVLMClient()

        return self._client

    def _sanitize_api_key(self, key: Optional[str]) -> str:
        if not key:
            return ""
        # Remove accidental quotes/newlines/control chars from copied keys.
        cleaned = re.sub(r"[\x00-\x1F\x7F]", "", key)
        return cleaned.strip().strip('"').strip("'")

    def ingest_file(self, file_path: str | Path, repo_name: str = "", commit_hash: str = "") -> Iterator[Chunk]:
        """
        Describe one image file using a VLM and return diagram-aware chunks.
        """
        file_path = Path(file_path)

        if file_path.suffix.lower() not in self.cfg.supported_formats:
            logger.debug(f"Skipping unsupported image format: {file_path}")
            return

        logger.info(f"Describing image: {file_path}")

        description = self._describe_image(file_path)
        if not description:
            logger.warning(f"VLM returned empty description for {file_path}")
            return

        yield from self._build_chunks_from_description(
            file_path=file_path,
            description=description,
            repo_name=repo_name,
            commit_hash=commit_hash,
        )

    def _describe_image(self, file_path: Path) -> Optional[str]:
        """
        Send image to VLM and get back a text description.
        Returns None on failure.
        """
        if self.cfg.provider == "openai":
            return self._describe_openai(file_path)
        if self.cfg.provider == "local":
            return self._describe_local(file_path)
        raise ValueError(f"Unknown VLM provider: {self.cfg.provider}")

    def _describe_openai(self, file_path: Path) -> Optional[str]:
        """Use OpenAI vision model to describe the image."""
        client = self._get_client()
        image_data = self._encode_image(file_path)
        media_type = self._get_media_type(file_path)
        data_url = f"data:{media_type};base64,{image_data}"
        models_to_try = self._candidate_models()
        errors = []

        for model_name in models_to_try:
            # Primary path: OpenAI Responses API (current multimodal path).
            if hasattr(client, "responses"):
                try:
                    response = client.responses.create(
                        model=model_name,
                        max_output_tokens=self.cfg.max_tokens,
                        input=[
                            {
                                "role": "user",
                                "content": [
                                    {"type": "input_text", "text": self.cfg.description_prompt},
                                    {"type": "input_image", "image_url": data_url},
                                ],
                            }
                        ],
                    )
                    text = self._responses_output_to_text(response)
                    if text:
                        self._resolved_openai_model = model_name
                        return text
                    errors.append(f"{model_name}: responses returned empty text")
                except Exception as e:
                    errors.append(f"{model_name}: responses {self._format_openai_error(e)}")

            # Compatibility fallback: Chat Completions vision format.
            try:
                response = client.chat.completions.create(
                    model=model_name,
                    max_tokens=self.cfg.max_tokens,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": data_url,
                                    },
                                },
                                {
                                    "type": "text",
                                    "text": self.cfg.description_prompt,
                                },
                            ],
                        }
                    ],
                )
                text = self._content_to_text(response.choices[0].message.content)
                if text:
                    self._resolved_openai_model = model_name
                    return text
                errors.append(f"{model_name}: chat.completions returned empty text")
            except Exception as e:
                errors.append(f"{model_name}: chat {self._format_openai_error(e)}")

        logger.error(
            f"OpenAI image description failed for {file_path} after trying models "
            f"{models_to_try}: {' || '.join(errors[:6])}"
        )
        return None

    def _candidate_models(self) -> list[str]:
        if self._resolved_openai_model:
            return [self._resolved_openai_model]

        candidates = [self.cfg.openai_model]
        unique = []
        seen = set()
        for model_name in candidates:
            normalized = (model_name or "").strip()
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            unique.append(normalized)
        return unique

    def _describe_local(self, file_path: Path) -> Optional[str]:
        """Use local VLM (QwenVL) to describe the image."""
        try:
            client = self._get_client()
            return client.describe(file_path, self.cfg.description_prompt)
        except Exception as e:
            logger.error(f"Local VLM description failed for {file_path}: {e}")
            return None

    def _build_chunks_from_description(
        self,
        file_path: Path,
        description: str,
        repo_name: str,
        commit_hash: str,
    ) -> list[Chunk]:
        description = self._normalize_description(description)
        sections = self._parse_structured_description(description)
        diagram_type = sections.get("DIAGRAM TYPE", "technical diagram")

        if not sections:
            return [self._make_image_chunk(
                file_path=file_path,
                repo_name=repo_name,
                commit_hash=commit_hash,
                diagram_type=diagram_type,
                section_header="diagram_analysis",
                content=description,
                full_description=description,
            )]

        chunk_specs = [
            ("overview", ("OVERVIEW",)),
            ("architecture", ("COMPONENTS", "CONNECTIONS")),
            ("system_flow", ("SYSTEM FLOW", "TRAINING NOTES")),
        ]

        chunks = []
        for section_header, section_names in chunk_specs:
            blocks = []
            for section_name in section_names:
                content = sections.get(section_name, "").strip()
                if content:
                    blocks.append(f"{section_name.title()}:\n{content}")

            if not blocks:
                continue

            chunks.append(self._make_image_chunk(
                file_path=file_path,
                repo_name=repo_name,
                commit_hash=commit_hash,
                diagram_type=diagram_type,
                section_header=section_header,
                content="\n\n".join(blocks),
                full_description=description,
            ))

        if not chunks:
            chunks.append(self._make_image_chunk(
                file_path=file_path,
                repo_name=repo_name,
                commit_hash=commit_hash,
                diagram_type=diagram_type,
                section_header="diagram_analysis",
                content=description,
                full_description=description,
            ))

        chunks.append(self._make_image_chunk(
            file_path=file_path,
            repo_name=repo_name,
            commit_hash=commit_hash,
            diagram_type=diagram_type,
            section_header="full_diagram_description",
            content=description,
            full_description=description,
        ))

        return chunks

    def _make_image_chunk(
        self,
        file_path: Path,
        repo_name: str,
        commit_hash: str,
        diagram_type: str,
        section_header: str,
        content: str,
        full_description: Optional[str] = None,
    ) -> Chunk:
        enriched_text = (
            f"[DIAGRAM] {file_path.name}\n"
            f"Diagram Type: {diagram_type}\n"
            f"Section: {section_header}\n"
            f"Source: {file_path}\n"
            f"{content}"
        )

        return Chunk(
            chunk_type=ChunkType.IMAGE_DESC,
            text=enriched_text,
            raw_content=content,
            source_file=str(file_path),
            source_repo=repo_name,
            commit_hash=commit_hash,
            image_path=str(file_path),
            image_description=full_description or content,
            doc_title=file_path.stem,
            section_header=section_header,
            embedding_model=settings.embedding.model_name,
            embedding_model_version=settings.embedding.model_version,
        )

    def _parse_structured_description(self, description: str) -> dict[str, str]:
        sections = {}
        preamble = []
        current_header = None
        current_lines = []

        def flush():
            if current_header is None:
                return
            body = "\n".join(current_lines).strip()
            if not body:
                return
            if current_header in sections:
                sections[current_header] = f"{sections[current_header]}\n\n{body}"
            else:
                sections[current_header] = body

        for line in description.splitlines():
            header, inline_content = self._parse_header_line(line)
            if header is not None:
                flush()
                current_header = header
                current_lines = [inline_content] if inline_content else []
                continue

            if current_header is None:
                if line.strip():
                    preamble.append(line.strip())
            else:
                current_lines.append(line)

        flush()

        if preamble and "OVERVIEW" not in sections:
            sections["OVERVIEW"] = "\n".join(preamble)

        return sections

    def _parse_header_line(self, line: str) -> tuple[Optional[str], str]:
        candidate = line.strip()
        if not candidate:
            return None, ""

        # Accept markdown bullets/headings and bold formatting.
        candidate = re.sub(r"^[-*]\s+", "", candidate)
        candidate = re.sub(r"^#+\s*", "", candidate)
        candidate = candidate.replace("**", "").strip()

        match = re.match(r"^([A-Za-z][A-Za-z0-9 _/\-]{1,80})\s*[:\-]\s*(.*)$", candidate)
        if not match:
            return None, ""

        header_token = _normalize_header_key(match.group(1).replace("_", " ").replace("-", " "))
        header = HEADER_LOOKUP.get(header_token)
        if not header:
            return None, ""

        return header, match.group(2).strip()

    def _normalize_description(self, description: str) -> str:
        # Normalize line endings and remove accidental NULs from model output.
        text = description.replace("\r\n", "\n").replace("\r", "\n")
        return text.replace("\x00", "").strip()

    def _content_to_text(self, content) -> str:
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    text = item.get("text")
                    if text:
                        parts.append(text)
                else:
                    text = getattr(item, "text", None)
                    if text:
                        parts.append(text)
            return "\n".join(part.strip() for part in parts if part).strip()
        return str(content).strip()

    def _responses_output_to_text(self, response) -> str:
        """Extract plain text from OpenAI Responses API payloads."""
        output_text = getattr(response, "output_text", None)
        if isinstance(output_text, str) and output_text.strip():
            return output_text.strip()

        parts = []
        output = getattr(response, "output", None) or []
        for item in output:
            contents = getattr(item, "content", None)
            if contents is None and isinstance(item, dict):
                contents = item.get("content", [])
            for content in contents or []:
                if isinstance(content, dict):
                    text = content.get("text")
                else:
                    text = getattr(content, "text", None)
                if text:
                    parts.append(str(text).strip())

        return "\n".join(p for p in parts if p).strip()

    def _format_openai_error(self, error: Exception) -> str:
        message = str(error).strip()
        status_code = getattr(error, "status_code", None)
        body = getattr(error, "body", None)
        if body is None:
            response = getattr(error, "response", None)
            body = getattr(response, "text", None) if response is not None else None

        details = []
        if status_code is not None:
            details.append(f"status={status_code}")
        if body is not None:
            body_str = str(body).strip()
            if body_str:
                details.append(f"body={body_str[:600]}")
        if message:
            details.append(f"message={message}")
        details.append(f"type={type(error).__name__}")
        args_text = repr(getattr(error, "args", ()))
        if args_text and args_text != "()":
            details.append(f"args={args_text[:600]}")

        return " | ".join(details) if details else repr(error)

    def _encode_image(self, file_path: Path) -> str:
        """Base64-encode image for API transmission."""
        with open(file_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    def _get_media_type(self, file_path: Path) -> str:
        ext_map = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
            ".gif": "image/gif",
            ".bmp": "image/bmp",
        }
        return ext_map.get(file_path.suffix.lower(), "image/png")

    def ingest_directory(self, directory: str | Path, repo_name: str = "", commit_hash: str = "") -> Iterator[Chunk]:
        """Ingest all supported images from a directory."""
        directory = Path(directory)
        for file_path in sorted(directory.rglob("*")):
            if file_path.is_file() and file_path.suffix.lower() in self.cfg.supported_formats:
                yield from self.ingest_file(file_path, repo_name, commit_hash)


class LocalVLMClient:
    """
    Uses a local vision-language model (Qwen2-VL or similar) via HuggingFace.
    """

    def __init__(self, model_name: str = "Qwen/Qwen2-VL-7B-Instruct"):
        self.model_name = model_name
        self._model = None
        self._processor = None

    def _load(self):
        if self._model is not None:
            return
        try:
            from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
            import torch

            logger.info(f"Loading local VLM: {self.model_name} (this may take a minute)")
            self._processor = AutoProcessor.from_pretrained(self.model_name)
            self._model = Qwen2VLForConditionalGeneration.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16,
                device_map="auto",
            )
        except ImportError:
            raise ImportError("transformers not installed. Run: pip install transformers accelerate")

    def describe(self, file_path: Path, prompt: str) -> Optional[str]:
        self._load()
        try:
            from PIL import Image
            import torch

            image = Image.open(file_path).convert("RGB")
            messages = [
                {"role": "user", "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ]}
            ]
            text_input = self._processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self._processor(
                text=[text_input],
                images=[image],
                return_tensors="pt",
            ).to(self._model.device)

            with torch.no_grad():
                output_ids = self._model.generate(**inputs, max_new_tokens=1024)
            output_text = self._processor.batch_decode(
                output_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True
            )
            return output_text[0].strip()
        except Exception as e:
            logger.error(f"Local VLM inference failed: {e}")
            return None
