"""
ingestors/doc_ingestor.py

Text chunker for all document types:
  - Markdown files (.md)       → wiki pages, READMEs, SOPs
  - Plain text files (.txt)    → notes, logs
  - PDF files (.pdf)           → design docs, reports
  - Word documents (.docx)     → HLD/LLD docs, architecture docs

Chunking strategy:
  - Split on natural boundaries first: headings, paragraphs, sections
  - If a section is still too long, split on sentences with overlap
  - Never split mid-sentence
"""
import re
from pathlib import Path
from typing import Iterator
from core.models import Chunk, ChunkType
from configs import settings
from utils.logger import get_logger
from utils import image_extractor

logger = get_logger(__name__)


class DocIngestor:
    """
    Parses and chunks document files into Chunks for indexing.

    Usage:
        ingestor = DocIngestor()
        chunks = list(ingestor.ingest_file("docs/auth-service-design.md"))
        chunks = list(ingestor.ingest_directory("docs/"))
    """

    def __init__(self):
        self.cfg = settings.doc_chunk
        self.images_out_dir = image_extractor.ensure_dir(settings.RAW_IMAGES_DIR / "extracted")

    def ingest_file(self, file_path: str | Path, repo_name: str = "", commit_hash: str = "") -> Iterator[Chunk]:
        """Route to the correct parser based on file extension."""
        file_path = Path(file_path)
        ext = file_path.suffix.lower()

        if ext not in self.cfg.supported_formats:
            logger.debug(f"Skipping unsupported doc format: {file_path}")
            return

        logger.info(f"Ingesting doc: {file_path}")

        if ext == ".md":
            yield from self._ingest_markdown(file_path, repo_name, commit_hash)
        elif ext == ".txt" or ext == ".rst":
            yield from self._ingest_plaintext(file_path, repo_name, commit_hash)
        elif ext == ".pdf":
            yield from self._ingest_pdf(file_path, repo_name, commit_hash)
        elif ext == ".docx":
            yield from self._ingest_docx(file_path, repo_name, commit_hash)

    # ── Markdown ─────────────────────────────────────────────────────────────

    def _ingest_markdown(self, file_path: Path, repo_name: str, commit_hash: str) -> Iterator[Chunk]:
        """
        Split markdown by headers (## / ###).
        Each section becomes one chunk.
        Long sections are further split by paragraph.
        """
        try:
            text = file_path.read_text(encoding="utf-8", errors="replace")
        except Exception as e:
            logger.error(f"Cannot read {file_path}: {e}")
            return

        # Extract embedded images so diagrams are not lost
        image_extractor.extract_from_markdown(file_path, self.images_out_dir)

        # Extract document title (first # heading or filename)
        title_match = re.search(r'^#\s+(.+)', text, re.MULTILINE)
        doc_title = title_match.group(1).strip() if title_match else file_path.stem

        # Split on h2 and h3 headers
        sections = re.split(r'\n(?=#{1,3}\s)', text)

        for section in sections:
            if not section.strip():
                continue

            # Get the section header
            header_match = re.match(r'^(#{1,3})\s+(.+)', section)
            section_header = header_match.group(2).strip() if header_match else ""

            # Remove markdown syntax for cleaner embedding
            clean_text = self._clean_markdown(section)

            # If section is short enough, emit as one chunk
            if self._token_estimate(clean_text) <= self.cfg.chunk_size:
                if clean_text.strip():
                    yield self._make_doc_chunk(
                        text=clean_text,
                        raw_content=section,
                        source_file=str(file_path),
                        repo_name=repo_name,
                        commit_hash=commit_hash,
                        doc_title=doc_title,
                        section_header=section_header,
                    )
            else:
                # Split long section into paragraph chunks with overlap
                yield from self._split_into_chunks(
                    text=clean_text,
                    raw_content=section,
                    source_file=str(file_path),
                    repo_name=repo_name,
                    commit_hash=commit_hash,
                    doc_title=doc_title,
                    section_header=section_header,
                )

    # ── Plain text ────────────────────────────────────────────────────────────

    def _ingest_plaintext(self, file_path: Path, repo_name: str, commit_hash: str) -> Iterator[Chunk]:
        try:
            text = file_path.read_text(encoding="utf-8", errors="replace")
        except Exception as e:
            logger.error(f"Cannot read {file_path}: {e}")
            return

        yield from self._split_into_chunks(
            text=text,
            raw_content=text,
            source_file=str(file_path),
            repo_name=repo_name,
            commit_hash=commit_hash,
            doc_title=file_path.stem,
        )

    # ── PDF ───────────────────────────────────────────────────────────────────

    def _ingest_pdf(self, file_path: Path, repo_name: str, commit_hash: str) -> Iterator[Chunk]:
        """
        Extract text from PDF using pypdf.
        Each page is treated as a section; long pages are further split.
        """
        try:
            import pypdf
        except ImportError:
            logger.error("pypdf not installed. Run: pip install pypdf")
            return

        try:
            reader = pypdf.PdfReader(str(file_path))
        except Exception as e:
            logger.error(f"Cannot read PDF {file_path}: {e}")
            return

        # Extract images if PyMuPDF available
        image_extractor.extract_from_pdf(file_path, self.images_out_dir)

        doc_title = file_path.stem

        for page_num, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception:
                text = ""

            if not text.strip():
                continue

            yield from self._split_into_chunks(
                text=text,
                raw_content=text,
                source_file=str(file_path),
                repo_name=repo_name,
                commit_hash=commit_hash,
                doc_title=doc_title,
                page_number=page_num,
            )

    # ── Word (.docx) ──────────────────────────────────────────────────────────

    def _ingest_docx(self, file_path: Path, repo_name: str, commit_hash: str) -> Iterator[Chunk]:
        """
        Extract text from .docx using python-docx.
        Sections are split by heading paragraphs.
        """
        try:
            import docx
        except ImportError:
            logger.error("python-docx not installed. Run: pip install python-docx")
            return

        try:
            doc = docx.Document(str(file_path))
        except Exception as e:
            logger.error(f"Cannot open .docx {file_path}: {e}")
            return

        image_extractor.extract_from_docx(file_path, self.images_out_dir)

        doc_title = file_path.stem
        current_section_header = ""
        current_section_text = []

        for para in doc.paragraphs:
            if para.style.name.startswith("Heading"):
                # Emit the previous section before starting a new one
                if current_section_text:
                    text = "\n".join(current_section_text)
                    yield from self._split_into_chunks(
                        text=text,
                        raw_content=text,
                        source_file=str(file_path),
                        repo_name=repo_name,
                        commit_hash=commit_hash,
                        doc_title=doc_title,
                        section_header=current_section_header,
                    )
                    current_section_text = []
                current_section_header = para.text.strip()
            else:
                if para.text.strip():
                    current_section_text.append(para.text.strip())

        # Don't forget the last section
        if current_section_text:
            text = "\n".join(current_section_text)
            yield from self._split_into_chunks(
                text=text,
                raw_content=text,
                source_file=str(file_path),
                repo_name=repo_name,
                commit_hash=commit_hash,
                doc_title=doc_title,
                section_header=current_section_header,
            )

    # ── Chunk splitting helpers ───────────────────────────────────────────────

    def _split_into_chunks(self, text: str, raw_content: str,
                            source_file: str, repo_name: str,
                            commit_hash: str = "",
                            doc_title: str = "", section_header: str = "",
                            page_number: int = None) -> Iterator[Chunk]:
        """
        Split text into overlapping chunks of cfg.chunk_size tokens.
        Splits on sentence boundaries where possible.
        """
        sentences = self._split_sentences(text)
        if not sentences:
            return

        current_chunk: list[str] = []
        current_tokens = 0

        for sentence in sentences:
            sentence_tokens = self._token_estimate(sentence)

            if current_tokens + sentence_tokens > self.cfg.chunk_size and current_chunk:
                # Emit current chunk
                chunk_text = " ".join(current_chunk)
                if chunk_text.strip():
                    yield self._make_doc_chunk(
                        text=chunk_text,
                        raw_content=raw_content,
                        source_file=source_file,
                        repo_name=repo_name,
                        commit_hash=commit_hash,
                        doc_title=doc_title,
                        section_header=section_header,
                        page_number=page_number,
                    )
                # Keep last N tokens as overlap
                overlap_sentences = []
                overlap_tokens = 0
                for s in reversed(current_chunk):
                    if overlap_tokens + self._token_estimate(s) <= self.cfg.chunk_overlap:
                        overlap_sentences.insert(0, s)
                        overlap_tokens += self._token_estimate(s)
                    else:
                        break
                current_chunk = overlap_sentences
                current_tokens = overlap_tokens

            current_chunk.append(sentence)
            current_tokens += sentence_tokens

        # Emit final chunk
        if current_chunk:
            chunk_text = " ".join(current_chunk)
            if chunk_text.strip():
                yield self._make_doc_chunk(
                    text=chunk_text,
                    raw_content=raw_content,
                    source_file=source_file,
                    repo_name=repo_name,
                    commit_hash=commit_hash,
                    doc_title=doc_title,
                    section_header=section_header,
                    page_number=page_number,
                )

    def _make_doc_chunk(self, text: str, raw_content: str,
                         source_file: str, repo_name: str,
                         commit_hash: str = "",
                         doc_title: str = "", section_header: str = "",
                         page_number: int = None) -> Chunk:
        """Build a Chunk with enriched text for better search."""
        doc_category = self._classify_doc_category(Path(source_file))
        # Prepend metadata to the text so it shows up in both BM25 and dense search
        label = "SOP" if doc_category == "sop" else "DOCUMENT"
        header = f"[{label}] {doc_title}"
        if section_header:
            header += f" | Section: {section_header}"
        enriched = f"{header}\n{text}"

        return Chunk(
            chunk_type=ChunkType.SOP_SECTION if doc_category == "sop" else ChunkType.DOC_SECTION,
            text=enriched,
            raw_content=raw_content,
            source_file=source_file,
            source_repo=repo_name,
            commit_hash=commit_hash,
            doc_title=doc_title,
            section_header=section_header,
            page_number=page_number,
            doc_category=doc_category,
            embedding_model=settings.embedding.model_name,
            embedding_model_version=settings.embedding.model_version,
        )

    def _classify_doc_category(self, file_path: Path) -> str:
        """
        Route operational guides, workflows, and testing/setup runbooks into SOP chunks.
        Everything else remains a general documentation chunk.
        """
        normalized = str(file_path).replace("\\", "/").lower()
        keywords = settings.doc_chunk.sop_path_keywords
        if any(keyword in normalized for keyword in keywords):
            return "sop"
        return "doc"

    def _split_sentences(self, text: str) -> list[str]:
        """Split text into sentences. Simple rule-based splitter."""
        # Split on sentence-ending punctuation followed by space and capital
        sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
        # Further split on double newlines (paragraph breaks)
        result = []
        for s in sentences:
            parts = re.split(r'\n\n+', s)
            result.extend(p.strip() for p in parts if p.strip())
        return result

    def _clean_markdown(self, text: str) -> str:
        """Remove markdown syntax for cleaner embedding."""
        # Remove code blocks (keep the code but remove fences)
        text = re.sub(r'```[\w]*\n', '', text)
        text = re.sub(r'```', '', text)
        # Remove inline code backticks (keep the text)
        text = re.sub(r'`([^`]+)`', r'\1', text)
        # Remove bold/italic
        text = re.sub(r'\*{1,3}([^*]+)\*{1,3}', r'\1', text)
        # Remove links but keep link text
        text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)
        # Remove images
        text = re.sub(r'!\[[^\]]*\]\([^\)]+\)', '', text)
        # Remove HTML tags
        text = re.sub(r'<[^>]+>', '', text)
        # Normalize whitespace
        text = re.sub(r'\n{3,}', '\n\n', text)
        return text.strip()

    def _token_estimate(self, text: str) -> int:
        """Rough token count: ~4 characters per token."""
        return len(text) // 4

    def ingest_directory(self, directory: str | Path, repo_name: str = "", commit_hash: str = "") -> Iterator[Chunk]:
        """Ingest all documents from a directory recursively."""
        directory = Path(directory)
        for file_path in sorted(directory.rglob("*")):
            if file_path.is_file():
                ext = file_path.suffix.lower()
                if ext in self.cfg.supported_formats:
                    yield from self.ingest_file(file_path, repo_name, commit_hash)
