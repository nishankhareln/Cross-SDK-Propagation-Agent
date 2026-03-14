"""
Python-first image ingestion entry point.

Uses the project diagram folder as the source of truth and writes image chunks
into the local Qdrant `image_chunks` collection.
"""
from __future__ import annotations

import argparse
import getpass
import os
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import settings
from ingestors.image_ingestor import ImageIngestor
from utils.logger import get_logger
from utils.secrets_scanner import SecretsScanner
from vectordb.client import get_db_client
from vectordb.indexer import Indexer

logger = get_logger(__name__)


def _normalize_api_key(value: str) -> str:
    cleaned = re.sub(r"[\x00-\x1F\x7F]", "", value or "")
    cleaned = cleaned.strip().strip('"').strip("'")
    if cleaned.lower() in {"none", "null"}:
        return ""
    return cleaned


def resolve_openai_api_key(api_key: str = "", prompt_if_missing: bool = True) -> str:
    resolved = _normalize_api_key(api_key or settings.vlm.openai_api_key or os.getenv("OPENAI_API_KEY", ""))
    if not resolved and settings.vlm.provider == "openai" and prompt_if_missing:
        try:
            resolved = _normalize_api_key(getpass.getpass("Enter OPENAI_API_KEY: "))
        except Exception:
            try:
                resolved = _normalize_api_key(input("Enter OPENAI_API_KEY: "))
            except EOFError as exc:
                raise SystemExit("OpenAI API key input was not available in this terminal.") from exc
    if settings.vlm.provider == "openai" and not resolved:
        raise SystemExit(
            "OpenAI API key not found. Set OPENAI_API_KEY/.env or enter it when prompted."
        )
    if resolved:
        os.environ["OPENAI_API_KEY"] = resolved
        settings.vlm.openai_api_key = resolved
    return resolved


def ingest_images(
    *,
    diagram_dir: Path,
    repo_name: str,
    recreate: bool,
    no_replace: bool,
    api_key: str = "",
    prompt_if_missing: bool = True,
) -> dict:
    if not diagram_dir.exists():
        raise SystemExit(f"Diagram directory does not exist: {diagram_dir}")
    if not any(diagram_dir.iterdir()):
        raise SystemExit(f"Diagram directory is empty: {diagram_dir}")

    resolved_key = resolve_openai_api_key(api_key=api_key, prompt_if_missing=prompt_if_missing)

    db = get_db_client()
    if not db.health_check():
        raise SystemExit(
            "Cannot reach local Qdrant storage. Check project configuration and qdrant_storage path."
        )
    db.setup_all_collections(recreate=recreate)

    ingestor = ImageIngestor(api_key=resolved_key or None)
    indexer = Indexer()
    scanner = SecretsScanner()
    image_chunks = []
    seen_files: set[str] = set()

    logger.info(f"Reading diagrams from {diagram_dir}")
    for chunk in ingestor.ingest_directory(diagram_dir, repo_name=repo_name, commit_hash=""):
        if not no_replace and chunk.source_file not in seen_files:
            indexer.delete_file(chunk.source_file)
            seen_files.add(chunk.source_file)
        content = chunk.raw_content or chunk.text
        if scanner.is_clean(content, source=chunk.source_file):
            image_chunks.append(chunk)

    if not image_chunks:
        raise SystemExit(
            "No image chunks were produced. Check OPENAI_API_KEY, model access, and ingestion logs."
        )

    indexer.index_chunks(image_chunks)
    stats = db.get_collection_stats(settings.qdrant.images_collection)
    vectors_count = int(stats.get("vectors_count", 0) or 0)
    logger.info(f"Image chunks indexed: {vectors_count}")
    return {
        "diagram_dir": str(diagram_dir),
        "generated_chunks": len(image_chunks),
        "vectors_count": vectors_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest project diagrams into the image_chunks collection.")
    parser.add_argument("--diagram-dir", default=str(settings.RAW_DIAGRAM_DIR), help="Directory containing diagram images")
    parser.add_argument("--repo-name", default="local-diagram-corpus", help="Metadata repo/source name")
    parser.add_argument("--api-key", default="", help="Optional OpenAI API key. If omitted, the script prompts in the terminal.")
    parser.add_argument("--no-prompt", action="store_true", help="Do not prompt for OPENAI_API_KEY if it is missing")
    parser.add_argument("--recreate", action="store_true", help="Drop and recreate collections before ingestion")
    parser.add_argument("--no-replace", action="store_true", help="Do not delete existing vectors for the same source file")
    args = parser.parse_args()

    summary = ingest_images(
        diagram_dir=Path(args.diagram_dir).resolve(),
        repo_name=args.repo_name,
        recreate=args.recreate,
        no_replace=args.no_replace,
        api_key=args.api_key,
        prompt_if_missing=not args.no_prompt,
    )
    print("")
    print("Image ingestion complete.")
    print(f"  Diagram directory: {summary['diagram_dir']}")
    print(f"  Chunks generated:  {summary['generated_chunks']}")
    print(f"  Stored vectors:    {summary['vectors_count']}")


if __name__ == "__main__":
    main()
