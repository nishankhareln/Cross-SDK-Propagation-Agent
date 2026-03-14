"""
scripts/ingest_all.py

One-shot ingestion script.
Run this to index everything in data/raw/ into the vector DB.

Usage:
    python scripts/ingest_all.py
    python scripts/ingest_all.py --code-dir /path/to/repo --docs-dir /path/to/docs
    python scripts/ingest_all.py --docs-dir data/raw/docs --sops-dir data/raw/sops
    python scripts/ingest_all.py --localstack-dir localstack --ingest-localstack-docs
    python scripts/ingest_all.py --skip-images   # Skip VLM image processing
    python scripts/ingest_all.py --recreate      # Drop and recreate all collections
"""
import sys
import argparse
import subprocess
from pathlib import Path

# Make sure the package root is on the Python path
sys.path.insert(0, str(Path(__file__).parent.parent))

from vectordb.client import get_db_client
from vectordb.indexer import Indexer
from ingestors.code_ingestor import CodeIngestor
from ingestors.doc_ingestor import DocIngestor
from ingestors.image_ingestor import ImageIngestor
from utils.secrets_scanner import SecretsScanner
from configs import settings
from utils.logger import get_logger

logger = get_logger(__name__)


def discover_localstack_doc_dirs(localstack_dir: Path) -> list[Path]:
    """
    Return curated LocalStack documentation roots.

    We prefer the main docs tree here so ingestion stays focused on higher-signal
    product and engineering documentation instead of every incidental README.
    """
    candidates = [localstack_dir / "docs"]
    return [path for path in candidates if path.exists() and path.is_dir()]


def discover_localstack_root_doc_files(localstack_dir: Path, supported_formats: set[str]) -> list[Path]:
    """Collect root-level README/SOP/design files from the LocalStack repo."""
    doc_files: list[Path] = []
    for path in sorted(localstack_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in supported_formats:
            doc_files.append(path)
    return doc_files


def main():
    parser = argparse.ArgumentParser(description="Ingest all data into the RAG vector DB")
    parser.add_argument("--code-dir",    default=str(settings.RAW_CODE_DIR),   help="Directory with source code")
    parser.add_argument("--docs-dir",    default=str(settings.RAW_DOCS_DIR),   help="Directory with documents")
    parser.add_argument("--sops-dir",    default=str(settings.RAW_SOPS_DIR),   help="Directory with SOP/runbook documents")
    parser.add_argument(
        "--extra-docs-dir",
        action="append",
        default=[],
        help="Additional document directory to ingest. Repeat for multiple directories.",
    )
    parser.add_argument("--images-dir",  default=str(settings.RAW_IMAGES_DIR), help="Directory with images/diagrams")
    parser.add_argument("--diagram-dir", default=str(settings.RAW_DIAGRAM_DIR), help="Additional directory with generated diagrams")
    parser.add_argument("--repo-name",   default="team-repo",                  help="Name for this repository")
    parser.add_argument(
        "--localstack-dir",
        default="",
        help="Path to a LocalStack repo clone. Used to auto-discover docs and root doc files.",
    )
    parser.add_argument(
        "--ingest-localstack-docs",
        action="store_true",
        help="Ingest LocalStack docs/ plus root-level README/SOP/design files.",
    )
    parser.add_argument("--skip-images", action="store_true",                  help="Skip VLM image processing")
    parser.add_argument("--recreate",    action="store_true",                  help="Drop and recreate all collections")
    parser.add_argument("--no-replace",  action="store_true",                  help="Do NOT delete existing vectors before re-indexing")
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("Multimodal RAG Ingestion Pipeline")
    logger.info("=" * 60)

    # ── Step 1: Setup vector DB ───────────────────────────────────────────
    logger.info("\n[STEP 1] Setting up Vector DB collections...")
    db = get_db_client()
    if not db.health_check():
        logger.error(
            "Cannot reach Qdrant. Start it with:\n"
            "  docker run -p 6333:6333 qdrant/qdrant"
        )
        sys.exit(1)
    db.setup_all_collections(recreate=args.recreate)

    indexer = Indexer()
    scanner = SecretsScanner()
    total_chunks = 0

    def current_commit(cwd: Path) -> str:
        try:
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=cwd,
                capture_output=True,
                text=True,
                check=True,
            )
            return result.stdout.strip()
        except Exception:
            logger.info(f"No git commit hash found for {cwd}, leaving commit_hash empty")
            return ""

    commit_root = Path(args.code_dir)
    if args.localstack_dir:
        localstack_candidate = Path(args.localstack_dir)
        if localstack_candidate.exists():
            commit_root = localstack_candidate
    repo_commit = current_commit(commit_root)

    # ── Step 2: Ingest code ───────────────────────────────────────────────
    code_dir = Path(args.code_dir)
    if code_dir.exists() and any(code_dir.iterdir()):
        logger.info(f"\n[STEP 2] Ingesting code from {code_dir}...")
        code_ingestor = CodeIngestor()

        seen_files = set()

        def safe_code_chunks():
            for chunk in code_ingestor.ingest_directory(code_dir, repo_name=args.repo_name, commit_hash=repo_commit):
                # Dedup: wipe old vectors for this file once
                if not args.no_replace and chunk.source_file not in seen_files:
                    indexer.delete_file(chunk.source_file)
                    seen_files.add(chunk.source_file)
                if scanner.is_clean(chunk.raw_content, source=chunk.source_file):
                    yield chunk
                else:
                    logger.warning(f"Skipping chunk with secrets: {chunk.source_file}")

        indexer.index_stream(safe_code_chunks())
        stats = db.get_collection_stats(settings.qdrant.code_collection)
        logger.info(f"Code chunks indexed: {stats.get('vectors_count', 0)}")
    else:
        logger.info(f"[STEP 2] No code files found in {code_dir} — skipping")

    # ── Step 3: Ingest documents ──────────────────────────────────────────
    doc_ingestor = DocIngestor()
    doc_dirs: list[Path] = []
    seen_doc_dirs: set[Path] = set()
    localstack_root_doc_files: list[Path] = []

    def add_doc_dir(path: Path):
        resolved = path.resolve()
        if resolved in seen_doc_dirs:
            return
        if path.exists() and path.is_dir() and any(path.iterdir()):
            seen_doc_dirs.add(resolved)
            doc_dirs.append(path)

    add_doc_dir(Path(args.docs_dir))
    add_doc_dir(Path(args.sops_dir))
    for extra_docs_dir in args.extra_docs_dir:
        add_doc_dir(Path(extra_docs_dir))

    if args.ingest_localstack_docs and args.localstack_dir:
        localstack_dir = Path(args.localstack_dir)
        if not localstack_dir.exists():
            logger.warning(f"LocalStack directory not found: {localstack_dir}")
        else:
            for doc_dir in discover_localstack_doc_dirs(localstack_dir):
                add_doc_dir(doc_dir)
            localstack_root_doc_files = discover_localstack_root_doc_files(
                localstack_dir,
                supported_formats=set(settings.doc_chunk.supported_formats),
            )

    if doc_dirs or localstack_root_doc_files:
        logger.info("\n[STEP 3] Ingesting documents...")
        for doc_dir in doc_dirs:
            logger.info(f"  Document directory: {doc_dir}")
        for doc_file in localstack_root_doc_files:
            logger.info(f"  LocalStack root doc file: {doc_file}")

        seen_docs = set()

        def safe_doc_chunks():
            for doc_dir in doc_dirs:
                for chunk in doc_ingestor.ingest_directory(doc_dir, repo_name=args.repo_name, commit_hash=repo_commit):
                    if not args.no_replace and chunk.source_file not in seen_docs:
                        indexer.delete_file(chunk.source_file)
                        seen_docs.add(chunk.source_file)
                    if scanner.is_clean(chunk.raw_content or chunk.text, source=chunk.source_file):
                        yield chunk

            for doc_file in localstack_root_doc_files:
                for chunk in doc_ingestor.ingest_file(doc_file, repo_name=args.repo_name, commit_hash=repo_commit):
                    if not args.no_replace and chunk.source_file not in seen_docs:
                        indexer.delete_file(chunk.source_file)
                        seen_docs.add(chunk.source_file)
                    if scanner.is_clean(chunk.raw_content or chunk.text, source=chunk.source_file):
                        yield chunk

        indexer.index_stream(safe_doc_chunks())
        doc_stats = db.get_collection_stats(settings.qdrant.docs_collection)
        sop_stats = db.get_collection_stats(settings.qdrant.sops_collection)
        logger.info(f"Document chunks indexed: {doc_stats.get('vectors_count', 0)}")
        logger.info(f"SOP chunks indexed: {sop_stats.get('vectors_count', 0)}")
    else:
        logger.info("[STEP 3] No documents found in configured document sources - skipping")

    # ── Step 4: Ingest images ─────────────────────────────────────────────
    image_dirs = []
    seen_image_dirs = set()
    for candidate in [Path(args.images_dir), Path(args.diagram_dir)]:
        resolved = candidate.resolve()
        if resolved in seen_image_dirs:
            continue
        seen_image_dirs.add(resolved)
        if candidate.exists() and any(candidate.iterdir()):
            image_dirs.append(candidate)

    if not args.skip_images and image_dirs:
        logger.info(f"\n[STEP 4] Ingesting images/diagrams from {len(image_dirs)} directory(s)...")
        logger.info("  Note: Requires OPENAI_API_KEY env var for OpenAI vision image description")
        logger.info("  Set VLM provider to 'local' in configs/settings.py for offline option")

        image_ingestor = ImageIngestor()
        image_chunks = []
        seen_images = set()
        for image_dir in image_dirs:
            logger.info(f"  Reading diagram/image files from {image_dir}")
            for chunk in image_ingestor.ingest_directory(image_dir, repo_name=args.repo_name, commit_hash=repo_commit):
                if not args.no_replace and chunk.source_file not in seen_images:
                    indexer.delete_file(chunk.source_file)
                    seen_images.add(chunk.source_file)
                image_chunks.append(chunk)

        if image_chunks:
            indexer.index_chunks(image_chunks)
            stats = db.get_collection_stats(settings.qdrant.images_collection)
            logger.info(f"Image chunks indexed: {stats.get('vectors_count', 0)}")
    else:
        logger.info(f"[STEP 4] Skipping image ingestion")

    # ── Summary ───────────────────────────────────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("INGESTION COMPLETE — Summary")
    logger.info("=" * 60)
    for stats in db.get_all_stats():
        logger.info(f"  {stats['name']}: {stats.get('vectors_count', 0)} vectors")

    logger.info("\nNext steps:")
    logger.info("  1. Test retrieval:  python scripts/query.py 'your query here'")
    logger.info("  2. Export training: python scripts/export_training.py --adapter bugfixer")


if __name__ == "__main__":
    main()
