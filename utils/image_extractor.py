"""
utils/image_extractor.py

Extract embedded images from docs into data/raw/images/extracted so they can be
described by the ImageIngestor and indexed.
"""
from pathlib import Path
import shutil
from typing import List
from utils.logger import get_logger

logger = get_logger(__name__)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def extract_from_markdown(md_path: Path, images_out: Path) -> List[Path]:
    """
    Copy linked images referenced in markdown to images_out.
    Returns list of copied file paths.
    """
    import re

    text = md_path.read_text(encoding="utf-8", errors="replace")
    pattern = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
    copied = []
    for match in pattern.findall(text):
        rel = match.split()[0].strip()
        candidate = (md_path.parent / rel).resolve() if not Path(rel).is_absolute() else Path(rel)
        if candidate.exists():
            dest = images_out / f"{md_path.stem}_{len(copied)+1}{candidate.suffix}"
            try:
                shutil.copy2(candidate, dest)
                copied.append(dest)
            except Exception as e:
                logger.warning(f"Could not copy image {candidate} from {md_path}: {e}")
        else:
            logger.debug(f"Markdown image missing: {rel} (from {md_path})")
    return copied


def extract_from_docx(docx_path: Path, images_out: Path) -> List[Path]:
    """
    Save embedded images from a .docx file.
    """
    try:
        import docx
    except ImportError:
        logger.warning("python-docx not installed; cannot extract images from docx")
        return []

    copied = []
    try:
        doc = docx.Document(str(docx_path))
        for rel in doc.part.rels.values():
            if "image" not in rel.reltype:
                continue
            img_part = rel.target_part
            ext = Path(img_part.partname).suffix or ".png"
            dest = images_out / f"{docx_path.stem}_{len(copied)+1}{ext}"
            with open(dest, "wb") as f:
                f.write(img_part.blob)
            copied.append(dest)
    except Exception as e:
        logger.warning(f"Docx image extraction failed for {docx_path}: {e}")
    return copied


def extract_from_pdf(pdf_path: Path, images_out: Path) -> List[Path]:
    """
    Optional PDF image extraction using PyMuPDF (fitz) if available.
    Falls back gracefully when dependency is missing.
    """
    copied = []
    try:
        import fitz  # PyMuPDF
    except ImportError:
        logger.info("PyMuPDF not installed; skipping PDF image extraction.")
        return copied

    try:
        doc = fitz.open(pdf_path)
        for page_index in range(len(doc)):
            for img_index, img in enumerate(doc.get_page_images(page_index)):
                xref = img[0]
                base = f"{pdf_path.stem}_p{page_index+1}_{img_index+1}"
                pix = fitz.Pixmap(doc, xref)
                ext = ".png" if pix.alpha else ".jpg"
                dest = images_out / f"{base}{ext}"
                pix.save(dest)
                copied.append(dest)
    except Exception as e:
        logger.warning(f"PDF image extraction failed for {pdf_path}: {e}")
    return copied

