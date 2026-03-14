"""
One-shot diagram training-data builder.

Steps:
1. Ingest diagram images into image_chunks.
2. Export structured diagram JSONL files into training_data/diagram.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import settings
from utils.logger import get_logger
from ingest_images import ingest_images
from build_diagram_training_jsonl import (
    build_all_examples,
    load_diagram_sources,
    validate_jsonl_outputs,
    write_outputs,
)

logger = get_logger(__name__)


def export_diagram_jsonl(*, diagram_dir: Path, output_dir: Path, candidates_output: Path) -> dict:
    logger.info("Loading structured diagram chunks from Qdrant...")
    diagrams = load_diagram_sources(diagram_dir=diagram_dir)
    if not diagrams:
        raise SystemExit(
            "No diagram chunks were found after ingestion. image_chunks is still empty for this diagram directory."
        )

    examples_by_adapter = build_all_examples(diagrams)
    candidates_output.parent.mkdir(parents=True, exist_ok=True)
    candidate_payload = {
        "diagram_dir": str(diagram_dir),
        "diagram_count": len(diagrams),
        "counts": {adapter: len(rows) for adapter, rows in examples_by_adapter.items()},
        "diagrams": [
            {
                "diagram_file": diagram.image_path,
                "diagram_title": diagram.title,
                "diagram_type": diagram.diagram_type,
                "available_sections": sorted(key for key, value in diagram.sections.items() if value),
            }
            for diagram in diagrams
        ],
    }
    candidates_output.write_text(json.dumps(candidate_payload, indent=2, ensure_ascii=True), encoding="utf-8")

    summary = write_outputs(output_dir=output_dir, examples_by_adapter=examples_by_adapter)
    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "diagram_dir": str(diagram_dir),
                "diagram_count": len(diagrams),
                "written_counts": summary,
            },
            indent=2,
            ensure_ascii=True,
        ),
        encoding="utf-8",
    )

    validation_path = output_dir / "validation_report.json"
    validation_path.write_text(
        json.dumps(validate_jsonl_outputs(output_dir), indent=2, ensure_ascii=True),
        encoding="utf-8",
    )
    return {
        "diagram_count": len(diagrams),
        "summary_path": str(summary_path),
        "validation_path": str(validation_path),
        "candidates_path": str(candidates_output),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare diagram training JSONL in one run.")
    parser.add_argument("--diagram-dir", default=str(settings.RAW_DIAGRAM_DIR), help="Directory containing diagram images")
    parser.add_argument("--output-dir", default="training_data/diagram", help="Directory for diagram JSONL outputs")
    parser.add_argument("--candidates-output", default="notes/diagram_candidates.json", help="Intermediate candidates JSON file")
    parser.add_argument("--repo-name", default="local-diagram-corpus", help="Metadata repo/source name")
    parser.add_argument("--api-key", default="", help="Optional OpenAI API key. If omitted, the script prompts in the terminal.")
    parser.add_argument("--no-prompt", action="store_true", help="Do not prompt for OPENAI_API_KEY if it is missing")
    parser.add_argument("--recreate", action="store_true", help="Drop and recreate collections before ingestion")
    parser.add_argument("--no-replace", action="store_true", help="Do not delete existing vectors for the same source file")
    args = parser.parse_args()

    diagram_dir = Path(args.diagram_dir).resolve()
    output_dir = Path(args.output_dir)
    candidates_output = Path(args.candidates_output)

    logger.info("Step 1/2: Ingesting diagrams into image_chunks...")
    ingest_summary = ingest_images(
        diagram_dir=diagram_dir,
        repo_name=args.repo_name,
        recreate=args.recreate,
        no_replace=args.no_replace,
        api_key=args.api_key,
        prompt_if_missing=not args.no_prompt,
    )

    logger.info("Step 2/2: Exporting diagram training JSONL...")
    export_summary = export_diagram_jsonl(
        diagram_dir=diagram_dir,
        output_dir=output_dir,
        candidates_output=candidates_output,
    )

    print("")
    print("Diagram training data preparation complete.")
    print(f"  Diagram directory: {diagram_dir}")
    print(f"  Chunks generated:  {ingest_summary['generated_chunks']}")
    print(f"  Stored vectors:    {ingest_summary['vectors_count']}")
    print(f"  Diagram count:     {export_summary['diagram_count']}")
    print(f"  Candidates file:   {export_summary['candidates_path']}")
    print(f"  Summary file:      {export_summary['summary_path']}")
    print(f"  Validation file:   {export_summary['validation_path']}")


if __name__ == "__main__":
    main()
