"""
scripts/export_training.py

Export JSONL training datasets from the indexed RAG data.
These JSONL files are then used for QLoRA fine-tuning.

Usage:
    # Export one adapter
    python scripts/export_training.py --adapter bugfixer

    # Export all adapters
    python scripts/export_training.py --all

    # With custom output dir
    python scripts/export_training.py --all --output-dir /data/training/
"""
import sys
import argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from adapters.jsonl_builder import JSONLBuilder
from configs import settings
from utils.logger import get_logger

logger = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Export JSONL training data")
    parser.add_argument("--adapter", choices=settings.router.adapter_names, help="Export one adapter type")
    parser.add_argument("--all", action="store_true", help="Export all adapter types")
    parser.add_argument("--output-dir", default=str(settings.TRAINING_DIR), help="Output directory")
    parser.add_argument("--max-examples", type=int, default=50_000, help="Max examples per adapter")
    args = parser.parse_args()

    if not args.adapter and not args.all:
        print("Specify --adapter <name> or --all")
        parser.print_help()
        sys.exit(1)

    builder = JSONLBuilder()
    output_dir = Path(args.output_dir)

    if args.all:
        print(f"\nExporting JSONL for all {len(settings.router.adapter_names)} adapters → {output_dir}")
        builder.export_all(output_dir)
    else:
        out_path = output_dir / f"{args.adapter}.jsonl"
        print(f"\nExporting JSONL for adapter: {args.adapter} → {out_path}")
        count = builder.export(args.adapter, out_path, max_examples=args.max_examples)
        print(f"Done: {count} examples exported")

    print("\n✅ JSONL files ready for QLoRA training.")
    print("   Next: Run QLoRA fine-tuning with HuggingFace PEFT:")
    print("   python -m peft train --config configs/qlora_config.yaml")


if __name__ == "__main__":
    main()
