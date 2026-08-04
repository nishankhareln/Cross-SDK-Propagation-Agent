"""Train one code adapter from the repo's fine-tuning config."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import settings
from training.finetuner import CodeAdapterFineTuner


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one code adapter with LoRA fine-tuning.")
    parser.add_argument("--config", default=str(settings.local_generation.config_path), help="Path to fine-tuning config")
    parser.add_argument("--adapter", help="Adapter name to train")
    parser.add_argument("--list-adapters", action="store_true", help="List adapters from the config and exit")
    parser.add_argument("--dry-run", action="store_true", help="Validate config and dataset without loading the model")
    parser.add_argument("--merge-after-training", action="store_true", help="Merge the trained adapter into a standalone model")
    parser.add_argument("--resume-from-checkpoint", help="Optional checkpoint directory to resume from")
    args = parser.parse_args()

    trainer = CodeAdapterFineTuner(args.config)

    if args.list_adapters:
        print("Available adapters:")
        for name in trainer.available_adapters():
            print(f"- {name}")
        return

    if not args.adapter:
        parser.error("--adapter is required unless --list-adapters is used")

    summary = trainer.run(
        args.adapter,
        dry_run=args.dry_run,
        resume_from_checkpoint=args.resume_from_checkpoint,
        merge_after_training=args.merge_after_training,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
