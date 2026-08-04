"""Train all configured code adapters sequentially."""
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
    parser = argparse.ArgumentParser(description="Train all configured code adapters with LoRA fine-tuning.")
    parser.add_argument("--config", default=str(settings.local_generation.config_path), help="Path to fine-tuning config")
    parser.add_argument("--adapters", nargs="*", help="Optional explicit adapter subset")
    parser.add_argument("--dry-run", action="store_true", help="Validate config and datasets without loading models")
    parser.add_argument("--merge-after-training", action="store_true", help="Merge each trained adapter into a standalone model")
    parser.add_argument("--continue-on-error", action="store_true", help="Keep training the remaining adapters if one fails")
    args = parser.parse_args()

    trainer = CodeAdapterFineTuner(args.config)
    requested = args.adapters or settings.training.code_adapter_names
    available = set(trainer.available_adapters())
    adapters = [name for name in requested if name in available]

    if not adapters:
        raise SystemExit("No matching adapters were found in the fine-tuning config.")

    summaries = []
    for adapter_name in adapters:
        try:
            summary = trainer.run(
                adapter_name,
                dry_run=args.dry_run,
                merge_after_training=args.merge_after_training,
            )
            summaries.append(summary)
            print(f"Completed: {adapter_name}")
        except Exception as exc:
            error_row = {"adapter_name": adapter_name, "error": str(exc)}
            summaries.append(error_row)
            print(json.dumps(error_row, indent=2, ensure_ascii=True))
            if not args.continue_on_error:
                raise

    print(json.dumps(summaries, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
