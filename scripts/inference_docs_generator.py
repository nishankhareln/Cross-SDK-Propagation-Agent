"""Run direct local inference against the docs_generator adapter checkpoint."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from adapters.local_llm import LocalAdapterLLM
from configs import settings

DEFAULT_CHECKPOINT = PROJECT_ROOT / "artifacts" / "adapters" / "code" / "docs_generator" / "checkpoint-660"
DEFAULT_SYSTEM = (
    "You are a technical writer and software engineer. "
    "You are given a function or class with no documentation. "
    "Write a clear, accurate docstring following the project's style."
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run local inference against the docs_generator adapter checkpoint.")
    parser.add_argument(
        "--checkpoint",
        default=str(DEFAULT_CHECKPOINT),
        help="Path to the docs_generator adapter checkpoint directory",
    )
    parser.add_argument("--prompt", required=True, help="User prompt to send to the model")
    parser.add_argument(
        "--system",
        default=DEFAULT_SYSTEM,
        help="Optional system instruction used to frame generation",
    )
    parser.add_argument(
        "--training-config",
        default=str(settings.local_generation.config_path),
        help="Fine-tuning config used to resolve the base model and generation settings",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=settings.local_generation.max_new_tokens,
        help="Maximum number of generation tokens",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    print(f"Loading adapter 'docs_generator' from {args.checkpoint}", flush=True)
    llm = LocalAdapterLLM(config_path=args.training_config)
    messages = [
        {"role": "system", "content": args.system},
        {"role": "user", "content": args.prompt},
    ]
    print(f"Starting generation with max_new_tokens={args.max_new_tokens}", flush=True)
    started_at = time.perf_counter()
    output = llm.generate(
        messages,
        adapter_name="docs_generator",
        adapter_path=args.checkpoint,
        max_new_tokens=args.max_new_tokens,
    )
    print(f"Generation finished in {time.perf_counter() - started_at:.2f}s", flush=True)
    print(output)


if __name__ == "__main__":
    main()
