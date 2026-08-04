"""Run direct local inference against the code_styler adapter checkpoint."""
from __future__ import annotations

import argparse
import difflib
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from adapters.local_llm import LocalAdapterLLM
from configs import settings

DEFAULT_CHECKPOINT = PROJECT_ROOT / "artifacts" / "adapters" / "code" / "code_styler"
DEFAULT_SYSTEM = "You are a senior engineer. Improve style/readability without changing logic. Output only cleaned code."


def _render_diff(path: Path, original: str, updated: str) -> str:
    return "".join(
        difflib.unified_diff(
            original.splitlines(),
            updated.splitlines(),
            fromfile=f"{path} (original)",
            tofile=f"{path} (final)",
            lineterm="",
        )
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run local inference against the code_styler adapter checkpoint.")
    parser.add_argument(
        "--checkpoint",
        default=str(DEFAULT_CHECKPOINT),
        help="Path to the code_styler adapter checkpoint directory",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prompt", help="User prompt to send to the model")
    mode.add_argument("--file", help="Path to a code file to style/fix directly")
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
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write the rewritten file back to disk when using --file",
    )
    parser.add_argument(
        "--show-diff",
        action="store_true",
        help="Print a unified diff when using --file",
    )
    parser.add_argument(
        "--print-final-code",
        action="store_true",
        help="Print the full rewritten file contents in file mode",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    print(f"Loading adapter 'code_styler' from {args.checkpoint}", flush=True)
    llm = LocalAdapterLLM(config_path=args.training_config)

    original = None
    target_file = None
    if args.file:
        target_file = Path(args.file).expanduser().resolve()
        if not target_file.exists():
            raise FileNotFoundError(f"Target file not found: {target_file}")
        if not target_file.is_file():
            raise ValueError(f"Target path is not a file: {target_file}")
        original = target_file.read_text(encoding="utf-8")
        prompt = original
    else:
        prompt = args.prompt

    messages = [
        {"role": "system", "content": args.system},
        {"role": "user", "content": prompt},
    ]
    print(f"Starting generation with max_new_tokens={args.max_new_tokens}", flush=True)
    started_at = time.perf_counter()
    output = llm.generate(
        messages,
        adapter_name="code_styler",
        adapter_path=Path(args.checkpoint),
        max_new_tokens=args.max_new_tokens,
    )
    print(f"Generation finished in {time.perf_counter() - started_at:.2f}s", flush=True)

    if target_file is not None:
        if args.apply:
            target_file.write_text(output, encoding="utf-8")
        print(f"Applied to file: {'yes' if args.apply else 'no'}")
        if args.show_diff and original is not None:
            diff = _render_diff(target_file, original, output)
            print(" +" "=" * 60)
            print("FINAL DIFF:")
            print(diff or "(no changes)")
        if args.print_final_code:
            print("" + "=" * 60)
            print("FINAL FILE CONTENT:")
            print(output)
        if not args.apply:
            print("Preview only. Re-run with --apply to update the file on disk.")
    else:
        print(output)


if __name__ == "__main__":
    main()