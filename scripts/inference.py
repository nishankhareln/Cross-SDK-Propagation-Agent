"""Run direct local inference or bug-fix a specific file with an adapter checkpoint."""
from __future__ import annotations

import argparse
import ast
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from adapters.fix_refactor_pipeline import DEFAULT_ISSUE, FixRefactorPipeline
from adapters.local_llm import LocalAdapterLLM
from configs import settings


def _clip_text(text: str, limit: int = 120) -> str:
    text = text.strip()
    return text if len(text) <= limit else f"{text[: limit - 3]}..."


def _format_change_sample(sample: dict[str, object]) -> str:
    kind = str(sample.get("kind") or "changed")
    old_line = sample.get("old_line")
    new_line = sample.get("new_line")
    before = _clip_text(str(sample.get("before") or ""))
    after = _clip_text(str(sample.get("after") or ""))
    if kind == "modified":
        return f"line {old_line}->{new_line}: {before!r} -> {after!r}"
    if kind == "added":
        return f"line {new_line}: added {after!r}"
    if kind == "removed":
        return f"line {old_line}: removed {before!r}"
    return f"line {old_line or new_line}: {before!r} -> {after!r}"


def _syntax_status(path: Path) -> tuple[bool, str | None]:
    if path.suffix.lower() != ".py":
        return True, None
    try:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except SyntaxError as exc:
        detail = exc.msg or "invalid syntax"
        if exc.lineno is not None:
            detail = f"{detail} at line {exc.lineno}"
        return False, detail
    return True, None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run raw local inference or apply the bugfixer checkpoint directly to a file."
    )
    parser.add_argument("--adapter", default="bugfixer", help="Adapter name, for example: bugfixer")
    parser.add_argument("--checkpoint", required=True, help="Path to the adapter checkpoint directory")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prompt", help="User prompt to send to the model")
    mode.add_argument("--file", help="Path to a buggy file to inspect and fix directly")
    parser.add_argument(
        "--system",
        default="You fix bugs in Python code.",
        help="Optional system instruction used to frame generation",
    )
    parser.add_argument(
        "--issue",
        default=DEFAULT_ISSUE,
        help="Developer request for file-fix mode; ignored for raw prompt mode",
    )
    parser.add_argument(
        "--training-config",
        default=str(settings.local_generation.config_path),
        help="Fine-tuning config used to resolve the base model and generation settings",
    )
    parser.add_argument(
        "--max-passes",
        type=int,
        default=1,
        help="Number of sequential bugfix passes to attempt (requires --apply)",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=settings.local_generation.max_new_tokens,
        help="Maximum number of generation tokens",
    )
    parser.add_argument(
        "--show-diff",
        action="store_true",
        help="Print the final diff in file-fix mode",
    )
    parser.add_argument(
        "--print-final-code",
        action="store_true",
        help="Print the full rewritten file contents in file-fix mode",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write the rewritten file back to disk in file-fix mode",
    )
    parser.add_argument(
        "--with-refactor",
        action="store_true",
        help="Run the optional refactor stage after bugfix in file-fix mode",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    checkpoint = Path(args.checkpoint).expanduser().resolve()

    if args.file:
        target_file = Path(args.file).expanduser().resolve()
        if not target_file.exists():
            raise FileNotFoundError(f"Target file not found: {target_file}")
        if not target_file.is_file():
            raise ValueError(f"Target path is not a file: {target_file}")

        print(f"Loading bugfixer checkpoint from {checkpoint}", flush=True)
        pipeline = FixRefactorPipeline(
            config_path=args.training_config,
            bugfix_adapter_path=checkpoint,
        )
        print(f"Running bugfix pipeline on {target_file}", flush=True)
        if args.max_passes < 1:
            raise ValueError("--max-passes must be >= 1")
        if args.max_passes > 1 and not args.apply:
            raise ValueError("--max-passes requires --apply so changes can be chained")
        issue_text = args.issue
        if args.max_passes > 1 and args.issue == DEFAULT_ISSUE:
            issue_text = (
                "Fix the single most severe syntax error if present; otherwise fix the single most likely "
                "correctness/runtime bug. Keep changes minimal and localized."
            )
        started_at = time.perf_counter()
        last_result = None
        try:
            for pass_idx in range(args.max_passes):
                if args.max_passes > 1:
                    print(f"\n--- Pass {pass_idx + 1}/{args.max_passes} ---", flush=True)
                apply_now = True if args.max_passes > 1 else args.apply
                result = pipeline.run_on_file(
                    target_file,
                    issue=issue_text,
                    apply=apply_now,
                    include_refactor=args.with_refactor,
                    bugfix_max_new_tokens=args.max_new_tokens,
                    refactor_max_new_tokens=args.max_new_tokens,
                )
                last_result = result
                if not result.changed:
                    if args.max_passes > 1:
                        print("No changes detected; stopping.", flush=True)
                    break
                if args.max_passes > 1:
                    syntax_ok, syntax_err = _syntax_status(target_file)
                    if syntax_ok:
                        print("Syntax OK after pass; stopping.", flush=True)
                        break
                    print(f"Syntax still invalid after pass: {syntax_err}", flush=True)
            result = last_result
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            raise SystemExit(1) from exc

        print(f"Generation finished in {time.perf_counter() - started_at:.2f}s", flush=True)
        added, removed = result.final_diff_stats()
        print(f"Target file: {result.target_file}")
        print(f"Issue: {result.issue}")
        print(f"Diagnosis: {result.diagnosis.summary}")
        print(f"Diagnosis category: {result.diagnosis.category}")
        print(f"Diagnosis location: {result.diagnosis.location_hint or 'unknown'}")
        print(f"Bugfix stage changed file: {'yes' if result.bugfix_changed else 'no'}")
        if result.refactor_attempted:
            print(f"Refactor stage changed file: {'yes' if result.refactor_changed else 'no'}")
        else:
            print("Refactor stage changed file: skipped")
        print(f"Final diff stat: +{added} / -{removed}")
        print(f"Applied to file: {'yes' if result.applied else 'no'}")

        change_samples = result.final_change_samples()
        if change_samples:
            print("Changed lines:")
            for sample in change_samples:
                print(f"- {_format_change_sample(sample)}")

        if args.show_diff:
            print(f"\n{'=' * 60}")
            print("FINAL DIFF:")
            print(result.final_diff or "(no changes)")

        if args.print_final_code:
            print(f"\n{'=' * 60}")
            print("FINAL FILE CONTENT:")
            print(result.final_code)

        if not args.apply:
            print("\nPreview only. Re-run with --apply to update the file on disk.")
        return

    print(f"Loading adapter '{args.adapter}' from {checkpoint}", flush=True)
    llm = LocalAdapterLLM(config_path=args.training_config)
    messages = [
        {"role": "system", "content": args.system},
        {"role": "user", "content": args.prompt},
    ]
    print(f"Starting generation with max_new_tokens={args.max_new_tokens}", flush=True)
    started_at = time.perf_counter()
    output = llm.generate(
        messages,
        adapter_name=args.adapter,
        adapter_path=checkpoint,
        max_new_tokens=args.max_new_tokens,
    )
    print(f"Generation finished in {time.perf_counter() - started_at:.2f}s", flush=True)
    print(output)


if __name__ == "__main__":
    main()
