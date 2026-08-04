"""Apply bugfixer across a repository candidate set in diagnosis-then-fix mode, with optional refactoring."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from adapters.fix_refactor_pipeline import DEFAULT_MAX_FILE_BYTES, FixRefactorPipeline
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Scan a repo, diagnose one likely bug per risky source file, and run bugfixer on it."
    )
    parser.add_argument("repo", help="Path to the repository root to scan")
    parser.add_argument(
        "--issue",
        help="Optional shared bug instruction to use for every processed file instead of auto-generated per-file guidance",
    )
    parser.add_argument(
        "--training-config",
        default=str(settings.local_generation.config_path),
        help="Fine-tuning config used to resolve the base model and adapter directories",
    )
    parser.add_argument(
        "--bugfix-checkpoint",
        help="Optional explicit checkpoint or merged-model directory for the bugfixer stage",
    )
    parser.add_argument(
        "--refactor-checkpoint",
        help="Optional explicit checkpoint or merged-model directory for the optional refactor stage",
    )
    parser.add_argument(
        "--with-refactor",
        action="store_true",
        help="Run code_styler only after diagnosis and bugfix succeed; by default repository processing is bugfix-only",
    )
    parser.add_argument(
        "--bugfix-max-new-tokens",
        type=int,
        default=settings.local_generation.max_new_tokens,
        help="Maximum number of generation tokens for the bugfix stage",
    )
    parser.add_argument(
        "--refactor-max-new-tokens",
        type=int,
        default=settings.local_generation.max_new_tokens,
        help="Maximum number of generation tokens for the optional refactor stage",
    )
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=10,
        help="Maximum number of candidate files to process; use 0 to remove the cap",
    )
    parser.add_argument(
        "--max-file-bytes",
        type=int,
        default=DEFAULT_MAX_FILE_BYTES,
        help="Skip source files larger than this many bytes to stay within model context limits",
    )
    parser.add_argument(
        "--extension",
        action="append",
        default=[],
        help="Restrict scanning to one extension; repeat for more values, for example --extension py --extension ts",
    )
    parser.add_argument(
        "--exclude-glob",
        action="append",
        default=[],
        help="Exclude matching paths; repeat for more patterns",
    )
    parser.add_argument(
        "--include-tests",
        action="store_true",
        help="Include test files in the candidate scan",
    )
    parser.add_argument(
        "--include-hidden",
        action="store_true",
        help="Include hidden paths such as .github or dot-prefixed folders",
    )
    parser.add_argument(
        "--all-supported-files",
        action="store_true",
        help="Process every supported source file under the size limit instead of only heuristic candidates",
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Only list candidate files and risk reasons without running the models",
    )
    parser.add_argument(
        "--show-diffs",
        action="store_true",
        help="Print final diffs for changed files",
    )
    parser.add_argument(
        "--report-json",
        help="Optional path to write a JSON summary report",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write final rewritten contents back to each changed file",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    repo_root = Path(args.repo).expanduser().resolve()
    if not repo_root.exists():
        raise FileNotFoundError(f"Repository root not found: {repo_root}")
    if not repo_root.is_dir():
        raise ValueError(f"Repository path is not a directory: {repo_root}")

    pipeline = FixRefactorPipeline(
        config_path=args.training_config,
        bugfix_adapter_path=args.bugfix_checkpoint,
        refactor_adapter_path=args.refactor_checkpoint,
    )
    repo_run = pipeline.run_on_repository(
        repo_root,
        issue=args.issue,
        max_candidates=args.max_candidates,
        max_file_bytes=args.max_file_bytes,
        include_tests=args.include_tests,
        include_hidden=args.include_hidden,
        extensions=args.extension,
        exclude_globs=args.exclude_glob,
        all_supported_files=args.all_supported_files,
        plan_only=args.plan_only,
        apply=args.apply,
        include_refactor=args.with_refactor,
        bugfix_max_new_tokens=args.bugfix_max_new_tokens,
        refactor_max_new_tokens=args.refactor_max_new_tokens,
    )

    print(f"Repository: {repo_run.repo_root}")
    print(f"Candidate files: {len(repo_run.candidates)}")
    for candidate in repo_run.candidates:
        reasons = ", ".join(candidate.reasons) if candidate.reasons else "no heuristic reason"
        print(
            f"- {candidate.relative_path} | lang={candidate.language} | "
            f"score={candidate.risk_score} | {reasons}"
        )

    if args.plan_only:
        print("\nPlan only mode. No files were sent to the models.")
    else:
        print(f"\nProcessed files: {len(repo_run.file_runs)}")
        print(f"Changed files: {len(repo_run.changed_runs())}")
        print(f"Errors: {len(repo_run.error_runs())}")
        for file_run in repo_run.file_runs:
            added, removed = file_run.diff_stats()
            print(
                f"- {file_run.candidate.relative_path} | {file_run.status} | "
                f"+{added}/-{removed}"
            )
            if file_run.result is not None:
                print(f"  diagnosis: {file_run.result.diagnosis.summary}")
                print(f"  category: {file_run.result.diagnosis.category}")
                if file_run.result.diagnosis.location_hint:
                    print(f"  location: {file_run.result.diagnosis.location_hint}")
                for sample in file_run.result.final_change_samples():
                    print(f"  change: {_format_change_sample(sample)}")
            if file_run.error:
                print(f"  error: {file_run.error}")
            if args.show_diffs and file_run.result is not None and file_run.result.changed:
                print(f"\n{'=' * 60}")
                print(file_run.candidate.relative_path)
                print(file_run.result.final_diff)

    if args.report_json:
        report_path = Path(args.report_json).expanduser().resolve()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(repo_run.to_report_dict(include_diffs=args.show_diffs), indent=2),
            encoding="utf-8",
        )
        print(f"\nReport written to {report_path}")

    if not args.plan_only and not args.apply:
        print("\nPreview only. Re-run with --apply to write changes to disk.")


if __name__ == "__main__":
    main()
