"""
Python-first builder for LocalStack code-only adapter training data.

Runs:
  1) git-history candidate extraction
  2) JSONL writing per adapter
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.extract_repo_training_candidates import extract_candidates
from scripts.write_repo_jsonl import write_jsonl_files


def validate_jsonl_outputs(output_dir: Path) -> dict:
    required_roles = ("system", "user", "assistant")
    report: dict[str, dict] = {}

    for path in sorted(output_dir.glob("*.jsonl")):
        invalid_json_lines = 0
        missing_fields = 0
        empty_assistant = 0
        duplicate_rows = 0
        seen = set()
        total = 0

        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                total += 1
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    invalid_json_lines += 1
                    continue

                if not all(k in row for k in ("messages", "adapter", "repo", "source_type", "verified")):
                    missing_fields += 1
                    continue

                msgs = row.get("messages", [])
                if len(msgs) < 3:
                    missing_fields += 1
                    continue

                roles = tuple(msg.get("role", "") for msg in msgs[:3])
                if roles != required_roles:
                    missing_fields += 1

                assistant = (msgs[2].get("content", "") or "").strip()
                if not assistant:
                    empty_assistant += 1

                dedupe_key = (row.get("adapter", ""), msgs[1].get("content", ""), assistant)
                if dedupe_key in seen:
                    duplicate_rows += 1
                seen.add(dedupe_key)

        report[path.name] = {
            "total_rows": total,
            "invalid_json_lines": invalid_json_lines,
            "missing_fields_or_roles": missing_fields,
            "empty_assistant": empty_assistant,
            "duplicate_rows": duplicate_rows,
            "valid_rows_estimate": max(total - invalid_json_lines - missing_fields - empty_assistant, 0),
        }

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build code-only training JSONL from a local git repository.")
    parser.add_argument("--repo", required=True, help="Path to local repository clone (e.g., localstack)")
    parser.add_argument("--repo-name", default="localstack/localstack", help="Repository name metadata")
    parser.add_argument("--candidates-output", default="notes/localstack_candidates.json", help="Candidates JSON path")
    parser.add_argument("--output-dir", default="training_data/code", help="Directory for adapter JSONL files")
    parser.add_argument("--scan-commits", type=int, default=10000, help="How many commits to scan")
    parser.add_argument("--max-candidates-per-adapter", type=int, default=4000, help="Candidate cap per adapter")
    parser.add_argument("--samples-per-adapter", type=int, default=0, help="<=0 writes all available records")
    parser.add_argument("--max-snippet-chars", type=int, default=3500, help="Max snippet size per sample")
    parser.add_argument("--max-file-lines", type=int, default=1200, help="Skip very large files")
    parser.add_argument("--max-files-per-commit", type=int, default=40, help="Skip very large commits by file count")
    parser.add_argument("--max-code-files-per-commit", type=int, default=3, help="How many code files to inspect per commit")
    parser.add_argument("--max-test-files-per-commit", type=int, default=2, help="How many test files to inspect per commit")
    parser.add_argument("--max-hunks-per-file", type=int, default=3, help="How many diff hunks to keep per file")
    parser.add_argument("--max-hunk-lines", type=int, default=140, help="Max lines per diff hunk")
    parser.add_argument("--unified-lines", type=int, default=20, help="Diff context lines around each hunk")
    parser.add_argument("--progress-every", type=int, default=500, help="Progress log frequency by commit count")
    parser.add_argument("--scope", choices=("all", "branch"), default="all", help="Scan all branches or one branch")
    parser.add_argument("--branch", default="main", help="Branch to scan when --scope=branch")
    args = parser.parse_args()

    repo = Path(args.repo).resolve()
    if not repo.exists():
        raise SystemExit(f"Repo path does not exist: {repo}")

    candidates_output = Path(args.candidates_output)
    candidates_output.parent.mkdir(parents=True, exist_ok=True)

    print("Step 1/2: Extracting adapter candidates from git history...")
    payload = extract_candidates(
        repo=repo,
        repo_name=args.repo_name,
        scan_commits=args.scan_commits,
        max_per_adapter=args.max_candidates_per_adapter,
        max_snippet_chars=args.max_snippet_chars,
        max_file_lines=args.max_file_lines,
        max_files_per_commit=args.max_files_per_commit,
        max_code_files_per_commit=args.max_code_files_per_commit,
        max_test_files_per_commit=args.max_test_files_per_commit,
        max_hunks_per_file=args.max_hunks_per_file,
        max_hunk_lines=args.max_hunk_lines,
        unified_lines=args.unified_lines,
        scope=args.scope,
        branch=args.branch,
        progress_every=args.progress_every,
    )
    candidates_output.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")
    print(f"Wrote candidates to {candidates_output}")
    for adapter, count in payload["counts"].items():
        print(f"  {adapter}: {count}")

    print("Step 2/2: Writing adapter JSONL files...")
    output_dir = Path(args.output_dir)
    summary = write_jsonl_files(payload=payload, output_dir=output_dir, samples_per_adapter=args.samples_per_adapter)
    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "repo": str(repo),
                "repo_name": args.repo_name,
                "scope": args.scope,
                "branch": args.branch if args.scope == "branch" else "",
                "scan_commits": args.scan_commits,
                "processed_commits": payload.get("processed_commits", 0),
                "interrupted": payload.get("interrupted", False),
                "skipped_large_commits": payload.get("skipped_large_commits", 0),
                "skipped_errors": payload.get("skipped_errors", 0),
                "elapsed_seconds": payload.get("elapsed_seconds", 0),
                "max_candidates_per_adapter": args.max_candidates_per_adapter,
                "samples_per_adapter": args.samples_per_adapter,
                "max_code_files_per_commit": args.max_code_files_per_commit,
                "max_test_files_per_commit": args.max_test_files_per_commit,
                "max_hunks_per_file": args.max_hunks_per_file,
                "max_hunk_lines": args.max_hunk_lines,
                "unified_lines": args.unified_lines,
                "written_counts": summary,
            },
            indent=2,
            ensure_ascii=True,
        ),
        encoding="utf-8",
    )
    print(f"Wrote summary -> {summary_path}")

    validation_report = validate_jsonl_outputs(output_dir=output_dir)
    validation_path = output_dir / "validation_report.json"
    validation_path.write_text(json.dumps(validation_report, indent=2, ensure_ascii=True), encoding="utf-8")
    print(f"Wrote validation report -> {validation_path}")
    print("")
    print("Done.")
    print(f"Candidates: {candidates_output}")
    print(f"JSONL output directory: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
