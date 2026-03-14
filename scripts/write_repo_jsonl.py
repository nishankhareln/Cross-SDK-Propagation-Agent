"""
Write adapter-specific JSONL files from extracted git-history candidates.

Input should be the JSON output from scripts/extract_repo_training_candidates.py.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


SYSTEM_PROMPTS = {
    "bugfixer": (
        "You are an expert software engineer. Produce the minimal code fix for the buggy region "
        "and include a concrete test command."
    ),
    "unit_test_generator": (
        "You are an expert test engineer. Generate comprehensive unit tests for the provided implementation."
    ),
    "docs_generator": (
        "You are a technical writer and software engineer. Produce clear, accurate documentation."
    ),
    "code_styler": (
        "You are a senior engineer. Improve style/readability without changing logic."
    ),
}

PASSTHROUGH_FIELDS = (
    "subject",
    "source_branch",
    "sample_kind",
    "hunk_index",
    "hunk_header",
    "removed_lines",
    "added_lines",
    "paired_file",
)


def dedupe_candidates(candidates: list[dict]) -> list[dict]:
    seen = set()
    out = []
    for c in candidates:
        key = (
            c.get("adapter"),
            c.get("commit_hash"),
            c.get("file_path"),
            c.get("assistant", "")[:200],
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out


def to_record(candidate: dict) -> dict:
    adapter = candidate["adapter"]
    record = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPTS.get(adapter, "You are a coding assistant.")},
            {"role": "user", "content": candidate["user"]},
            {"role": "assistant", "content": candidate["assistant"]},
        ],
        "adapter": adapter,
        "repo": candidate.get("repo", ""),
        "source_type": candidate.get("source_type", "git_commit"),
        "commit_hash": candidate.get("commit_hash", ""),
        "file_path": candidate.get("file_path", ""),
        "verified": bool(candidate.get("verified", False)),
    }
    for field in PASSTHROUGH_FIELDS:
        if field in candidate and candidate[field] not in ("", None):
            record[field] = candidate[field]
    return record


def select_rows(rows: list[dict], samples_per_adapter: int) -> list[dict]:
    if samples_per_adapter is None or samples_per_adapter <= 0:
        return rows
    return rows[:samples_per_adapter]


def write_jsonl_files(payload: dict, output_dir: Path, samples_per_adapter: int) -> dict:
    candidates = payload.get("candidates", {})
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    for adapter, rows in candidates.items():
        unique_rows = dedupe_candidates(rows)
        selected = select_rows(unique_rows, samples_per_adapter=samples_per_adapter)
        out_path = output_dir / f"{adapter}.jsonl"

        with out_path.open("w", encoding="utf-8") as f:
            for row in selected:
                record = to_record(row)
                f.write(json.dumps(record, ensure_ascii=True) + "\n")

        summary[adapter] = {
            "selected": len(selected),
            "available_after_dedupe": len(unique_rows),
            "written_file": str(out_path),
        }
        print(f"Wrote {len(selected)} records -> {out_path}")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Write JSONL training files from extracted candidates.")
    parser.add_argument("--input", default="notes/localstack_candidates.json", help="Candidates JSON file")
    parser.add_argument("--output-dir", default="training_data/code", help="Output directory for JSONL files")
    parser.add_argument(
        "--samples-per-adapter",
        type=int,
        default=0,
        help="How many records per adapter; <=0 means write all available records",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    if not input_path.exists():
        raise SystemExit(f"Candidates file not found: {input_path}")

    payload = json.loads(input_path.read_text(encoding="utf-8"))
    summary = write_jsonl_files(
        payload=payload,
        output_dir=output_dir,
        samples_per_adapter=args.samples_per_adapter,
    )

    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "input_file": str(input_path),
                "samples_per_adapter": args.samples_per_adapter,
                "written_counts": summary,
            },
            indent=2,
            ensure_ascii=True,
        ),
        encoding="utf-8",
    )
    print(f"Wrote summary -> {summary_path}")


if __name__ == "__main__":
    main()
