"""
Extract adapter-specific supervised training candidates from a local git repo.

This version generates focused diff-hunk examples instead of truncated full-file
snapshots. The output is higher-signal for QLoRA/SFT training and can produce
multiple candidates from a single commit when the change is localized.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


ADAPTERS = (
    "bugfixer",
    "unit_test_generator",
    "docs_generator",
    "code_styler",
)

CODE_EXTENSIONS = {
    ".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".go", ".rs", ".cpp", ".cc",
    ".cxx", ".c", ".h", ".hpp",
}

LOCK_OR_GENERATED_SUFFIX = (
    ".lock", ".min.js", ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".svg", ".pdf",
    ".zip", ".tar", ".gz", ".tgz", ".whl", ".jar", ".class", ".pyc",
)
SNAPSHOT_OR_FIXTURE_SUFFIX = (
    ".snapshot.json", ".snap", ".golden.json", ".golden", ".expected.json",
)

EXCLUDED_PATH_PARTS = {
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "dist",
    "build",
    "site-packages",
}

BUGFIX_RE = re.compile(r"\b(fix|bug|error|exception|race|regress|failure|failing|repair)\b", re.IGNORECASE)
DOCS_RE = re.compile(r"\b(doc|docs|docstring|readme|comment|typing docs?)\b", re.IGNORECASE)
STYLE_RE = re.compile(r"\b(refactor|style|format|lint|cleanup|typing|convention|reformat)\b", re.IGNORECASE)


@dataclass
class ChangedFile:
    status: str
    old_path: str | None
    new_path: str


@dataclass
class DiffHunk:
    header: str
    before_text: str
    after_text: str
    removed_lines: int
    added_lines: int


def run_git(repo: Path, *args: str, timeout_sec: int = 120) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        text=True,
        capture_output=True,
        check=False,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_sec,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout


def list_commit_hashes(repo: Path, scan_commits: int, scope: str, branch: str) -> list[str]:
    if scope == "branch":
        raw = run_git(repo, "rev-list", "--no-merges", branch)
    else:
        raw = run_git(repo, "rev-list", "--no-merges", "--all")
    hashes = raw.splitlines()
    return hashes[:scan_commits]


def is_code_candidate(path: str) -> bool:
    p = path.lower()
    if any(part in p for part in EXCLUDED_PATH_PARTS):
        return False
    if p.endswith(LOCK_OR_GENERATED_SUFFIX):
        return False
    if p.endswith(SNAPSHOT_OR_FIXTURE_SUFFIX):
        return False
    return Path(path).suffix.lower() in CODE_EXTENSIONS


def is_test_path(path: str) -> bool:
    p = path.replace("\\", "/").lower()
    return "/test" in p or "/tests" in p or "test_" in p or p.endswith("_test.py")


def is_test_code_candidate(path: str) -> bool:
    p = path.lower()
    if p.endswith(".json"):
        return False
    if p.endswith(SNAPSHOT_OR_FIXTURE_SUFFIX):
        return False
    return is_code_candidate(path) and is_test_path(path)


def detect_language(path: str) -> str:
    ext = Path(path).suffix.lower()
    mapping = {
        ".py": "python",
        ".js": "javascript",
        ".jsx": "javascript",
        ".ts": "typescript",
        ".tsx": "typescript",
        ".java": "java",
        ".go": "go",
        ".rs": "rust",
        ".cpp": "cpp",
        ".cc": "cpp",
        ".cxx": "cpp",
        ".c": "c",
        ".h": "c",
        ".hpp": "cpp",
    }
    return mapping.get(ext, "text")


def comment_token_score(text: str, path: str) -> int:
    lang = detect_language(path)
    if lang == "python":
        tokens = ('"""', "'''", "\n# ")
    else:
        tokens = ("/**", "/*", "\n// ")
    return sum(text.count(token) for token in tokens)


def parse_changed_files(raw: str) -> list[ChangedFile]:
    files: list[ChangedFile] = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        status = parts[0].strip()
        if status.startswith("R") and len(parts) >= 3:
            files.append(ChangedFile(status=status, old_path=parts[1], new_path=parts[2]))
        elif len(parts) >= 2:
            files.append(ChangedFile(status=status, old_path=parts[1], new_path=parts[1]))
    return files


def get_commit_subject_and_parent(repo: Path, commit: str) -> tuple[str, str | None]:
    out = run_git(repo, "show", "-s", "--format=%s%x00%P", commit)
    if "\x00" not in out:
        return out.strip(), None
    subject, parents_raw = out.split("\x00", 1)
    parents = parents_raw.strip().split()
    return subject.strip(), (parents[0] if parents else None)


def get_file_at(repo: Path, commit: str, path: str) -> str | None:
    try:
        return run_git(repo, "show", f"{commit}:{path}")
    except Exception:
        return None


def truncate_text(text: str, max_chars: int) -> str:
    text = text.strip("\n")
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "\n# ... truncated ..."


def parse_diff_hunks(raw_diff: str) -> list[DiffHunk]:
    hunks: list[DiffHunk] = []
    current_header: str | None = None
    current_lines: list[str] = []

    def flush() -> None:
        nonlocal current_header, current_lines
        if current_header is None:
            return

        before_lines: list[str] = []
        after_lines: list[str] = []
        removed = 0
        added = 0
        for line in current_lines:
            if line == r"\ No newline at end of file":
                continue
            if not line:
                before_lines.append("")
                after_lines.append("")
                continue

            prefix = line[0]
            content = line[1:]
            if prefix == " ":
                before_lines.append(content)
                after_lines.append(content)
            elif prefix == "-":
                before_lines.append(content)
                removed += 1
            elif prefix == "+":
                after_lines.append(content)
                added += 1

        before_text = "\n".join(before_lines).strip("\n")
        after_text = "\n".join(after_lines).strip("\n")
        if before_text and after_text and (removed > 0 or added > 0):
            hunks.append(
                DiffHunk(
                    header=current_header,
                    before_text=before_text,
                    after_text=after_text,
                    removed_lines=removed,
                    added_lines=added,
                )
            )

        current_header = None
        current_lines = []

    for line in raw_diff.splitlines():
        if line.startswith("@@"):
            flush()
            current_header = line.strip()
            continue
        if current_header is None:
            continue
        if line.startswith("diff --git ") or line.startswith("index "):
            continue
        if line.startswith("--- ") or line.startswith("+++ "):
            continue
        current_lines.append(line)

    flush()
    return hunks


def is_reasonable_hunk(hunk: DiffHunk, max_chars: int, max_hunk_lines: int) -> bool:
    if not hunk.before_text.strip() or not hunk.after_text.strip():
        return False
    if len(hunk.before_text) > max_chars or len(hunk.after_text) > max_chars:
        return False
    if len(hunk.before_text.splitlines()) > max_hunk_lines:
        return False
    if len(hunk.after_text.splitlines()) > max_hunk_lines:
        return False
    return True


def get_diff_hunks(
    repo: Path,
    parent: str,
    commit: str,
    path: str,
    max_chars: int,
    max_hunk_lines: int,
    max_hunks_per_file: int,
    unified_lines: int,
) -> list[DiffHunk]:
    raw = run_git(
        repo,
        "diff",
        f"--unified={unified_lines}",
        parent,
        commit,
        "--",
        path,
        timeout_sec=180,
    )
    hunks = parse_diff_hunks(raw)
    filtered = [h for h in hunks if is_reasonable_hunk(h, max_chars=max_chars, max_hunk_lines=max_hunk_lines)]
    return filtered[:max_hunks_per_file]


def choose_code_files(files: Iterable[ChangedFile], limit: int) -> list[ChangedFile]:
    out: list[ChangedFile] = []
    for changed in files:
        if is_code_candidate(changed.new_path) and not is_test_path(changed.new_path):
            out.append(changed)
            if len(out) >= limit:
                break
    return out


def choose_test_files(files: Iterable[ChangedFile], limit: int) -> list[ChangedFile]:
    out: list[ChangedFile] = []
    for changed in files:
        if is_test_code_candidate(changed.new_path):
            out.append(changed)
            if len(out) >= limit:
                break
    return out


def normalize_test_stem(path: str) -> str:
    stem = Path(path).stem.lower()
    for prefix in ("test_", "tests_"):
        if stem.startswith(prefix):
            stem = stem[len(prefix):]
    for suffix in ("_test", "_tests", "test"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    return stem


def path_similarity(test_path: str, code_path: str) -> int:
    test_parts = {part.lower() for part in Path(test_path).parts}
    code_parts = {part.lower() for part in Path(code_path).parts}
    score = len(test_parts & code_parts)

    test_stem = normalize_test_stem(test_path)
    code_stem = normalize_test_stem(code_path)
    if test_stem and code_stem:
        if test_stem == code_stem:
            score += 6
        elif test_stem in code_stem or code_stem in test_stem:
            score += 3
    return score


def pair_test_file(test_file: ChangedFile, code_files: list[ChangedFile]) -> ChangedFile | None:
    if not code_files:
        return None
    ranked = sorted(code_files, key=lambda item: path_similarity(test_file.new_path, item.new_path), reverse=True)
    return ranked[0]


def estimate_test_command(test_file: ChangedFile | None, code_file: ChangedFile) -> str:
    if test_file and test_file.new_path.endswith(".py"):
        return f"pytest {test_file.new_path} -v"
    return f"pytest -k {Path(code_file.new_path).stem} -v"


def make_candidate(
    *,
    adapter: str,
    repo_name: str,
    commit: str,
    file_path: str,
    subject: str,
    user: str,
    assistant: str,
    hunk_index: int,
    hunk: DiffHunk,
    source_branch: str,
    paired_file: str = "",
) -> dict:
    return {
        "adapter": adapter,
        "repo": repo_name,
        "source_type": "git_commit_hunk",
        "commit_hash": commit,
        "file_path": file_path,
        "verified": True,
        "subject": subject,
        "source_branch": source_branch,
        "sample_kind": "diff_hunk",
        "hunk_index": hunk_index,
        "hunk_header": hunk.header,
        "removed_lines": hunk.removed_lines,
        "added_lines": hunk.added_lines,
        "paired_file": paired_file,
        "user": user,
        "assistant": assistant,
    }


def build_bugfix_candidates(
    repo: Path,
    repo_name: str,
    commit: str,
    subject: str,
    parent: str,
    code_file: ChangedFile,
    test_file: ChangedFile | None,
    max_chars: int,
    max_hunk_lines: int,
    max_hunks_per_file: int,
    unified_lines: int,
    source_branch: str,
) -> list[dict]:
    hunks = get_diff_hunks(
        repo,
        parent,
        commit,
        code_file.new_path,
        max_chars=max_chars,
        max_hunk_lines=max_hunk_lines,
        max_hunks_per_file=max_hunks_per_file,
        unified_lines=unified_lines,
    )
    if not hunks:
        return []

    test_cmd = estimate_test_command(test_file, code_file)
    lang = detect_language(code_file.new_path)
    candidates: list[dict] = []
    for idx, hunk in enumerate(hunks, start=1):
        user = (
            f"Bug report: {subject}\n\n"
            f"File: {code_file.new_path}\n"
            f"Changed region: {hunk.header}\n"
            f"Apply the minimal fix for this buggy code region.\n\n"
            f"```{lang}\n{truncate_text(hunk.before_text, max_chars)}\n```"
        )
        assistant = (
            f"```{lang}\n{truncate_text(hunk.after_text, max_chars)}\n```\n\n"
            f"Test command:\n```bash\n{test_cmd}\n```"
        )
        candidates.append(
            make_candidate(
                adapter="bugfixer",
                repo_name=repo_name,
                commit=commit,
                file_path=code_file.new_path,
                subject=subject,
                user=user,
                assistant=assistant,
                hunk_index=idx,
                hunk=hunk,
                source_branch=source_branch,
                paired_file=test_file.new_path if test_file else "",
            )
        )
    return candidates


def build_unit_test_candidates(
    repo: Path,
    repo_name: str,
    commit: str,
    subject: str,
    parent: str,
    code_file: ChangedFile,
    test_file: ChangedFile,
    max_chars: int,
    max_file_lines: int,
    max_hunk_lines: int,
    max_hunks_per_file: int,
    unified_lines: int,
    source_branch: str,
) -> list[dict]:
    impl_hunks = get_diff_hunks(
        repo,
        parent,
        commit,
        code_file.new_path,
        max_chars=max_chars,
        max_hunk_lines=max_hunk_lines,
        max_hunks_per_file=max_hunks_per_file,
        unified_lines=unified_lines,
    )
    test_hunks = get_diff_hunks(
        repo,
        parent,
        commit,
        test_file.new_path,
        max_chars=max_chars,
        max_hunk_lines=max_hunk_lines,
        max_hunks_per_file=max_hunks_per_file,
        unified_lines=unified_lines,
    )
    if not impl_hunks:
        impl = get_file_at(repo, commit, code_file.new_path)
        if impl and 0 < len(impl.splitlines()) <= max_file_lines:
            impl_hunks = [
                DiffHunk(
                    header="full file context",
                    before_text=truncate_text(impl, max_chars),
                    after_text=truncate_text(impl, max_chars),
                    removed_lines=0,
                    added_lines=0,
                )
            ]
    if not impl_hunks or not test_hunks:
        return []

    impl_lang = detect_language(code_file.new_path)
    test_lang = detect_language(test_file.new_path)
    impl_context = []
    for idx, hunk in enumerate(impl_hunks[:2], start=1):
        impl_context.append(
            f"Implementation snippet {idx} ({hunk.header}):\n"
            f"```{impl_lang}\n{truncate_text(hunk.after_text, max_chars)}\n```"
        )
    context_text = "\n\n".join(impl_context)

    candidates: list[dict] = []
    for idx, test_hunk in enumerate(test_hunks, start=1):
        user = (
            f"Task: write tests covering the implementation change.\n"
            f"Commit context: {subject}\n\n"
            f"Implementation file: {code_file.new_path}\n"
            f"{context_text}"
        )
        assistant = f"```{test_lang}\n{truncate_text(test_hunk.after_text, max_chars)}\n```"
        candidates.append(
            make_candidate(
                adapter="unit_test_generator",
                repo_name=repo_name,
                commit=commit,
                file_path=test_file.new_path,
                subject=subject,
                user=user,
                assistant=assistant,
                hunk_index=idx,
                hunk=test_hunk,
                source_branch=source_branch,
                paired_file=code_file.new_path,
            )
        )
    return candidates


def build_docs_candidates(
    repo: Path,
    repo_name: str,
    commit: str,
    subject: str,
    parent: str,
    code_file: ChangedFile,
    max_chars: int,
    max_hunk_lines: int,
    max_hunks_per_file: int,
    unified_lines: int,
    source_branch: str,
) -> list[dict]:
    hunks = get_diff_hunks(
        repo,
        parent,
        commit,
        code_file.new_path,
        max_chars=max_chars,
        max_hunk_lines=max_hunk_lines,
        max_hunks_per_file=max_hunks_per_file,
        unified_lines=unified_lines,
    )
    if not hunks:
        return []

    lang = detect_language(code_file.new_path)
    candidates: list[dict] = []
    for idx, hunk in enumerate(hunks, start=1):
        before_score = comment_token_score(hunk.before_text, code_file.new_path)
        after_score = comment_token_score(hunk.after_text, code_file.new_path)
        if after_score <= before_score and not DOCS_RE.search(subject):
            continue

        user = (
            f"Task: improve or add inline code documentation/docstring.\n"
            f"Commit context: {subject}\n\n"
            f"File: {code_file.new_path}\n"
            f"Current code region:\n```{lang}\n{truncate_text(hunk.before_text, max_chars)}\n```"
        )
        assistant = f"```{lang}\n{truncate_text(hunk.after_text, max_chars)}\n```"
        candidates.append(
            make_candidate(
                adapter="docs_generator",
                repo_name=repo_name,
                commit=commit,
                file_path=code_file.new_path,
                subject=subject,
                user=user,
                assistant=assistant,
                hunk_index=idx,
                hunk=hunk,
                source_branch=source_branch,
            )
        )
    return candidates


def build_style_candidates(
    repo: Path,
    repo_name: str,
    commit: str,
    subject: str,
    parent: str,
    code_file: ChangedFile,
    max_chars: int,
    max_hunk_lines: int,
    max_hunks_per_file: int,
    unified_lines: int,
    source_branch: str,
) -> list[dict]:
    hunks = get_diff_hunks(
        repo,
        parent,
        commit,
        code_file.new_path,
        max_chars=max_chars,
        max_hunk_lines=max_hunk_lines,
        max_hunks_per_file=max_hunks_per_file,
        unified_lines=unified_lines,
    )
    if not hunks:
        return []

    lang = detect_language(code_file.new_path)
    candidates: list[dict] = []
    for idx, hunk in enumerate(hunks, start=1):
        user = (
            f"Refactor/style cleanup requested.\n"
            f"Commit context: {subject}\n\n"
            f"Rewrite without changing behavior:\n"
            f"```{lang}\n{truncate_text(hunk.before_text, max_chars)}\n```"
        )
        assistant = f"```{lang}\n{truncate_text(hunk.after_text, max_chars)}\n```"
        candidates.append(
            make_candidate(
                adapter="code_styler",
                repo_name=repo_name,
                commit=commit,
                file_path=code_file.new_path,
                subject=subject,
                user=user,
                assistant=assistant,
                hunk_index=idx,
                hunk=hunk,
                source_branch=source_branch,
            )
        )
    return candidates


def append_candidates(results: dict[str, list[dict]], adapter: str, candidates: Iterable[dict], limit: int) -> None:
    if len(results[adapter]) >= limit:
        return
    for candidate in candidates:
        results[adapter].append(candidate)
        if len(results[adapter]) >= limit:
            break


def extract_candidates(
    repo: Path,
    repo_name: str,
    scan_commits: int,
    max_per_adapter: int,
    max_snippet_chars: int,
    max_file_lines: int,
    scope: str = "all",
    branch: str = "main",
    progress_every: int = 500,
    max_files_per_commit: int = 40,
    max_code_files_per_commit: int = 3,
    max_test_files_per_commit: int = 2,
    max_hunks_per_file: int = 3,
    max_hunk_lines: int = 140,
    unified_lines: int = 20,
) -> dict:
    hashes = list_commit_hashes(repo, scan_commits=scan_commits, scope=scope, branch=branch)
    results: dict[str, list[dict]] = {adapter: [] for adapter in ADAPTERS}
    start = time.perf_counter()
    skipped_large_commits = 0
    skipped_errors = 0
    processed_commits = 0
    interrupted = False
    source_branch = branch if scope == "branch" else ""

    for idx, commit in enumerate(hashes, start=1):
        try:
            if all(len(results[adapter]) >= max_per_adapter for adapter in ADAPTERS):
                break

            subject, parent = get_commit_subject_and_parent(repo, commit)
            if not parent:
                continue

            changed_raw = run_git(repo, "show", "--name-status", "--format=", "-n", "1", commit)
            changed = parse_changed_files(changed_raw)
            if not changed:
                continue

            if max_files_per_commit > 0 and len(changed) > max_files_per_commit:
                skipped_large_commits += 1
                continue

            code_files = choose_code_files(changed, limit=max_code_files_per_commit)
            test_files = choose_test_files(changed, limit=max_test_files_per_commit)

            if BUGFIX_RE.search(subject):
                for code_file in code_files:
                    if len(results["bugfixer"]) >= max_per_adapter:
                        break
                    append_candidates(
                        results,
                        "bugfixer",
                        build_bugfix_candidates(
                            repo=repo,
                            repo_name=repo_name,
                            commit=commit,
                            subject=subject,
                            parent=parent,
                            code_file=code_file,
                            test_file=test_files[0] if test_files else None,
                            max_chars=max_snippet_chars,
                            max_hunk_lines=max_hunk_lines,
                            max_hunks_per_file=max_hunks_per_file,
                            unified_lines=unified_lines,
                            source_branch=source_branch,
                        ),
                        limit=max_per_adapter,
                    )

            if code_files and test_files:
                for test_file in test_files:
                    if len(results["unit_test_generator"]) >= max_per_adapter:
                        break
                    paired_code = pair_test_file(test_file, code_files)
                    if not paired_code:
                        continue
                    append_candidates(
                        results,
                        "unit_test_generator",
                        build_unit_test_candidates(
                            repo=repo,
                            repo_name=repo_name,
                            commit=commit,
                            subject=subject,
                            parent=parent,
                            code_file=paired_code,
                            test_file=test_file,
                            max_chars=max_snippet_chars,
                            max_file_lines=max_file_lines,
                            max_hunk_lines=max_hunk_lines,
                            max_hunks_per_file=max_hunks_per_file,
                            unified_lines=unified_lines,
                            source_branch=source_branch,
                        ),
                        limit=max_per_adapter,
                    )

            if code_files:
                for code_file in code_files:
                    if len(results["docs_generator"]) < max_per_adapter:
                        append_candidates(
                            results,
                            "docs_generator",
                            build_docs_candidates(
                                repo=repo,
                                repo_name=repo_name,
                                commit=commit,
                                subject=subject,
                                parent=parent,
                                code_file=code_file,
                                max_chars=max_snippet_chars,
                                max_hunk_lines=max_hunk_lines,
                                max_hunks_per_file=max_hunks_per_file,
                                unified_lines=unified_lines,
                                source_branch=source_branch,
                            ),
                            limit=max_per_adapter,
                        )

                    if STYLE_RE.search(subject) and len(results["code_styler"]) < max_per_adapter:
                        append_candidates(
                            results,
                            "code_styler",
                            build_style_candidates(
                                repo=repo,
                                repo_name=repo_name,
                                commit=commit,
                                subject=subject,
                                parent=parent,
                                code_file=code_file,
                                max_chars=max_snippet_chars,
                                max_hunk_lines=max_hunk_lines,
                                max_hunks_per_file=max_hunks_per_file,
                                unified_lines=unified_lines,
                                source_branch=source_branch,
                            ),
                            limit=max_per_adapter,
                        )
        except KeyboardInterrupt:
            interrupted = True
            print("Interrupted by user. Finalizing with collected candidates...")
            break
        except Exception as exc:
            skipped_errors += 1
            if skipped_errors <= 5 or skipped_errors % 50 == 0:
                print(f"Warning: skipped commit {commit[:12]} due to error: {type(exc).__name__}")
            continue
        finally:
            processed_commits = idx

        if progress_every > 0 and idx % progress_every == 0:
            elapsed = time.perf_counter() - start
            print(
                f"Scanned {idx}/{len(hashes)} commits | "
                f"bugfixer={len(results['bugfixer'])}, "
                f"unit_test_generator={len(results['unit_test_generator'])}, "
                f"docs_generator={len(results['docs_generator'])}, "
                f"code_styler={len(results['code_styler'])} | "
                f"elapsed={elapsed:.1f}s"
            )

    elapsed_total = time.perf_counter() - start
    return {
        "repo": str(repo),
        "repo_name": repo_name,
        "scope": scope,
        "branch": source_branch,
        "scanned_commits_requested": len(hashes),
        "processed_commits": processed_commits,
        "interrupted": interrupted,
        "skipped_large_commits": skipped_large_commits,
        "skipped_errors": skipped_errors,
        "elapsed_seconds": round(elapsed_total, 2),
        "counts": {adapter: len(rows) for adapter, rows in results.items()},
        "candidates": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract git-history training candidates by adapter.")
    parser.add_argument("--repo", required=True, help="Path to local git repository (e.g., localstack clone)")
    parser.add_argument("--repo-name", default="localstack/localstack", help="Repository name metadata")
    parser.add_argument("--output", default="notes/localstack_candidates.json", help="Output candidates JSON")
    parser.add_argument("--scan-commits", type=int, default=10000, help="How many recent non-merge commits to scan")
    parser.add_argument("--max-per-adapter", type=int, default=4000, help="Maximum candidates per adapter")
    parser.add_argument("--max-snippet-chars", type=int, default=2400, help="Max chars per code snippet")
    parser.add_argument("--max-file-lines", type=int, default=1200, help="Fallback limit for full file context")
    parser.add_argument("--max-files-per-commit", type=int, default=60, help="Skip very large commits by file count")
    parser.add_argument("--max-code-files-per-commit", type=int, default=3, help="How many code files to consider per commit")
    parser.add_argument("--max-test-files-per-commit", type=int, default=2, help="How many test files to consider per commit")
    parser.add_argument("--max-hunks-per-file", type=int, default=3, help="How many hunks to keep from each file")
    parser.add_argument("--max-hunk-lines", type=int, default=140, help="Max lines per diff hunk snippet")
    parser.add_argument("--unified-lines", type=int, default=20, help="Context lines to request around each diff hunk")
    parser.add_argument("--scope", choices=("all", "branch"), default="all", help="Scan all branches or one branch")
    parser.add_argument("--branch", default="main", help="Branch name when --scope=branch")
    parser.add_argument("--progress-every", type=int, default=500, help="Progress log frequency by commit count")
    args = parser.parse_args()

    repo = Path(args.repo).resolve()
    if not repo.exists():
        raise SystemExit(f"Repo path does not exist: {repo}")

    payload = extract_candidates(
        repo=repo,
        repo_name=args.repo_name,
        scan_commits=args.scan_commits,
        max_per_adapter=args.max_per_adapter,
        max_snippet_chars=args.max_snippet_chars,
        max_file_lines=args.max_file_lines,
        scope=args.scope,
        branch=args.branch,
        progress_every=args.progress_every,
        max_files_per_commit=args.max_files_per_commit,
        max_code_files_per_commit=args.max_code_files_per_commit,
        max_test_files_per_commit=args.max_test_files_per_commit,
        max_hunks_per_file=args.max_hunks_per_file,
        max_hunk_lines=args.max_hunk_lines,
        unified_lines=args.unified_lines,
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")

    print(f"Wrote candidates to {output}")
    for adapter in ADAPTERS:
        print(f"  {adapter}: {payload['counts'][adapter]}")
    print(f"  elapsed_seconds: {payload['elapsed_seconds']}")
    print(f"  processed_commits: {payload['processed_commits']}/{payload['scanned_commits_requested']}")
    print(f"  interrupted: {payload['interrupted']}")


if __name__ == "__main__":
    main()
