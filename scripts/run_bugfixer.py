"""
run_bugfixer.py — Hunk-level bugfixer using the exact training format.

Training format matched (bugfixer.jsonl):
  System : "You are an expert software engineer. Produce the minimal code fix
            for the buggy region and include a concrete test command."
  User   : "Bug report: {issue}\\n\\nFile: {path}\\nChanged region: @@...@@\\n
            Apply the minimal fix for this buggy code region.\\n\\n```python\\n{hunk}\\n```"

Two paths:
  --issue provided  → skip LLM diagnosis entirely.
                      Extract symbol names from the issue text, find the hunk
                      with AST/line-search, run the fix. Fast and reliable.

  no --issue        → run LLM diagnosis first to get location_hint +
                      suspicious_symbols, then find the hunk, then fix.
"""
from __future__ import annotations

import argparse
import ast
import difflib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from adapters.local_llm import LocalAdapterLLM
from configs import settings

# ── constants ─────────────────────────────────────────────────────────────────

DEFAULT_CHECKPOINT = PROJECT_ROOT / "artifacts/adapters/code/bugfixer/checkpoint-4380"
HUNK_CONTEXT   = 10   # lines of context around a symbol hit (line-search fallback)
MAX_HUNK_LINES = 60   # refuse to fix a hunk larger than this

# ── exact training system prompts ─────────────────────────────────────────────

DIAGNOSIS_SYSTEM = (
    "You are the diagnosis stage of a bug-fixing pipeline. "
    "Inspect exactly one file and identify at most one concrete correctness or runtime bug. "
    "Return strict JSON only with keys: bug_found, summary, category, location_hint, "
    "evidence, suspicious_symbols, confidence. "
    "Do not return code. Do not suggest refactors. Do not mention more than one bug. "
    "Prefer concrete issues such as undefined names, missing imports, wrong attribute names, "
    "bad variable usage, invalid Python, or unsafe runtime logic."
)

# Exact system prompt from bugfixer.jsonl
BUGFIX_SYSTEM = (
    "You are an expert software engineer. "
    "Produce the minimal code fix for the buggy region and include a concrete test command."
)


# ── helpers ───────────────────────────────────────────────────────────────────

def _is_valid_python(code: str) -> bool:
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def _ast_numeric_issues(code: str) -> list[tuple[int, str]]:
    """
    AST-based checker for suspicious numeric/string values that pyflakes cannot catch.

    Checks keyword arguments with known names against valid ranges or expected values.
    Examples caught:
      status_code=5001  → not a valid HTTP status (100-599)
      port=99999        → not a valid port (1-65535)
      status_code=0     → not a valid HTTP status
    """
    KWARG_RULES: dict[str, tuple] = {
        # (type, validator_fn, human_description)
        "status_code": (int, lambda v: 100 <= v <= 599,
                        "not a valid HTTP status code (valid range: 100–599)"),
        "port":        (int, lambda v: 1 <= v <= 65535,
                        "not a valid port number (valid range: 1–65535)"),
    }

    issues = []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return issues

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        for kw in node.keywords:
            rule = KWARG_RULES.get(kw.arg)
            if rule is None:
                continue
            expected_type, validator, desc = rule
            if not isinstance(kw.value, ast.Constant):
                continue
            val = kw.value.value
            if not isinstance(val, expected_type):
                continue
            if not validator(val):
                issues.append((
                    kw.value.lineno,
                    f"{kw.arg}={val!r} is suspicious — {desc}",
                ))
    return issues


def _pyflakes_errors(code: str) -> list[tuple[int, str]]:
    """
    Run pyflakes on a code string.
    Returns list of (line_no, message) for every error found.
    Returns [] if pyflakes is not installed or finds nothing.
    """
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pyflakes", "-"],
            input=code, capture_output=True, text=True, timeout=10,
        )
        errors = []
        for line in result.stdout.splitlines():
            m = re.match(r"<stdin>:(\d+)(?::\d+)?:\s*(?:[A-Z]:\s*)?(.+)", line.strip())
            if m:
                errors.append((int(m.group(1)), m.group(2).strip()))
        return errors
    except Exception:
        return []


def _no_new_errors(original: str, candidate: str) -> bool:
    """
    Return True if the candidate does NOT introduce new pyflakes errors
    that were not already present in the original code.
    """
    orig_msgs  = {msg for _, msg in _pyflakes_errors(original)}
    cand_msgs  = {msg for _, msg in _pyflakes_errors(candidate)}
    new_errors = cand_msgs - orig_msgs
    if new_errors:
        print(f"  [pyflakes] Fix introduces new errors — rejecting:")
        for e in sorted(new_errors):
            print(f"    • {e}")
        return False
    return True


def _unified_diff(original: str, fixed: str, path: Path) -> str:
    return "".join(difflib.unified_diff(
        original.splitlines(keepends=True),
        fixed.splitlines(keepends=True),
        fromfile=f"{path} (before)",
        tofile=f"{path} (after)",
    ))


def _apply_hunk(code: str, fixed_hunk: str, start: int, end: int) -> str:
    lines  = code.splitlines()
    result = lines[:start - 1] + fixed_hunk.splitlines() + lines[end:]
    out    = "\n".join(result)
    return out + "\n" if code.endswith("\n") else out


def _strip_training_output(text: str) -> str:
    """Extract fixed code from training-format response (strips fences + Test command)."""
    text = text.strip()
    for marker in ("Test command:", "```bash", "```sh"):
        if marker in text:
            text = text.split(marker)[0].strip()
    if text.startswith("```"):
        lines = text.splitlines()
        lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines)
    return text.strip()


def _extract_symbols_from_issue(issue: str) -> list[str]:
    """
    Pull candidate symbol names out of the issue text — no LLM needed.
    Looks for: CamelCase words, backtick-quoted identifiers, snake_case names.
    Example: "CommonException is not defined, should be CommonServiceException"
             → ["CommonException", "CommonServiceException"]
    """
    camel    = re.findall(r'\b[A-Z][a-zA-Z0-9]{2,}\b', issue)
    backtick = re.findall(r'`([^`]+)`', issue)
    snake    = re.findall(r'\b[a-z_][a-z0-9_]{3,}\b', issue)
    # deduplicate, keep order, CamelCase first (most specific)
    seen, result = set(), []
    for sym in camel + backtick + snake:
        if sym not in seen:
            seen.add(sym)
            result.append(sym)
    return result


# ── stage 1: LLM diagnosis (only used when no --issue given) ──────────────────

def _parse_json_from_output(raw: str) -> dict | None:
    """Robust JSON extraction: tries fence stripping then brace-depth walk."""
    text = raw.strip()

    # try ```json ... ``` fence
    if "```" in text:
        for part in text.split("```"):
            part = part.strip()
            if part.startswith("json\n"):
                part = part[5:].strip()
            if part.startswith("{"):
                try:
                    return json.loads(part)
                except json.JSONDecodeError:
                    pass

    # brace-depth walk — handles nested objects correctly
    depth, start_idx = 0, None
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start_idx = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start_idx is not None:
                try:
                    return json.loads(text[start_idx : i + 1])
                except json.JSONDecodeError:
                    break
    return None


def run_llm_diagnosis(
    llm: LocalAdapterLLM,
    file_path: Path,
    code: str,
    checkpoint: Path,
    max_new_tokens: int,
) -> dict:
    prompt = (
        f"Target file: {file_path}\n\n"
        "Identify the single most likely correctness or runtime bug in this file.\n"
        "Return strict JSON only. Do not return code.\n\n"
        f"Current file contents:\n```python\n{code}\n```"
    )
    raw = llm.generate(
        [
            {"role": "system", "content": DIAGNOSIS_SYSTEM},
            {"role": "user",   "content": prompt},
        ],
        adapter_name="bugfixer",
        adapter_path=checkpoint,
        max_new_tokens=min(256, max_new_tokens),
    )
    result = _parse_json_from_output(raw)
    if result:
        return result
    # JSON parse failed — return empty so caller falls through to hunk guard
    print(f"  [warn] Could not parse diagnosis JSON from model output.")
    print(f"  [warn] Re-run with --issue to skip LLM diagnosis and fix directly.")
    return {"bug_found": True, "summary": "", "location_hint": "", "suspicious_symbols": []}


# ── stage 2: hunk extraction ──────────────────────────────────────────────────

def find_hunk(code: str, symbols: list[str], location_hint: str = "") -> tuple[str, int, int]:
    """
    Find the smallest AST unit (function or class) containing the bug.

    Priority:
      1. AST node whose name matches location_hint
      2. AST node whose name matches any symbol
      3. Line-search: find symbol in any line, take ±HUNK_CONTEXT lines
      4. Fallback: whole file (will be caught by MAX_HUNK_LINES guard)
    """
    lines = code.splitlines()
    hint  = location_hint.lower()

    try:
        tree = ast.parse(code)
        nodes = [
            n for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        ]

        # 1. location_hint match
        if hint:
            for node in nodes:
                name = node.name.lower()
                if hint in name or name in hint:
                    s, e = node.lineno, node.end_lineno
                    return "\n".join(lines[s - 1:e]), s, e

        # 2. symbol name match against AST node names
        for sym in symbols:
            for node in nodes:
                name = node.name
                if sym == name or sym in name or name in sym:
                    s, e = node.lineno, node.end_lineno
                    return "\n".join(lines[s - 1:e]), s, e

    except SyntaxError:
        pass

    # 3. line-search: first line containing any symbol
    for sym in symbols:
        for i, line in enumerate(lines, 1):
            if sym in line:
                s = max(1, i - HUNK_CONTEXT)
                e = min(len(lines), i + HUNK_CONTEXT)
                return "\n".join(lines[s - 1:e]), s, e

    # 4. fallback (caught by hunk guard below)
    return code, 1, len(lines)


# ── stage 3: fix with exact training format ───────────────────────────────────

def run_bugfix(
    llm: LocalAdapterLLM,
    file_path: Path,
    hunk: str,
    hunk_start: int,
    issue: str,
    checkpoint: Path,
    max_new_tokens: int,
) -> str:
    count       = len(hunk.splitlines())
    hunk_header = f"@@ -{hunk_start},{count} +{hunk_start},{count} @@"

    # Exact training format from bugfixer.jsonl
    user_prompt = (
        f"Bug report: {issue}\n\n"
        f"File: {file_path}\n"
        f"Changed region: {hunk_header}\n"
        f"Apply the minimal fix for this buggy code region.\n\n"
        f"```python\n{hunk}\n```"
    )
    raw = llm.generate(
        [
            {"role": "system", "content": BUGFIX_SYSTEM},
            {"role": "user",   "content": user_prompt},
        ],
        adapter_name="bugfixer",
        adapter_path=checkpoint,
        max_new_tokens=max_new_tokens,
    )
    return _strip_training_output(raw)


# ── cli ───────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Hunk-level bugfixer — exact training format.\n"
            "With --issue: skips LLM diagnosis, extracts symbols from text, fast.\n"
            "Without --issue: runs LLM diagnosis to find the bug location."
        )
    )
    p.add_argument("files", nargs="+", help="File(s) or directory to fix. Pass multiple files or a folder.")
    p.add_argument("--checkpoint",  default=str(DEFAULT_CHECKPOINT))
    p.add_argument(
        "--issue",
        default=None,
        help=(
            "What you know about the bug — guides hunk extraction without LLM diagnosis.\n"
            'E.g. --issue "CommonException is not defined, should be CommonServiceException"'
        ),
    )
    p.add_argument("--apply",       action="store_true", help="Write the fix to disk")
    p.add_argument("--show-diff",   action="store_true", help="Print unified diff")
    p.add_argument("--print-hunk",  action="store_true", help="Print extracted hunk")
    p.add_argument("--all",         action="store_true", help="Keep fixing until no bugs remain (loops diagnosis+fix)")
    p.add_argument("--training-config", default=str(settings.local_generation.config_path))
    p.add_argument("--max-new-tokens", type=int, default=settings.local_generation.max_new_tokens)
    return p


def _fix_one(
    llm: LocalAdapterLLM,
    file_path: Path,
    code: str,
    args,
    checkpoint: Path,
    issue: str | None,
    pass_num: int,
) -> tuple[str, bool]:
    """
    Run one diagnosis+fix pass on `code`. Returns (new_code, changed).
    `issue` is None for the auto-diagnosis path, or a string for the fast path.
    """
    symbols       = []
    location_hint = ""

    if issue:
        symbols = _extract_symbols_from_issue(issue)
        print(f"\n── Issue provided — skipping diagnosis ──────────────────")
        print(f"  Issue   : {issue}")
        print(f"  Symbols : {symbols}")
    else:
        # ── try pyflakes first (fast, zero hallucination) ─────────────────────
        print(f"\n── Stage 1: Static Analysis / LLM Diagnosis (pass {pass_num}) ──")
        pf_errors  = _pyflakes_errors(code)
        num_errors = _ast_numeric_issues(code)
        all_static = pf_errors + num_errors

        if all_static:
            line_no, msg = all_static[0]
            source = "pyflakes" if pf_errors and all_static[0] in pf_errors else "ast-numeric"
            issue = msg
            print(f"  [{source}] line {line_no}: {msg}")
            print(f"  Using static error as issue — skipping LLM diagnosis")
            symbols       = _extract_symbols_from_issue(issue)
            location_hint = ""
        else:
            # no static errors → fall back to LLM diagnosis
            print(f"  [static] No numeric/pyflakes issues — running LLM diagnosis")
            t = time.perf_counter()
            dx = run_llm_diagnosis(llm, file_path, code,
                                   checkpoint=checkpoint,
                                   max_new_tokens=args.max_new_tokens)
            print(f"  Done in {time.perf_counter() - t:.1f}s")
            print(f"  Bug found  : {dx.get('bug_found')}")
            print(f"  Summary    : {dx.get('summary')}")
            print(f"  Category   : {dx.get('category')}")
            print(f"  Location   : {dx.get('location_hint') or 'unknown'}")
            print(f"  Symbols    : {dx.get('suspicious_symbols')}")

            if not dx.get("bug_found"):
                print("\n  No bug found — file looks clean.")
                return code, False

            issue         = dx.get("summary") or "Fix the bug in this file."
            symbols       = dx.get("suspicious_symbols") or []
            location_hint = dx.get("location_hint") or ""
            symbols       = symbols + _extract_symbols_from_issue(issue)

    # ── hunk extraction ───────────────────────────────────────────────────────
    print("\n── Hunk extraction ─────────────────────────────────────────")
    hunk, hunk_start, hunk_end = find_hunk(code, symbols, location_hint)
    hunk_size = hunk_end - hunk_start + 1
    print(f"  Lines {hunk_start}–{hunk_end}  ({hunk_size} lines)")

    if args.print_hunk:
        print(f"\n{hunk}\n")

    if hunk_size > MAX_HUNK_LINES:
        print(f"\n  Hunk too large ({hunk_size} lines > {MAX_HUNK_LINES}) — skipping.")
        return code, False

    # ── bugfix ────────────────────────────────────────────────────────────────
    print("\n── Bugfix (exact training format) ──────────────────────────")
    t = time.perf_counter()
    fixed_hunk = run_bugfix(llm, file_path, hunk, hunk_start,
                            issue=issue,
                            checkpoint=checkpoint,
                            max_new_tokens=args.max_new_tokens)
    print(f"  Done in {time.perf_counter() - t:.1f}s")

    if not fixed_hunk.strip():
        print("  Empty output — keeping original.")
        return code, False
    if fixed_hunk.strip() == hunk.strip():
        print("  No changes — model returned hunk unchanged.")
        return code, False

    # ── validate ──────────────────────────────────────────────────────────────
    candidate = _apply_hunk(code, fixed_hunk, hunk_start, hunk_end)
    if file_path.suffix == ".py" and not _is_valid_python(candidate):
        print("  Validation failed: not valid Python — keeping original.")
        if args.show_diff:
            print("\nRejected output:")
            print(fixed_hunk)
        return code, False
    if file_path.suffix == ".py" and not _no_new_errors(code, candidate):
        print("  Validation failed: fix introduces new errors — keeping original.")
        return code, False

    # ── diff ──────────────────────────────────────────────────────────────────
    diff    = _unified_diff(code, candidate, file_path)
    added   = sum(1 for l in diff.splitlines() if l.startswith("+") and not l.startswith("+++"))
    removed = sum(1 for l in diff.splitlines() if l.startswith("-") and not l.startswith("---"))
    print(f"  +{added} / -{removed} lines")

    if args.show_diff and diff:
        print("\n── Diff ─────────────────────────────────────────────────────")
        print(diff)

    return candidate, True


def _collect_files(inputs: list[str]) -> list[Path]:
    """Expand file paths and directories into a flat list of .py files."""
    result = []
    for raw in inputs:
        p = Path(raw).expanduser().resolve()
        if p.is_dir():
            result.extend(sorted(p.glob("**/*.py")))
        elif p.is_file():
            result.append(p)
        else:
            print(f"  [warn] Not found: {p}", file=sys.stderr)
    return result


def main() -> None:
    args       = build_parser().parse_args()
    file_paths = _collect_files(args.files)

    if not file_paths:
        print("No files found.", file=sys.stderr)
        sys.exit(1)

    checkpoint = Path(args.checkpoint).expanduser().resolve()

    print(f"Loading bugfixer: {checkpoint.name}", flush=True)
    llm = LocalAdapterLLM(config_path=args.training_config)

    for file_path in file_paths:
        if len(file_paths) > 1:
            print(f"\n{'#'*60}")
            print(f"  FILE: {file_path.name}")
            print(f"{'#'*60}")
        _fix_file(llm, file_path, args, checkpoint)


def _fix_file(llm: LocalAdapterLLM, file_path: Path, args, checkpoint: Path) -> None:
    code = file_path.read_text(encoding="utf-8")

    MAX_PASSES = 10

    if args.all and not args.issue:
        # ── multi-pass: keep fixing until pyflakes clean + LLM agrees ─────────
        total_fixes  = 0
        stall_count  = 0   # consecutive passes with no change
        for pass_num in range(1, MAX_PASSES + 1):
            print(f"\n{'='*60}")
            print(f"  PASS {pass_num}")
            print(f"{'='*60}")

            code, changed = _fix_one(llm, file_path, code, args, checkpoint,
                                     issue=None, pass_num=pass_num)
            if changed:
                total_fixes += 1
                stall_count  = 0
                if args.apply:
                    file_path.write_text(code, encoding="utf-8")
                    print(f"\n  Applied → {file_path}")
                else:
                    print("\n  Preview only — rerun with --apply to save.")
            else:
                stall_count += 1
                # stop when: no pyflakes errors AND model made no change
                remaining = _pyflakes_errors(code) + _ast_numeric_issues(code)
                if not remaining:
                    print(f"\n  Pyflakes clean. File fixed in {total_fixes} pass(es). Done.")
                    break
                if stall_count >= 2:
                    print(f"\n  Model stalled with {len(remaining)} pyflakes error(s) remaining.")
                    for ln, msg in remaining:
                        print(f"    line {ln}: {msg}")
                    print("  Use --issue to target remaining bugs manually.")
                    break
        else:
            print(f"\n  Reached max passes ({MAX_PASSES}). Stopping.")
    else:
        # ── single pass (original behaviour) ─────────────────────────────────
        code, changed = _fix_one(llm, file_path, code, args, checkpoint,
                                 issue=args.issue, pass_num=1)
        if changed:
            if args.apply:
                file_path.write_text(code, encoding="utf-8")
                print(f"\n  Applied → {file_path}")
            else:
                print("\n  Preview only — rerun with --apply to save.")


if __name__ == "__main__":
    main()
