"""
Auto fix pipeline — best combination proven from testing:
  Step 1: Bugfixer       (checkpoint-3800) — fix_refactor_pipeline (proven reliable)
  Step 2: Code styler    (checkpoint-840)  — AST chunks per function/class
  Step 3: Docs generator (checkpoint-660)  — AST chunks per function/class
  Step 4: Unit test gen  (checkpoint-1200) — from changed hunks

Why this combination:
  - Bugfixer uses fix_refactor_pipeline: diagnosis→fix, proven to catch real bugs
  - Code styler uses AST: one complete function at a time, no hallucination
  - Docs generator uses AST: one complete function at a time, adds docstrings cleanly
  - Unit tests use diff hunks: exact training format

Usage:
    python scripts/fix_pipeline.py path/to/file.py
    python scripts/fix_pipeline.py path/to/file.py --apply
    python scripts/fix_pipeline.py path/to/file.py --apply --skip-tests
    python scripts/fix_pipeline.py path/to/file.py --apply --skip-docs
"""
from __future__ import annotations

import argparse
import ast
import difflib
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from adapters.fix_refactor_pipeline import FixRefactorPipeline
from adapters.local_llm import LocalAdapterLLM
from configs import settings

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich import box
    console = Console()
except ImportError:
    print("pip install rich")
    sys.exit(1)


# ── checkpoints ───────────────────────────────────────────────────────────────

BUGFIX_CHECKPOINT   = PROJECT_ROOT / "artifacts/adapters/code/bugfixer/checkpoint-3800"
STYLER_CHECKPOINT   = PROJECT_ROOT / "artifacts/adapters/code/code_styler/checkpoint-840"
DOCS_CHECKPOINT     = PROJECT_ROOT / "artifacts/adapters/code/docs_generator/checkpoint-660"
UNITTEST_CHECKPOINT = PROJECT_ROOT / "artifacts/adapters/code/unit_test_generator/checkpoint-1200"

# ── exact system prompts from training ───────────────────────────────────────

STYLER_SYSTEM = (
    "You are a senior engineer. Improve style/readability without changing logic."
)
DOCS_SYSTEM = (
    "You are a technical writer and software engineer. "
    "Produce clear, accurate documentation."
)
UNITTEST_SYSTEM = (
    "You are an expert test engineer. "
    "Generate comprehensive unit tests for the provided implementation."
)


# ── helpers ───────────────────────────────────────────────────────────────────

def _strip_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        lines = lines[:-1]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines)
    if "Test command:" in cleaned:
        cleaned = cleaned.split("Test command:")[0].strip()
    if "```bash" in cleaned:
        cleaned = cleaned.split("```bash")[0].strip()
    return cleaned.strip()


def _unified_diff(a: str, b: str, fa: str, fb: str) -> str:
    return "".join(difflib.unified_diff(
        a.splitlines(keepends=True),
        b.splitlines(keepends=True),
        fromfile=fa, tofile=fb,
    ))


def _diff_stats(diff: str) -> tuple[int, int]:
    added = removed = 0
    for line in diff.splitlines():
        if line.startswith("+") and not line.startswith("+++"):
            added += 1
        elif line.startswith("-") and not line.startswith("---"):
            removed += 1
    return added, removed


def _show_diff(a: str, b: str, title: str, path: Path) -> None:
    diff = _unified_diff(a, b, f"{path} (before)", f"{path} (after)")
    if diff:
        console.print(Panel(diff, title=title, border_style="cyan", expand=False))
    else:
        console.print("[dim]  No changes[/dim]")


def _is_valid_python(code: str) -> bool:
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def _detect_lang(path: Path) -> str:
    return {
        ".py": "python", ".js": "javascript", ".ts": "typescript",
        ".java": "java", ".go": "go", ".rb": "ruby", ".rs": "rust",
    }.get(path.suffix.lower(), "python")


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _unload_gpu(llm: LocalAdapterLLM) -> None:
    import gc
    import torch
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    console.print("  [dim]GPU released[/dim]")


# ── AST chunks — one complete function/class at a time ───────────────────────

def _ast_chunks(code: str) -> list[tuple[str, int, int]]:
    """
    Extract (hunk_text, start_line, end_line) for each top-level
    function and class. Returns complete logical units — never cuts
    mid-function. Perfect for code styler and docs generator.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        lines = code.splitlines()
        return [(code, 1, len(lines))]

    lines = code.splitlines()
    chunks: list[tuple[str, int, int]] = []

    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        start = getattr(node, "lineno", None)
        end   = getattr(node, "end_lineno", None)
        if start is None or end is None:
            continue
        s = max(1, start - 1)
        e = min(len(lines), end)
        chunks.append(("\n".join(lines[s-1:e]), s, e))

    return chunks


def _apply_chunk(code: str, fixed: str, start: int, end: int) -> str:
    """Replace lines [start..end] (1-indexed) with fixed."""
    lines = code.splitlines()
    result = lines[:start-1] + fixed.splitlines() + lines[end-1:]
    out = "\n".join(result)
    return out + "\n" if code.endswith("\n") else out


# ── Step 1: Bugfixer — fix_refactor_pipeline (proven reliable) ───────────────

def step_bugfixer(
    file_path: Path,
    original_code: str,
    training_config: str,
    max_tokens: int,
    issue: str | None = None,
) -> str:
    console.print("\n[bold yellow]Step 1 — Bugfixer[/bold yellow]")
    console.print(f"  Checkpoint : {BUGFIX_CHECKPOINT.name}")
    console.print("  Using fix_refactor_pipeline (diagnosis → fix)")

    pipeline = FixRefactorPipeline(
        config_path=training_config,
        bugfix_adapter_path=str(BUGFIX_CHECKPOINT),
    )

    t = time.perf_counter()
    try:
        result = pipeline.run_on_file(
            file_path,
            issue=issue,
            apply=False,
            include_refactor=False,
            bugfix_max_new_tokens=max_tokens,
        )
    except Exception as exc:
        console.print(f"  [red]Bugfixer error: {exc}[/red]")
        console.print("  [yellow]Keeping original[/yellow]")
        return original_code

    console.print(f"  Done in {time.perf_counter() - t:.1f}s")
    console.print(f"  Diagnosis : {result.diagnosis.summary}")
    console.print(f"  Category  : {result.diagnosis.category}")
    console.print(f"  Location  : {result.diagnosis.location_hint or 'unknown'}")

    if result.changed:
        added, removed = result.final_diff_stats()
        console.print(f"  [green]+{added}[/green] [red]-{removed}[/red] lines changed")
        _show_diff(original_code, result.final_code, "Bugfixer diff", file_path)
        return result.final_code
    else:
        console.print("  [green]No bugs found — file looks clean[/green]")
        return original_code


# ── Step 2: Code styler — AST chunks per function/class ──────────────────────

def step_code_styler(
    file_path: Path,
    fixed_code: str,
    llm: LocalAdapterLLM,
    max_tokens: int,
) -> str:
    console.print("\n[bold yellow]Step 2 — Code Styler[/bold yellow]")
    console.print(f"  Checkpoint : {STYLER_CHECKPOINT.name}")

    lang    = _detect_lang(file_path)
    rel     = _rel(file_path)
    subject = f"style and readability improvements in {file_path.name}"
    chunks  = _ast_chunks(fixed_code)
    console.print(f"  Styling {len(chunks)} functions/classes")

    current = fixed_code
    changed = 0

    for hunk_text, start, end in chunks:
        # exact training prompt shape for code_styler
        user_prompt = (
            f"Refactor/style cleanup requested.\n"
            f"Commit context: {subject}\n\n"
            f"Rewrite without changing behavior:\n"
            f"```{lang}\n{hunk_text}\n```"
        )

        output = llm.generate(
            [
                {"role": "system", "content": STYLER_SYSTEM},
                {"role": "user",   "content": user_prompt},
            ],
            adapter_name="code_styler",
            adapter_path=STYLER_CHECKPOINT,
            max_new_tokens=max_tokens,
        )

        styled = _strip_fences(output)
        if not styled.strip():
            continue

        # Safety: reject if too different
        hl = len(hunk_text.splitlines())
        sl = len(styled.splitlines())
        if sl > hl * 2 and sl < hl * 0.4:
            continue

        candidate = _apply_chunk(current, styled, start, end)
        if lang == "python" and not _is_valid_python(candidate):
            continue

        d = _unified_diff(hunk_text, styled, "", "")
        a, r = _diff_stats(d)
        if a == 0 and r == 0:
            continue

        current = candidate
        changed += 1

    if changed == 0:
        console.print("  [dim]No style changes[/dim]")
    else:
        console.print(f"  Improved [green]{changed}[/green] functions/classes")
        _show_diff(fixed_code, current, "Code Styler diff", file_path)

    return current


# ── Step 3: Docs generator — AST chunks per function/class ───────────────────

def step_docs_generator(
    file_path: Path,
    styled_code: str,
    llm: LocalAdapterLLM,
    max_tokens: int,
) -> str:
    console.print("\n[bold yellow]Step 3 — Docs Generator[/bold yellow]")
    console.print(f"  Checkpoint : {DOCS_CHECKPOINT.name}")

    lang    = _detect_lang(file_path)
    rel     = _rel(file_path)
    subject = f"add inline documentation and docstrings in {file_path.name}"
    chunks  = _ast_chunks(styled_code)
    console.print(f"  Documenting {len(chunks)} functions/classes")

    current = styled_code
    changed = 0

    for hunk_text, start, end in chunks:
        # exact training prompt shape for docs_generator
        user_prompt = (
            f"Task: improve or add inline code documentation/docstring.\n"
            f"Commit context: {subject}\n\n"
            f"File: {rel}\n"
            f"Current code region:\n"
            f"```{lang}\n{hunk_text}\n```"
        )

        output = llm.generate(
            [
                {"role": "system", "content": DOCS_SYSTEM},
                {"role": "user",   "content": user_prompt},
            ],
            adapter_name="docs_generator",
            adapter_path=DOCS_CHECKPOINT,
            max_new_tokens=max_tokens,
        )

        documented = _strip_fences(output)
        if not documented.strip():
            continue

        hl = len(hunk_text.splitlines())
        dl = len(documented.splitlines())
        if dl > hl * 3 or dl < hl * 0.4:
            continue

        candidate = _apply_chunk(current, documented, start, end)
        if lang == "python" and not _is_valid_python(candidate):
            continue

        d = _unified_diff(hunk_text, documented, "", "")
        a, r = _diff_stats(d)
        if a == 0 and r == 0:
            continue

        current = candidate
        changed += 1

    if changed == 0:
        console.print("  [dim]No doc changes[/dim]")
    else:
        console.print(f"  Documented [green]{changed}[/green] functions/classes")
        _show_diff(styled_code, current, "Docs diff", file_path)

    return current


# ── Step 4: Unit test generator ──────────────────────────────────────────────

def step_unit_tests(
    file_path: Path,
    final_code: str,
    original_code: str,
    llm: LocalAdapterLLM,
    max_tokens: int,
    apply: bool,
) -> None:
    console.print("\n[bold yellow]Step 4 — Unit Test Generator[/bold yellow]")
    console.print(f"  Checkpoint : {UNITTEST_CHECKPOINT.name}")

    lang    = _detect_lang(file_path)
    rel     = _rel(file_path)
    subject = f"bug fixes in {file_path.name}"

    # Build implementation snippets from changed hunks — exact training format
    diff_text = _unified_diff(original_code, final_code, "original", "final")
    snippets: list[str] = []
    cur_header = ""
    cur_lines: list[str] = []

    for line in diff_text.splitlines():
        if line.startswith("@@"):
            if cur_header and cur_lines:
                after = [l[1:] for l in cur_lines if l.startswith("+")]
                if after:
                    snippets.append(
                        f"Implementation snippet {len(snippets)+1} ({cur_header}):\n"
                        f"```{lang}\n" + "\n".join(after) + "\n```"
                    )
            cur_header = line
            cur_lines  = []
        elif not line.startswith(("---", "+++")):
            cur_lines.append(line)

    if cur_header and cur_lines:
        after = [l[1:] for l in cur_lines if l.startswith("+")]
        if after:
            snippets.append(
                f"Implementation snippet {len(snippets)+1} ({cur_header}):\n"
                f"```{lang}\n" + "\n".join(after) + "\n```"
            )

    if not snippets:
        snippets = [
            f"Implementation snippet 1 (@@ full file @@):\n"
            f"```{lang}\n{final_code}\n```"
        ]

    # exact training prompt shape for unit_test_generator
    user_prompt = (
        f"Task: write tests covering the implementation change.\n"
        f"Commit context: {subject}\n\n"
        f"Implementation file: {rel}\n"
        + "\n\n".join(snippets[:3])
    )

    t = time.perf_counter()
    output = llm.generate(
        [
            {"role": "system", "content": UNITTEST_SYSTEM},
            {"role": "user",   "content": user_prompt},
        ],
        adapter_name="unit_test_generator",
        adapter_path=UNITTEST_CHECKPOINT,
        max_new_tokens=max_tokens,
    )
    console.print(f"  Done in {time.perf_counter() - t:.1f}s")

    test_code = _strip_fences(output)
    test_file = file_path.parent / f"test_{file_path.name}"

    if apply:
        test_file.write_text(test_code, encoding="utf-8")
        console.print(f"  [green]Tests written to {test_file}[/green]")
    else:
        console.print(f"  [dim]Preview — would write to {test_file}[/dim]")

    console.print(Panel(
        test_code[:2000] + ("..." if len(test_code) > 2000 else ""),
        title="Generated tests (preview)", border_style="green", expand=False,
    ))


# ── summary ───────────────────────────────────────────────────────────────────

def _print_summary(
    path: Path,
    original: str,
    after_bugfix: str,
    after_styler: str,
    after_docs: str,
    applied: bool,
) -> None:
    console.rule("[bold green]Pipeline Summary[/bold green]")
    table = Table(box=box.ROUNDED, show_header=True, header_style="bold magenta")
    table.add_column("Step",    style="cyan",  width=18)
    table.add_column("Changed", style="white", width=10)
    table.add_column("+Lines",  style="green", width=8)
    table.add_column("-Lines",  style="red",   width=8)

    def row(label: str, before: str, after: str) -> None:
        changed = before != after
        a, r = _diff_stats(_unified_diff(before, after, "", ""))
        table.add_row(
            label,
            "[green]yes[/green]" if changed else "[dim]no[/dim]",
            str(a) if a else "—",
            str(r) if r else "—",
        )

    row("Bugfixer",       original,     after_bugfix)
    row("Code styler",    after_bugfix, after_styler)
    row("Docs generator", after_styler, after_docs)
    console.print(table)
    console.print(f"  File    : {path}")
    console.print(
        f"  Applied : "
        f"{'[green]yes[/green]' if applied else '[yellow]preview — rerun with --apply[/yellow]'}"
    )


# ── CLI ───────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Auto fix pipeline: bugfixer → code styler → docs → unit tests"
    )
    p.add_argument("file")
    p.add_argument("--apply",           action="store_true")
    p.add_argument("--issue",           default=None,
                   help="What the developer noticed — guides the bugfixer to the right area")
    p.add_argument("--max-new-tokens",  type=int, default=4096)
    p.add_argument("--training-config", default=str(settings.local_generation.config_path))
    p.add_argument("--skip-tests",      action="store_true")
    p.add_argument("--skip-docs",       action="store_true")
    return p


def main() -> None:
    args = build_parser().parse_args()

    file_path = Path(args.file).expanduser().resolve()
    if not file_path.exists():
        console.print(f"[red]File not found: {file_path}[/red]")
        sys.exit(1)

    console.rule("[bold cyan]Auto Fix Pipeline[/bold cyan]")
    console.print(f"  File : {file_path}")
    console.print(f"  Mode : {'[green]APPLY[/green]' if args.apply else '[yellow]PREVIEW[/yellow]'}\n")

    original_code = file_path.read_text(encoding="utf-8")

    # ── Step 1: Bugfixer (fix_refactor_pipeline) ──────────────────────────────
    after_bugfix = step_bugfixer(
        file_path=file_path,
        original_code=original_code,
        training_config=args.training_config,
        max_tokens=args.max_new_tokens,
        issue=args.issue,
    )

    # ── Step 2: Code styler (AST chunks) ─────────────────────────────────────
    console.print("\n  Loading code styler model...")
    llm = LocalAdapterLLM(config_path=args.training_config)
    after_styler = step_code_styler(
        file_path=file_path,
        fixed_code=after_bugfix,
        llm=llm,
        max_tokens=args.max_new_tokens,
    )
    _unload_gpu(llm)

    # ── Step 3: Docs generator (AST chunks) ──────────────────────────────────
    after_docs = after_styler
    if not args.skip_docs:
        if DOCS_CHECKPOINT.exists():
            console.print("\n  Loading docs generator model...")
            llm = LocalAdapterLLM(config_path=args.training_config)
            after_docs = step_docs_generator(
                file_path=file_path,
                styled_code=after_styler,
                llm=llm,
                max_tokens=args.max_new_tokens,
            )
            _unload_gpu(llm)
        else:
            console.print(f"\n  [yellow]Docs checkpoint not found — skipping[/yellow]")

    # ── Apply ─────────────────────────────────────────────────────────────────
    if args.apply:
        file_path.write_text(after_docs, encoding="utf-8")
        console.print(f"\n[bold green]✓ File updated: {file_path}[/bold green]")
    else:
        console.print(f"\n[yellow]Preview only — run with --apply to save[/yellow]")

    # ── Step 4: Unit tests ────────────────────────────────────────────────────
    if not args.skip_tests:
        console.print("\n  Loading unit test model...")
        llm = LocalAdapterLLM(config_path=args.training_config)
        step_unit_tests(
            file_path=file_path,
            final_code=after_docs,
            original_code=original_code,
            llm=llm,
            max_tokens=args.max_new_tokens,
            apply=args.apply,
        )
        _unload_gpu(llm)

    # ── Summary ───────────────────────────────────────────────────────────────
    console.print()
    _print_summary(
        path=file_path,
        original=original_code,
        after_bugfix=after_bugfix,
        after_styler=after_styler,
        after_docs=after_docs,
        applied=args.apply,
    )


if __name__ == "__main__":
    main()