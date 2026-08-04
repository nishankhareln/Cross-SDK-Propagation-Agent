"""
run_styler.py — Hunk-level code style improver using the exact training format.

Training format (code_styler.jsonl):
  System : "You are a senior engineer. Improve style/readability without changing logic."
  User   : "Refactor/style cleanup requested.
            Commit context: {context}

            Rewrite without changing behavior:
            ```python
            {hunk}
            ```"

Usage:
  # Style a specific function/class by name
  python scripts/run_styler.py file.py --func my_function --show-diff --apply

  # Style every function/class in a file
  python scripts/run_styler.py file.py --all --show-diff --apply

  # Style all .py files in a directory
  python scripts/run_styler.py src/ --all --show-diff --apply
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

from adapters.local_llm import LocalAdapterLLM
from configs import settings
from retrieval.embedder import Embedder
from vectordb.client import get_db_client
from vectordb.schema import CODE_COLLECTION

# ── constants ─────────────────────────────────────────────────────────────────

DEFAULT_CHECKPOINT = PROJECT_ROOT / "artifacts/adapters/code/code_styler"
MAX_HUNK_LINES     = 80   # skip hunks larger than this

# ── exact training system prompt ──────────────────────────────────────────────

STYLE_SYSTEM = "You are a senior engineer. Improve style/readability without changing logic."

DEFAULT_CONTEXT = "Chore: style and readability improvements"

# ── RAG retrieval ─────────────────────────────────────────────────────────────

_embedder: Embedder | None = None

def _get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        _embedder = Embedder()
    return _embedder


def _retrieve_style_context(hunk: str, top_k: int = 6) -> str:
    """
    Embed the hunk and retrieve top-k most similar code chunks from Qdrant.
    Returns a formatted string of examples to inject into the model prompt.
    """
    try:
        embedder = _get_embedder()
        vector   = embedder.embed(hunk).tolist()
        db       = get_db_client()

        results = db.search(
            collection_name=CODE_COLLECTION,
            query_vector=vector,
            limit=top_k,
            with_payload=True,
        )

        if not results:
            return ""

        examples = []
        for i, hit in enumerate(results, 1):
            payload   = hit.payload or {}
            text      = payload.get("text", "").strip()
            source    = payload.get("source_file", "unknown")
            func_name = payload.get("function_name") or payload.get("class_name", "")
            if not text:
                continue
            label = f"{source}" + (f" — {func_name}" if func_name else "")
            examples.append(
                f"Example {i} ({label}):\n```python\n{text}\n```"
            )

        if not examples:
            return ""

        header = "Here are similar well-styled code examples from this codebase for reference:\n\n"
        return header + "\n\n".join(examples) + "\n\n"

    except Exception as e:
        print(f"  [rag] Retrieval failed: {e} — proceeding without context")
        return ""


# ── helpers ───────────────────────────────────────────────────────────────────

def _is_valid_python(code: str) -> bool:
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def _unified_diff(original: str, fixed: str, path: Path) -> str:
    return "".join(difflib.unified_diff(
        original.splitlines(keepends=True),
        fixed.splitlines(keepends=True),
        fromfile=f"{path} (before)",
        tofile=f"{path} (after)",
    ))


def _apply_hunk(code: str, styled_hunk: str, start: int, end: int) -> str:
    lines  = code.splitlines()
    result = lines[:start - 1] + styled_hunk.splitlines() + lines[end:]
    out    = "\n".join(result)
    return out + "\n" if code.endswith("\n") else out


def _strip_output(text: str) -> str:
    """Strip ```python fences from model output."""
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines)
    return text.strip()


def _extract_hunks(code: str) -> list[tuple[str, int, int, str]]:
    """
    Parse file into AST and return only TOP-LEVEL functions and classes.
    Skips methods inside classes to avoid extracting invalid standalone hunks.
    Returns list of (hunk_text, start_line, end_line, node_name).
    """
    hunks = []
    try:
        tree  = ast.parse(code)
        lines = code.splitlines()
        # only iterate direct children of the module — top-level nodes only
        for node in ast.iter_child_nodes(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                s = node.lineno
                e = node.end_lineno
                if (e - s + 1) <= MAX_HUNK_LINES:
                    hunks.append(("\n".join(lines[s - 1:e]), s, e, node.name))
    except SyntaxError:
        pass
    return sorted(hunks, key=lambda x: x[1])


# ── core style pass ───────────────────────────────────────────────────────────

def run_style(
    llm: LocalAdapterLLM,
    file_path: Path,
    hunk: str,
    context: str,
    checkpoint: Path,
    max_new_tokens: int,
    use_rag: bool = True,
) -> str:
    rag_context = _retrieve_style_context(hunk) if use_rag else ""
    if rag_context:
        print(f"  [rag] Injecting style context from Qdrant")

    user_prompt = (
        f"Refactor/style cleanup requested.\n"
        f"Commit context: {context}\n\n"
        f"{rag_context}"
        f"Rewrite without changing behavior:\n"
        f"```python\n{hunk}\n```"
    )
    raw = llm.generate(
        [
            {"role": "system", "content": STYLE_SYSTEM},
            {"role": "user",   "content": user_prompt},
        ],
        adapter_name="code_styler",
        adapter_path=checkpoint,
        max_new_tokens=max_new_tokens,
    )
    return _strip_output(raw)


# ── process one hunk ──────────────────────────────────────────────────────────

def _style_one_hunk(
    llm: LocalAdapterLLM,
    file_path: Path,
    code: str,
    hunk: str,
    hunk_start: int,
    hunk_end: int,
    node_name: str,
    args,
    checkpoint: Path,
) -> tuple[str, bool]:
    """Style a single hunk. Returns (new_code, changed)."""
    hunk_size = hunk_end - hunk_start + 1
    print(f"\n── Styling: {node_name}  (lines {hunk_start}–{hunk_end}, {hunk_size} lines) ──")

    t = time.perf_counter()
    styled = run_style(llm, file_path, hunk,
                       context=args.context,
                       checkpoint=checkpoint,
                       max_new_tokens=args.max_new_tokens,
                       use_rag=not args.no_rag)
    print(f"  Done in {time.perf_counter() - t:.1f}s")

    if not styled.strip():
        print("  Empty output — keeping original.")
        return code, False
    if styled.strip() == hunk.strip():
        print("  No changes — already clean.")
        return code, False

    candidate = _apply_hunk(code, styled, hunk_start, hunk_end)
    if not _is_valid_python(candidate):
        print("  Validation failed: not valid Python — keeping original.")
        return code, False

    diff    = _unified_diff(code, candidate, file_path)
    added   = sum(1 for l in diff.splitlines() if l.startswith("+") and not l.startswith("+++"))
    removed = sum(1 for l in diff.splitlines() if l.startswith("-") and not l.startswith("---"))
    print(f"  +{added} / -{removed} lines")

    if args.show_diff and diff:
        print(f"\n── Diff: {node_name} ────────────────────────────────────────")
        print(diff)

    return candidate, True


# ── cli ───────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Hunk-level code style improver — exact training format.\n"
            "Processes file function/class by function/class.\n"
            "Use --func to target one symbol, --all to process entire file."
        )
    )
    p.add_argument("files",       nargs="+", help="File(s) or directory to style")
    p.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    p.add_argument("--func",       default=None,
                   help="Name of specific function or class to style")
    p.add_argument("--all",        action="store_true",
                   help="Style every function/class in the file")
    p.add_argument("--context",    default=DEFAULT_CONTEXT,
                   help="Commit context message passed to the model")
    p.add_argument("--apply",      action="store_true", help="Write styled code to disk")
    p.add_argument("--show-diff",  action="store_true", help="Print unified diff")
    p.add_argument("--no-rag",     action="store_true", help="Disable Qdrant RAG retrieval")
    p.add_argument("--training-config", default=str(settings.local_generation.config_path))
    p.add_argument("--max-new-tokens",  type=int,
                   default=settings.local_generation.max_new_tokens)
    return p


def _collect_files(inputs: list[str]) -> list[Path]:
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


def _style_file(llm: LocalAdapterLLM, file_path: Path, args, checkpoint: Path) -> None:
    code   = file_path.read_text(encoding="utf-8")
    hunks  = _extract_hunks(code)

    if not hunks:
        print(f"  No functions/classes found in {file_path.name}")
        return

    # filter by --func if given
    if args.func:
        hunks = [h for h in hunks if h[3] == args.func]
        if not hunks:
            print(f"  Function/class '{args.func}' not found in {file_path.name}")
            return
    elif not args.all:
        print("  Use --func <name> to target one symbol or --all to style everything.")
        return

    total_changed = 0
    processed     = set()

    while True:
        # re-extract after every change so line numbers stay accurate
        current_hunks = _extract_hunks(code)
        if args.func:
            current_hunks = [h for h in current_hunks if h[3] == args.func]

        # find next unprocessed hunk
        remaining = [h for h in current_hunks if h[3] not in processed]
        if not remaining:
            break

        hunk_text, hunk_start, hunk_end, node_name = remaining[0]
        processed.add(node_name)

        code, changed = _style_one_hunk(
            llm, file_path, code, hunk_text, hunk_start, hunk_end, node_name, args, checkpoint
        )
        if changed:
            total_changed += 1

    if total_changed:
        if args.apply:
            file_path.write_text(code, encoding="utf-8")
            print(f"\n  Applied {total_changed} style change(s) → {file_path}")
        else:
            print(f"\n  {total_changed} change(s) — rerun with --apply to save.")
    else:
        print(f"\n  No style changes needed in {file_path.name}")


def main() -> None:
    args       = build_parser().parse_args()
    file_paths = _collect_files(args.files)

    if not file_paths:
        print("No files found.", file=sys.stderr)
        sys.exit(1)

    checkpoint = Path(args.checkpoint).expanduser().resolve()

    print(f"Loading styler: {checkpoint.name}", flush=True)
    llm = LocalAdapterLLM(config_path=args.training_config)

    for file_path in file_paths:
        if len(file_paths) > 1:
            print(f"\n{'#'*60}")
            print(f"  FILE: {file_path.name}")
            print(f"{'#'*60}")
        _style_file(llm, file_path, args, checkpoint)


if __name__ == "__main__":
    main()
