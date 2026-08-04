"""Interactive bugfixer with folder browser, file selection, and clear change reporting."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.tree import Tree
    from rich.prompt import Prompt, Confirm
    from rich.progress import Progress, SpinnerColumn, TextColumn
    from rich import box
except ImportError:
    print("Install rich for better UI: pip install rich")
    sys.exit(1)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from adapters.fix_refactor_pipeline import DEFAULT_MAX_FILE_BYTES, FixRefactorPipeline
from configs import settings

console = Console()


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def ask_folder() -> Optional[Path]:
    """
    Interactively ask the user for a folder to scan.
    Returns a resolved Path, or None if the user wants to quit.
    """
    console.print("\n" + "─" * 60)
    console.print("[bold cyan]📂  Which folder do you want to scan?[/bold cyan]")
    console.print("   [dim](Enter an absolute or relative path, or 'q' to quit)[/dim]\n")

    while True:
        raw = Prompt.ask("[bold]Folder path[/bold]").strip()

        if raw.lower() in {"q", "quit", "exit"}:
            return None

        path = Path(raw).expanduser().resolve()

        if not path.exists():
            console.print(f"[red]❌  Path not found: {path}[/red]")
            continue
        if not path.is_dir():
            console.print(f"[red]❌  Not a directory: {path}[/red]")
            continue

        return path


def show_repo_structure(repo_root: Path, max_depth: int = 3) -> None:
    """Print a compact tree of the repository."""
    console.print(f"\n[bold cyan]📁  Repository Structure:[/bold cyan] {repo_root}\n")

    def _build(path: Path, depth: int = 0) -> Tree:
        tree = Tree(f"📦 [bold]{path.name}[/bold]" if depth == 0 else path.name)
        if depth >= max_depth:
            return tree
        skip = {".git", "__pycache__", ".venv", "node_modules", ".pytest_cache", "dist", "build"}
        try:
            items = sorted(path.iterdir(), key=lambda x: (not x.is_dir(), x.name))
            items = [i for i in items if i.name not in skip and not i.name.startswith(".")]
            for item in items[:20]:
                if item.is_dir():
                    subtree = _build(item, depth + 1)
                    tree.add(subtree)
                else:
                    tree.add(f"📄 {item.name}")
            if len(items) > 20:
                tree.add(f"[dim]… and {len(items) - 20} more items[/dim]")
        except PermissionError:
            pass
        return tree

    console.print(_build(repo_root))


# ─────────────────────────────────────────────────────────────────────────────
# Main class
# ─────────────────────────────────────────────────────────────────────────────

class InteractiveBugfixer:
    """Interactive bugfixer with folder browser and user-guided file selection."""

    def __init__(
        self,
        config_path: str,
        bugfix_checkpoint: Optional[str] = None,
        refactor_checkpoint: Optional[str] = None,
        with_refactor: bool = False,
    ):
        self.pipeline = FixRefactorPipeline(
            config_path=config_path,
            bugfix_adapter_path=bugfix_checkpoint,
            refactor_adapter_path=refactor_checkpoint,
        )
        self.with_refactor = with_refactor

    # ── scanning ──────────────────────────────────────────────────────────────

    def scan_for_candidates(
        self,
        repo_root: Path,
        extensions: list[str],
        exclude_globs: list[str],
        max_file_bytes: int,
        include_tests: bool,
        include_hidden: bool,
        all_supported: bool,
    ) -> list:
        console.print("\n[bold yellow]🔍  Scanning for bug candidates…[/bold yellow]")

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
            transient=True,
        ) as progress:
            progress.add_task("Analyzing files…", total=None)
            repo_run = self.pipeline.run_on_repository(
                repo_root,
                max_candidates=0,
                max_file_bytes=max_file_bytes,
                include_tests=include_tests,
                include_hidden=include_hidden,
                extensions=extensions,
                exclude_globs=exclude_globs,
                all_supported_files=all_supported,
                plan_only=True,
            )

        return repo_run.candidates

    # ── display ───────────────────────────────────────────────────────────────

    def display_candidates(self, candidates: list) -> None:
        if not candidates:
            console.print("[yellow]⚠️   No bug candidates detected in this folder.[/yellow]")
            return

        console.print(f"\n[bold green]✨  Found {len(candidates)} potential bug file(s)[/bold green]\n")

        table = Table(
            title="Bug Candidates (sorted by risk)",
            box=box.ROUNDED,
            show_header=True,
            header_style="bold magenta",
        )
        table.add_column("#",        style="cyan",   width=4)
        table.add_column("File",     style="green",  width=52)
        table.add_column("Language", style="blue",   width=10)

        for idx, c in enumerate(candidates, 1):
            table.add_row(
                str(idx),
                str(c.relative_path),
                c.language,
            )

        console.print(table)

    # ── file selection ────────────────────────────────────────────────────────

    def select_files(self, candidates: list, repo_root: Path) -> list[Path]:
        console.print("[bold cyan]👇  Select files to process:[/bold cyan]")
        console.print("   [dim](Numbers separated by spaces, e.g. '1 3 5', or 'all')[/dim]\n")

        while True:
            raw = Prompt.ask("[bold]Files to fix[/bold]", default="all").strip().lower()
            if raw == "all":
                return [repo_root / c.relative_path for c in candidates]
            try:
                indices = [int(x) - 1 for x in raw.split()]
                if all(0 <= i < len(candidates) for i in indices):
                    return [repo_root / candidates[i].relative_path for i in indices]
                console.print("[red]Some numbers are out of range. Try again.[/red]")
            except ValueError:
                console.print("[red]Invalid input — use numbers or 'all'.[/red]")

    # ── processing ────────────────────────────────────────────────────────────

    def process_files(
        self,
        repo_root: Path,
        candidates: list,
        files_to_process: list[Path],
        issue: Optional[str],
        bugfix_max_tokens: int,
        refactor_max_tokens: int,
    ) -> list[dict]:
        """
        Run the bugfixer on each selected file.
        Returns a list of result dicts for the final summary table.
        """
        console.print(f"\n[bold cyan]⚙️   Processing {len(files_to_process)} file(s)…[/bold cyan]\n")
        summary: list[dict] = []

        for file_path in files_to_process:
            relative = file_path.relative_to(repo_root)
            candidate = next(
                (c for c in candidates if c.relative_path == str(relative)), None
            )

            if not candidate:
                console.print(f"[yellow]Skipping {relative} — not in candidate list.[/yellow]")
                summary.append({
                    "file":    str(relative),
                    "status":  "skipped",
                    "bug_type": "—",
                    "what_fixed": "Not in candidate list",
                    "added":   0,
                    "removed": 0,
                    "applied": "—",
                })
                continue

            console.rule(f"[bold blue]{relative}[/bold blue]")

            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=console,
                transient=True,
            ) as progress:
                progress.add_task("Running bugfixer model…", total=None)

                try:
                    result = self.pipeline.run_on_file(
                        file_path,
                        issue=issue,
                        apply=False,
                        include_refactor=self.with_refactor,
                        bugfix_max_new_tokens=bugfix_max_tokens,
                        refactor_max_new_tokens=refactor_max_tokens,
                    )
                except Exception as exc:
                    result = None
                    pipeline_error = str(exc)
                else:
                    pipeline_error = None

            if pipeline_error:
                console.print(f"[red]Pipeline error: {pipeline_error}[/red]")
                summary.append({
                    "file":      str(relative),
                    "status":    "error",
                    "bug_type":  "—",
                    "what_fixed": pipeline_error[:60],
                    "added":     0,
                    "removed":   0,
                    "applied":   "✗",
                })
                continue

            # ── diagnosis ──────────────────────────────────────────────────
            bug_type   = "unknown"
            what_fixed = "No diagnosis available"

            if result and result.diagnosis:
                dx = result.diagnosis
                bug_type   = dx.category or "unknown"
                what_fixed = dx.summary   or "No summary"

                console.print(f"\n[bold yellow]📋  Diagnosis[/bold yellow]")
                console.print(f"   [bold]Bug type :[/bold] [cyan]{bug_type}[/cyan]")
                console.print(f"   [bold]Summary  :[/bold] {what_fixed}")
                if dx.location_hint:
                    console.print(f"   [bold]Location :[/bold] [magenta]{dx.location_hint}[/magenta]")
            else:
                console.print("[dim]No structured diagnosis returned by model.[/dim]")

            # ── no change ───────────────────────────────────────────────────
            if not (result and result.changed):
                console.print("[green]✓  Model found no changes necessary.[/green]")
                summary.append({
                    "file":      str(relative),
                    "status":    "clean",
                    "bug_type":  bug_type,
                    "what_fixed": what_fixed,
                    "added":     0,
                    "removed":   0,
                    "applied":   "N/A",
                })
                continue

            # ── show diff ───────────────────────────────────────────────────
            added, removed = result.final_diff_stats()
            console.print(
                f"\n[bold green]📊  Changes:[/bold green] "
                f"[green]+{added} lines[/green]  [red]-{removed} lines[/red]"
            )
            console.print("\n[bold cyan]Code diff:[/bold cyan]")
            console.print(
                Panel(
                    result.final_diff,
                    expand=False,
                    title="Diff",
                    border_style="cyan",
                )
            )

            # ── confirm ─────────────────────────────────────────────────────
            applied = False
            if Confirm.ask("\n[bold]✅  Apply this fix?[/bold]", default=True):
                file_path.write_bytes(result.final_code.encode("utf-8"))
                console.print("[bold green]✓  Fix applied![/bold green]")
                applied = True
            else:
                console.print("[yellow]⊘  Fix skipped.[/yellow]")

            summary.append({
                "file":      str(relative),
                "status":    "fixed" if applied else "skipped",
                "bug_type":  bug_type,
                "what_fixed": what_fixed,
                "added":     added,
                "removed":   removed,
                "applied":   "✓" if applied else "⊘",
            })

        return summary

    # ── summary table ─────────────────────────────────────────────────────────

    @staticmethod
    def print_summary(summary: list[dict], repo_root: Path) -> None:
        if not summary:
            return

        console.print(f"\n\n{'═' * 70}")
        console.print(f"[bold green]📋  Fix Summary — {repo_root}[/bold green]")
        console.print(f"{'═' * 70}\n")

        table = Table(
            box=box.ROUNDED,
            show_header=True,
            header_style="bold magenta",
            show_lines=True,
        )
        table.add_column("File",         style="green",  width=36)
        table.add_column("Bug Type",     style="cyan",   width=14)
        table.add_column("What Was Fixed / Status", style="white", width=38)
        table.add_column("+Lines",       style="green",  width=7)
        table.add_column("-Lines",       style="red",    width=7)
        table.add_column("Applied",      style="yellow", width=8)

        for r in summary:
            # Colour the status badge
            applied_cell = r["applied"]
            if applied_cell == "✓":
                applied_cell = "[bold green]✓[/bold green]"
            elif applied_cell == "⊘":
                applied_cell = "[bold yellow]⊘[/bold yellow]"
            elif applied_cell == "✗":
                applied_cell = "[bold red]✗[/bold red]"

            table.add_row(
                r["file"],
                r["bug_type"],
                r["what_fixed"][:60] + ("…" if len(r["what_fixed"]) > 60 else ""),
                str(r["added"])   if r["added"]   else "—",
                str(r["removed"]) if r["removed"] else "—",
                applied_cell,
            )

        console.print(table)

        # Quick stats
        total   = len(summary)
        fixed   = sum(1 for r in summary if r["status"] == "fixed")
        skipped = sum(1 for r in summary if r["status"] == "skipped")
        clean   = sum(1 for r in summary if r["status"] == "clean")
        errors  = sum(1 for r in summary if r["status"] == "error")

        console.print(
            f"\n[bold]Total:[/bold] {total}  "
            f"[green]Fixed: {fixed}[/green]  "
            f"[yellow]Skipped: {skipped}[/yellow]  "
            f"[blue]Clean: {clean}[/blue]  "
            f"[red]Errors: {errors}[/red]\n"
        )

    # ── top-level run loop ────────────────────────────────────────────────────

    def run(
        self,
        initial_repo: Optional[Path] = None,
        issue: Optional[str] = None,
        extensions: list[str] | None = None,
        exclude_globs: list[str] | None = None,
        max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
        include_tests: bool = False,
        include_hidden: bool = False,
        all_supported: bool = False,
        bugfix_max_tokens: int = 2048,
        refactor_max_tokens: int = 2048,
    ) -> None:
        extensions    = extensions    or []
        exclude_globs = exclude_globs or []

        repo_root = initial_repo  # may be None → ask first

        while True:
            # ── 1. choose folder ─────────────────────────────────────────────
            if repo_root is None:
                repo_root = ask_folder()
                if repo_root is None:
                    console.print("\n[yellow]👋  Goodbye![/yellow]\n")
                    break

            # ── 2. show structure ────────────────────────────────────────────
            show_repo_structure(repo_root)

            # ── 3. scan ──────────────────────────────────────────────────────
            candidates = self.scan_for_candidates(
                repo_root      = repo_root,
                extensions     = extensions,
                exclude_globs  = exclude_globs,
                max_file_bytes = max_file_bytes,
                include_tests  = include_tests,
                include_hidden = include_hidden,
                all_supported  = all_supported,
            )

            # ── 4. display ───────────────────────────────────────────────────
            self.display_candidates(candidates)

            if not candidates:
                console.print("[yellow]Nothing to process in this folder.[/yellow]")
            else:
                # ── 5. select files ──────────────────────────────────────────
                files_to_process = self.select_files(candidates, repo_root)

                if not files_to_process:
                    console.print("[yellow]No files selected.[/yellow]")
                else:
                    # ── 6. process ───────────────────────────────────────────
                    summary = self.process_files(
                        repo_root        = repo_root,
                        candidates       = candidates,
                        files_to_process = files_to_process,
                        issue            = issue,
                        bugfix_max_tokens  = bugfix_max_tokens,
                        refactor_max_tokens= refactor_max_tokens,
                    )

                    # ── 7. summary table ─────────────────────────────────────
                    self.print_summary(summary, repo_root)

            # ── 8. ask for another folder ────────────────────────────────────
            console.print("\n" + "─" * 60)
            if Confirm.ask(
                "[bold cyan]🔄  Scan another folder?[/bold cyan]",
                default=True,
            ):
                repo_root = None   # will call ask_folder() at top of loop
            else:
                console.print("\n[bold green]✓  All done![/bold green]\n")
                break


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Interactive bugfixer: scan, select, and fix bugs in your repository",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Start with a specific folder
  python bug_fixer.py ~/multimodal_rag/testing/localstack_bugfix_eval

  # Start without a folder (will prompt you)
  python bug_fixer.py

  # Python files only, with refactoring
  python bug_fixer.py ~/my-project --extension py --with-refactor
        """,
    )

    parser.add_argument(
        "repo",
        nargs="?",                    # optional — will prompt if omitted
        help="Path to repository root (optional — prompted interactively if omitted)",
    )
    parser.add_argument("--issue", help="Shared bug instruction for every file")
    parser.add_argument(
        "--training-config",
        default=str(settings.local_generation.config_path),
        help="Fine-tuning config to resolve base model / adapter directories",
    )
    parser.add_argument(
        "--bugfix-checkpoint",
        help="Optional explicit checkpoint or merged-model directory for bugfixer",
    )
    parser.add_argument("--refactor-checkpoint", help="Checkpoint for refactor stage")
    parser.add_argument("--with-refactor", action="store_true",
                        help="Run refactoring after bugfix succeeds")
    parser.add_argument("--bugfix-max-new-tokens",  type=int,
                        default=settings.local_generation.max_new_tokens)
    parser.add_argument("--refactor-max-new-tokens", type=int,
                        default=settings.local_generation.max_new_tokens)
    parser.add_argument("--max-file-bytes", type=int, default=DEFAULT_MAX_FILE_BYTES)
    parser.add_argument("--extension", action="append", default=[],
                        help="Restrict to extension (repeat for multiple)")
    parser.add_argument("--exclude-glob", action="append", default=[])
    parser.add_argument("--include-tests",  action="store_true")
    parser.add_argument("--include-hidden", action="store_true")
    parser.add_argument("--all-supported-files", action="store_true")

    return parser


def main() -> None:
    args = build_parser().parse_args()

    # Resolve initial repo (may be None — interactive loop will ask)
    initial_repo: Optional[Path] = None
    if args.repo:
        initial_repo = Path(args.repo).expanduser().resolve()
        if not initial_repo.exists():
            console.print(f"[red]❌  Repository not found: {initial_repo}[/red]")
            sys.exit(1)
        if not initial_repo.is_dir():
            console.print(f"[red]❌  Not a directory: {initial_repo}[/red]")
            sys.exit(1)

    bugfixer = InteractiveBugfixer(
        config_path         = args.training_config,
        bugfix_checkpoint   = args.bugfix_checkpoint,
        refactor_checkpoint = args.refactor_checkpoint,
        with_refactor       = args.with_refactor,
    )

    try:
        bugfixer.run(
            initial_repo       = initial_repo,
            issue              = args.issue,
            extensions         = args.extension,
            exclude_globs      = args.exclude_glob,
            max_file_bytes     = args.max_file_bytes,
            include_tests      = args.include_tests,
            include_hidden     = args.include_hidden,
            all_supported      = args.all_supported_files,
            bugfix_max_tokens  = args.bugfix_max_new_tokens,
            refactor_max_tokens= args.refactor_max_new_tokens,
        )
    except KeyboardInterrupt:
        console.print("\n[yellow]⊘  Cancelled by user.[/yellow]")
        sys.exit(0)
    except Exception as e:
        console.print(f"[red]Unexpected error: {e}[/red]")
        raise


if __name__ == "__main__":
    main()