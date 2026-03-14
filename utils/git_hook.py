"""
utils/git_hook.py

Git post-commit hook — re-indexes only changed files on each commit.
Prevents full re-indexing on every push (expensive).

Install:
    python utils/git_hook.py install --repo /path/to/your/repo
"""
import subprocess
from pathlib import Path
from utils.logger import get_logger

logger = get_logger(__name__)


class IncrementalUpdater:
    """
    On each git commit, detects changed/deleted files and:
    - Deletes old vectors for changed/deleted files
    - Re-indexes changed files
    - Does NOT touch unchanged files

    Usage:
        updater = IncrementalUpdater(repo_path="/path/to/your/repo")
        updater.run()  # Run after a commit
    """

    def __init__(self, repo_path: str = "."):
        self.repo_path = Path(repo_path)

    def get_changed_files(self) -> tuple[list[str], list[str]]:
        """
        Get files changed in the last commit.
        Returns: (modified_files, deleted_files)
        """
        try:
            result = subprocess.run(
                ["git", "diff", "--name-status", "HEAD~1", "HEAD"],
                cwd=self.repo_path,
                capture_output=True,
                text=True,
            )
            modified, deleted = [], []
            for line in result.stdout.strip().split('\n'):
                if not line:
                    continue
                parts = line.split('\t')
                if len(parts) < 2:
                    continue
                status, filepath = parts[0], parts[1]
                if status.startswith('D'):
                    deleted.append(filepath)
                elif status.startswith(('M', 'A', 'R')):
                    modified.append(filepath)
            return modified, deleted
        except Exception as e:
            logger.error(f"git diff failed: {e}")
            return [], []

    def run(self):
        """Process changes from the last commit."""
        from vectordb.indexer import Indexer
        from ingestors.code_ingestor import CodeIngestor
        from ingestors.doc_ingestor import DocIngestor
        from utils.secrets_scanner import SecretsScanner

        modified, deleted = self.get_changed_files()
        if not modified and not deleted:
            logger.info("No file changes to index")
            return

        indexer = Indexer()
        code_ingestor = CodeIngestor()
        doc_ingestor = DocIngestor()
        scanner = SecretsScanner()
        commit_hash = self._current_commit()

        # Delete chunks for removed/modified files first
        all_changed = modified + deleted
        for filepath in all_changed:
            logger.info(f"Removing old chunks for: {filepath}")
            indexer.delete_file(filepath)

        # Re-index modified files
        new_chunks = []
        for filepath in modified:
            full_path = self.repo_path / filepath
            if not full_path.exists():
                continue

            # Secrets check
            text = full_path.read_text(errors="replace")
            if not scanner.is_clean(text, source=filepath):
                logger.warning(f"Skipping {filepath} — secrets detected")
                continue

            # Code file
            lang = code_ingestor._detect_language(full_path)
            if lang:
                new_chunks.extend(list(code_ingestor.ingest_file(full_path, commit_hash=commit_hash)))
            # Doc file
            elif full_path.suffix.lower() in doc_ingestor.cfg.supported_formats:
                new_chunks.extend(list(doc_ingestor.ingest_file(full_path, commit_hash=commit_hash)))

        if new_chunks:
            logger.info(f"Re-indexing {len(new_chunks)} chunks from {len(modified)} modified files")
            indexer.index_chunks(new_chunks)

        logger.info(f"Incremental update complete: {len(modified)} modified, {len(deleted)} deleted")

    def _current_commit(self) -> str:
        try:
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=self.repo_path,
                capture_output=True,
                text=True,
                check=True,
            )
            return result.stdout.strip()
        except Exception as e:
            logger.info(f"Could not get commit hash: {e}")
            return ""


def install_hook(repo_path: str = "."):
    """
    Install this script as a git post-commit hook.
    Run once per repository.
    """
    hook_path = Path(repo_path) / ".git" / "hooks" / "post-commit"
    hook_content = f"""#!/bin/bash
cd {Path(repo_path).resolve()}
python utils/git_hook.py run
"""
    hook_path.write_text(hook_content)
    hook_path.chmod(0o755)
    print(f"Git hook installed at {hook_path}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        if sys.argv[1] == "install":
            repo = sys.argv[2] if len(sys.argv) > 2 else "."
            install_hook(repo)
        elif sys.argv[1] == "run":
            IncrementalUpdater().run()
