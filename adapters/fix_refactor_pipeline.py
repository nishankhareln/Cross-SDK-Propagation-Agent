"""Local pipeline for bug fixing with optional safe refactoring."""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
import difflib
import fnmatch
import json
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any, Iterable

from configs import settings
from training.config import resolve_path

if TYPE_CHECKING:
    from adapters.local_llm import LocalAdapterLLM


DEFAULT_ISSUE = (
    "Inspect this file, identify exactly one likely correctness or runtime bug, fix only that bug, "
    "and keep the rest of the file stable."
)
DEFAULT_MAX_FILE_BYTES = 24000
DEFAULT_EXCLUDED_DIR_NAMES = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "node_modules",
    "dist",
    "build",
    "coverage",
    "vendor",
    "third_party",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".next",
    ".nuxt",
    ".turbo",
    ".idea",
    ".vscode",
}
DEFAULT_EXCLUDE_GLOBS = (
    "*.min.js",
    "*.min.css",
    "*.bundle.js",
    "*.generated.*",
    "*.gen.*",
    "*.pb.go",
    "*.designer.cs",
    "*.snap",
    "*.lock",
)

DIAGNOSIS_SYSTEM_PROMPT = (
    "You are the diagnosis stage of a bug-fixing pipeline. "
    "Inspect exactly one file and identify at most one concrete correctness or runtime bug. "
    "Return strict JSON only with keys: bug_found, summary, category, location_hint, evidence, suspicious_symbols, confidence. "
    "Do not return code. Do not suggest refactors. Do not mention more than one bug. "
    "Prefer concrete issues such as undefined names, missing imports, wrong attribute names, bad variable usage, invalid Python, or unsafe runtime logic."
)

BUGFIX_SYSTEM_PROMPT = (
    "You are the fix stage of a bug-fixing pipeline. You must update exactly one file. "
    "Return only the complete updated source code for the target file. "
    "Do not use markdown fences. Do not explain your answer. "
    "Fix only the diagnosed bug. Preserve imports, comments, signatures, top-level classes, top-level functions, constants, and unrelated logic. "
    "Do not rename unrelated symbols. Do not add new helper functions or refactors unless the diagnosed bug cannot be fixed without them. "
    "Make the smallest safe fix. If no fix is needed, return the file unchanged."
)

BUGFIX_SYSTEM_PROMPT_STRICT = (
    "You are the fix stage of a bug-fixing pipeline. You must update exactly one file. "
    "Return only the complete updated source code for the target file. "
    "Do not use markdown fences. Do not explain your answer. "
    "Your output MUST be valid syntax. "
    "If you cannot confidently produce a valid fix, return the original file unchanged. "
    "Fix only the diagnosed bug. Preserve imports, comments, signatures, top-level classes, top-level functions, constants, and unrelated logic. "
    "Do not rename unrelated symbols. Do not add new helper functions or refactors unless the diagnosed bug cannot be fixed without them."
)

REFACTOR_SYSTEM_PROMPT = (
    "You are a senior refactoring engineer. You are given a file that already contains "
    "the required bug fix. Return only the complete updated source code for the target file. "
    "Do not use markdown fences. Do not explain your answer. "
    "Preserve behavior and public APIs. Do not undo the bug fix. "
    "Only improve readability, structure, naming, and maintainability."
)

_CODE_FENCE_RE = re.compile(r"```(?:[\w.+-]+)?\n(.*?)```", re.DOTALL)
_DIFF_HUNK_RE = re.compile(r"^@@ -(?P<old>\d+)(?:,\d+)? \+(?P<new>\d+)(?:,\d+)? @@")
_TEST_PATH_RE = re.compile(
    r"(^|/)(test|tests|__tests__|spec|specs)(/|$)|(^|/)(test_|spec_)|(_test|_spec)\.",
    re.IGNORECASE,
)
_EXPLANATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^the provided code\b", re.IGNORECASE),
    re.compile(r"^here (?:are|is)\b", re.IGNORECASE),
    re.compile(r"^potential bugs?\b", re.IGNORECASE),
    re.compile(r"^there might be\b", re.IGNORECASE),
    re.compile(r"^this (?:file|code)\b", re.IGNORECASE),
    re.compile(r"^the issue\b", re.IGNORECASE),
    re.compile(r"^few potential bugs\b", re.IGNORECASE),
)
_CODE_LINE_PREFIXES = (
    "import ",
    "from ",
    "class ",
    "def ",
    "async def ",
    "if ",
    "try:",
    "for ",
    "while ",
    "with ",
    "@",
    "#",
    "#!",
    "{",
    "[",
    "<?xml",
    "package ",
    "public ",
    "private ",
    "protected ",
    "func ",
    "fn ",
    "interface ",
    "type ",
    "const ",
    "let ",
    "var ",
    "module ",
    "use ",
)

_HEURISTIC_RULES: tuple[tuple[re.Pattern[str], int, str], ...] = (
    (re.compile(r"\b(?:TODO|FIXME|HACK|XXX)\b", re.IGNORECASE), 8, "todo/fixme marker"),
    (re.compile(r"except\s*:\s*(?:\n[ \t]+(?:pass|continue|return\b))", re.MULTILINE), 10, "bare except suppresses failures"),
    (
        re.compile(r"except\s+Exception(?:\s+as\s+\w+)?\s*:\s*(?:\n[ \t]+(?:pass|continue|return\b))", re.MULTILINE),
        8,
        "exception handler hides failures",
    ),
    (re.compile(r"\b(?:assert\s+False|raise\s+NotImplementedError)\b", re.IGNORECASE), 7, "placeholder failure path"),
    (re.compile(r"throw\s+new\s+Error\s*\(", re.IGNORECASE), 4, "error throw site worth review"),
    (re.compile(r"==\s*None|!=\s*None"), 4, "python none comparison can be tightened"),
    (re.compile(r"==\s*(?:null|undefined)|!=\s*(?:null|undefined)", re.IGNORECASE), 4, "null or undefined comparison hotspot"),
    (re.compile(r"\b(?:eval|exec)\s*\("), 5, "dynamic execution hotspot"),
    (re.compile(r"\b(?:debugger;|console\.log\(|printStackTrace\(|traceback\.print_exc\()", re.IGNORECASE), 3, "debug artifact left in code"),
)


@dataclass
class BugDiagnosis:
    summary: str
    category: str = "unspecified"
    evidence: list[str] = field(default_factory=list)
    suspicious_symbols: list[str] = field(default_factory=list)
    location_hint: str | None = None
    confidence: float = 0.0


@dataclass
class FixRefactorResult:
    target_file: Path
    issue: str
    original_code: str
    diagnosis_raw_output: str
    diagnosis: BugDiagnosis
    bugfix_raw_output: str
    bugfixed_code: str
    refactor_raw_output: str
    final_code: str
    applied: bool
    refactor_attempted: bool

    @property
    def bugfix_changed(self) -> bool:
        return self.bugfixed_code != self.original_code

    @property
    def refactor_changed(self) -> bool:
        return self.final_code != self.bugfixed_code

    @property
    def changed(self) -> bool:
        return self.final_code != self.original_code

    @property
    def bugfix_diff(self) -> str:
        return _render_diff(
            self.target_file,
            self.original_code,
            self.bugfixed_code,
            from_label="original",
            to_label="bugfixer",
        )

    @property
    def final_diff(self) -> str:
        return _render_diff(
            self.target_file,
            self.original_code,
            self.final_code,
            from_label="original",
            to_label="final",
        )

    def final_diff_stats(self) -> tuple[int, int]:
        return _diff_stats(self.final_diff)

    def final_change_samples(self, limit: int = 3) -> list[dict[str, Any]]:
        return _extract_line_change_samples(self.final_diff, limit=limit)


@dataclass
class RepoFileCandidate:
    path: Path
    relative_path: str
    language: str
    size_bytes: int
    line_count: int
    risk_score: int
    reasons: list[str] = field(default_factory=list)


@dataclass
class RepoFileRun:
    candidate: RepoFileCandidate
    issue: str
    result: FixRefactorResult | None = None
    error: str | None = None

    @property
    def changed(self) -> bool:
        return self.result is not None and self.result.changed

    @property
    def status(self) -> str:
        if self.error:
            return "error"
        if self.changed:
            return "changed"
        return "unchanged"

    def diff_stats(self) -> tuple[int, int]:
        if self.result is None:
            return 0, 0
        return self.result.final_diff_stats()


@dataclass
class RepoFixRefactorRun:
    repo_root: Path
    candidates: list[RepoFileCandidate]
    file_runs: list[RepoFileRun]
    plan_only: bool
    applied: bool

    def changed_runs(self) -> list[RepoFileRun]:
        return [run for run in self.file_runs if run.changed]

    def error_runs(self) -> list[RepoFileRun]:
        return [run for run in self.file_runs if run.error]

    def to_report_dict(self, *, include_diffs: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "repo_root": str(self.repo_root),
            "plan_only": self.plan_only,
            "applied": self.applied,
            "candidate_count": len(self.candidates),
            "processed_count": len(self.file_runs),
            "changed_count": len(self.changed_runs()),
            "error_count": len(self.error_runs()),
            "candidates": [
                {
                    "path": candidate.relative_path,
                    "language": candidate.language,
                    "size_bytes": candidate.size_bytes,
                    "line_count": candidate.line_count,
                    "risk_score": candidate.risk_score,
                    "reasons": candidate.reasons,
                }
                for candidate in self.candidates
            ],
            "runs": [],
        }

        for run in self.file_runs:
            added, removed = run.diff_stats()
            entry: dict[str, Any] = {
                "path": run.candidate.relative_path,
                "language": run.candidate.language,
                "risk_score": run.candidate.risk_score,
                "reasons": run.candidate.reasons,
                "issue": run.issue,
                "status": run.status,
                "added_lines": added,
                "removed_lines": removed,
                "error": run.error,
            }
            if run.result is not None:
                entry["diagnosis_summary"] = run.result.diagnosis.summary
                entry["diagnosis_category"] = run.result.diagnosis.category
                entry["diagnosis_location_hint"] = run.result.diagnosis.location_hint
                entry["diagnosis_evidence"] = run.result.diagnosis.evidence
                entry["bugfix_changed"] = run.result.bugfix_changed
                entry["refactor_attempted"] = run.result.refactor_attempted
                entry["refactor_changed"] = run.result.refactor_changed
                entry["change_samples"] = run.result.final_change_samples()
                if include_diffs:
                    entry["bugfix_diff"] = run.result.bugfix_diff
                    entry["final_diff"] = run.result.final_diff
            payload["runs"].append(entry)
        return payload


class FixRefactorPipeline:
    """Run bugfixer in diagnosis-then-fix mode, with optional code_styler only after the fix is accepted."""

    def __init__(
        self,
        *,
        config_path: str | Path | None = None,
        bugfix_adapter_name: str = "bugfixer",
        bugfix_adapter_path: str | Path | None = None,
        refactor_adapter_name: str = "code_styler",
        refactor_adapter_path: str | Path | None = None,
        llm: LocalAdapterLLM | None = None,
    ) -> None:
        self.config_path = resolve_path(config_path)
        self._llm = llm
        self.bugfix_adapter_name = bugfix_adapter_name
        self.bugfix_adapter_path = resolve_path(bugfix_adapter_path)
        self.refactor_adapter_name = refactor_adapter_name
        self.refactor_adapter_path = resolve_path(refactor_adapter_path)

    def run_on_file(
        self,
        file_path: str | Path,
        *,
        issue: str | None = None,
        apply: bool = False,
        include_refactor: bool = False,
        bugfix_max_new_tokens: int | None = None,
        refactor_max_new_tokens: int | None = None,
    ) -> FixRefactorResult:
        target_file = Path(file_path).expanduser().resolve()
        original_code = target_file.read_text(encoding="utf-8")
        issue_text = (issue or "").strip() or DEFAULT_ISSUE
        llm = self._get_llm()

        # Stage 1: use bugfixer in diagnosis mode. It must identify one concrete bug and must not rewrite code.
        diagnosis_raw_output, diagnosis = self._diagnose_bug(
            target_file,
            original_code,
            issue_text,
            llm=llm,
            max_new_tokens=bugfix_max_new_tokens,
        )

        # Stage 2: use bugfixer again in fix mode. It must apply only the diagnosed fix.
        bugfix_raw_output, bugfixed_code = self._run_bugfix_stage(
            target_file,
            original_code,
            issue_text,
            diagnosis,
            llm=llm,
            max_new_tokens=bugfix_max_new_tokens,
        )

        refactor_raw_output = ""
        final_code = bugfixed_code
        refactor_attempted = False
        if include_refactor:
            # code_styler is never part of the default bug-fix path because it can widen the diff.
            refactor_prompt = self._build_refactor_prompt(target_file, issue_text, bugfixed_code)
            refactor_raw_output = llm.generate(
                [
                    {"role": "system", "content": REFACTOR_SYSTEM_PROMPT},
                    {"role": "user", "content": refactor_prompt},
                ],
                adapter_name=self.refactor_adapter_name,
                adapter_path=self.refactor_adapter_path,
                max_new_tokens=refactor_max_new_tokens,
            )
            final_code = _extract_code_output(
                refactor_raw_output,
                file_path=target_file,
                original_code=bugfixed_code,
                fallback=bugfixed_code,
                stage_name="refactor",
                diagnosis=diagnosis,
            )
            refactor_attempted = True

        final_code = _match_terminal_newline(final_code, original_code)

        if apply and final_code != original_code:
            target_file.write_text(final_code, encoding="utf-8")

        return FixRefactorResult(
            target_file=target_file,
            issue=issue_text,
            original_code=original_code,
            diagnosis_raw_output=diagnosis_raw_output,
            diagnosis=diagnosis,
            bugfix_raw_output=bugfix_raw_output,
            bugfixed_code=bugfixed_code,
            refactor_raw_output=refactor_raw_output,
            final_code=final_code,
            applied=apply and final_code != original_code,
            refactor_attempted=refactor_attempted,
        )

    def discover_repo_candidates(
        self,
        repo_path: str | Path,
        *,
        max_candidates: int = 10,
        max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
        include_tests: bool = False,
        include_hidden: bool = False,
        extensions: Iterable[str] | None = None,
        exclude_globs: Iterable[str] | None = None,
        all_supported_files: bool = False,
    ) -> list[RepoFileCandidate]:
        repo_root = Path(repo_path).expanduser().resolve()
        allowed_extensions = {_normalize_extension(ext) for ext in (extensions or []) if ext}
        exclude_patterns = list(DEFAULT_EXCLUDE_GLOBS)
        exclude_patterns.extend(pattern for pattern in (exclude_globs or []) if pattern)

        candidates: list[RepoFileCandidate] = []
        for file_path in sorted(repo_root.rglob("*")):
            if not file_path.is_file():
                continue

            relative_path = file_path.relative_to(repo_root).as_posix()
            if _should_skip_path(
                relative_path=relative_path,
                include_tests=include_tests,
                include_hidden=include_hidden,
                exclude_globs=exclude_patterns,
            ):
                continue

            language = _language_for_path(file_path)
            if language == "text":
                continue

            extension = file_path.suffix.lower()
            if allowed_extensions and extension not in allowed_extensions:
                continue

            size_bytes = file_path.stat().st_size
            if size_bytes > max_file_bytes:
                continue

            text = _read_text_file(file_path)
            if text is None:
                continue

            line_count = len(text.splitlines())
            risk_score, reasons = _score_file(text, relative_path)
            if risk_score <= 0 and not all_supported_files:
                continue
            if risk_score <= 0:
                reasons = ["included because all supported files mode is enabled"]

            candidates.append(
                RepoFileCandidate(
                    path=file_path,
                    relative_path=relative_path,
                    language=language,
                    size_bytes=size_bytes,
                    line_count=line_count,
                    risk_score=risk_score,
                    reasons=reasons,
                )
            )

        candidates.sort(key=lambda item: (-item.risk_score, item.size_bytes, item.relative_path))
        if max_candidates > 0:
            return candidates[:max_candidates]
        return candidates

    def run_on_repository(
        self,
        repo_path: str | Path,
        *,
        issue: str | None = None,
        max_candidates: int = 10,
        max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
        include_tests: bool = False,
        include_hidden: bool = False,
        extensions: Iterable[str] | None = None,
        exclude_globs: Iterable[str] | None = None,
        all_supported_files: bool = False,
        plan_only: bool = False,
        apply: bool = False,
        include_refactor: bool = False,
        bugfix_max_new_tokens: int | None = None,
        refactor_max_new_tokens: int | None = None,
    ) -> RepoFixRefactorRun:
        repo_root = Path(repo_path).expanduser().resolve()
        candidates = self.discover_repo_candidates(
            repo_root,
            max_candidates=max_candidates,
            max_file_bytes=max_file_bytes,
            include_tests=include_tests,
            include_hidden=include_hidden,
            extensions=extensions,
            exclude_globs=exclude_globs,
            all_supported_files=all_supported_files,
        )
        if plan_only:
            return RepoFixRefactorRun(
                repo_root=repo_root,
                candidates=candidates,
                file_runs=[],
                plan_only=True,
                applied=False,
            )

        file_runs: list[RepoFileRun] = []
        for candidate in candidates:
            issue_text = issue or _build_candidate_issue(candidate)
            try:
                result = self.run_on_file(
                    candidate.path,
                    issue=issue_text,
                    apply=apply,
                    include_refactor=include_refactor,
                    bugfix_max_new_tokens=bugfix_max_new_tokens,
                    refactor_max_new_tokens=refactor_max_new_tokens,
                )
                file_runs.append(RepoFileRun(candidate=candidate, issue=issue_text, result=result))
            except Exception as exc:
                file_runs.append(RepoFileRun(candidate=candidate, issue=issue_text, error=str(exc)))

        return RepoFixRefactorRun(
            repo_root=repo_root,
            candidates=candidates,
            file_runs=file_runs,
            plan_only=False,
            applied=apply,
        )

    def _diagnose_bug(
        self,
        file_path: Path,
        code: str,
        issue: str,
        *,
        llm: LocalAdapterLLM,
        max_new_tokens: int | None,
    ) -> tuple[str, BugDiagnosis]:
        normalized_issue = issue.strip()
        if normalized_issue and normalized_issue != DEFAULT_ISSUE:
            return "", _fallback_diagnosis(normalized_issue, file_path=file_path)

        diagnosis_prompt = self._build_diagnosis_prompt(file_path, code, issue)
        diagnosis_raw_output = llm.generate(
            [
                {"role": "system", "content": DIAGNOSIS_SYSTEM_PROMPT},
                {"role": "user", "content": diagnosis_prompt},
            ],
            adapter_name=self.bugfix_adapter_name,
            adapter_path=self.bugfix_adapter_path,
            max_new_tokens=min(256, max_new_tokens or settings.local_generation.max_new_tokens),
        )
        diagnosis = _parse_diagnosis_output(
            diagnosis_raw_output,
            fallback_issue=issue,
            file_path=file_path,
        )
        return diagnosis_raw_output, diagnosis

    def _run_bugfix_stage(
        self,
        file_path: Path,
        code: str,
        issue: str,
        diagnosis: BugDiagnosis,
        *,
        llm: LocalAdapterLLM,
        max_new_tokens: int | None,
    ) -> tuple[str, str]:
        last_error: Exception | None = None
        last_raw_output = ""

        for attempt in range(2):
            retry_reason = str(last_error) if last_error is not None else None
            bugfix_prompt = self._build_bugfix_prompt(
                file_path,
                code,
                issue,
                diagnosis,
                retry_reason=retry_reason,
            )
            system_prompt = BUGFIX_SYSTEM_PROMPT if attempt == 0 else BUGFIX_SYSTEM_PROMPT_STRICT

            last_raw_output = llm.generate(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": bugfix_prompt},
                ],
                adapter_name=self.bugfix_adapter_name,
                adapter_path=self.bugfix_adapter_path,
                max_new_tokens=max_new_tokens,
            )
            try:
                bugfixed_code = _extract_code_output(
                    last_raw_output,
                    file_path=file_path,
                    original_code=code,
                    fallback=code,
                    stage_name="bugfix",
                    diagnosis=diagnosis,
                )
                return last_raw_output, bugfixed_code
            except Exception as exc:
                last_error = exc

        raise RuntimeError(f"bugfix stage failed validation: {last_error}") from last_error

    def _build_diagnosis_prompt(self, file_path: Path, code: str, issue: str) -> str:
        language = _language_for_path(file_path)
        return (
            f"Target file: {file_path}\n"
            f"Developer request: {issue}\n\n"
            "Identify the single most likely correctness or runtime bug in this file.\n"
            "Return strict JSON only. Do not return code.\n"
            "If you are unsure, still pick the most concrete, localized bug candidate.\n\n"
            "Current file contents:\n"
            f"```{language}\n{code}\n```"
        )

    def _build_bugfix_prompt(
        self,
        file_path: Path,
        code: str,
        issue: str,
        diagnosis: BugDiagnosis,
        *,
        retry_reason: str | None = None,
    ) -> str:
        language = _language_for_path(file_path)
        evidence_lines = diagnosis.evidence or ["No extra evidence supplied; keep the patch minimal."]
        evidence_text = "\n".join(f"- {line}" for line in evidence_lines[:3])
        suspicious_symbols = ", ".join(diagnosis.suspicious_symbols[:5]) or "none"
        retry_text = ""
        if retry_reason:
            retry_text = (
                "Previous candidate was rejected by deterministic validation.\n"
                f"Reject reason: {retry_reason}\n"
                "Retry with a smaller patch that preserves all top-level symbols and unrelated logic.\n\n"
            )
        return (
            f"Target file: {file_path}\n"
            f"Developer request: {issue}\n"
            f"Diagnosed bug summary: {diagnosis.summary}\n"
            f"Diagnosed category: {diagnosis.category}\n"
            f"Location hint: {diagnosis.location_hint or 'unknown'}\n"
            f"Suspicious symbols: {suspicious_symbols}\n"
            f"Evidence:\n{evidence_text}\n\n"
            f"{retry_text}"
            "Return the full updated file contents for this file only.\n"
            "Fix only the diagnosed bug.\n"
            "Do not add explanations, prose, or markdown fences.\n"
            "Do not rename top-level classes, top-level functions, or constants.\n"
            "Do not add new helper functions or cleanup refactors unless the diagnosed bug cannot be fixed without them.\n"
            "If no real bug is found, return the file unchanged.\n\n"
            "Current file contents:\n"
            f"```{language}\n{code}\n```"
        )

    def _build_refactor_prompt(self, file_path: Path, issue: str, code: str) -> str:
        language = _language_for_path(file_path)
        return (
            f"Target file: {file_path}\n"
            "Constraint: The bug described below is already fixed. Preserve that fix.\n"
            f"Original issue: {issue}\n\n"
            "Refactor this file for clarity without changing behavior.\n"
            "Return the full updated file contents for this file only.\n"
            "Do not add explanations, prose, or markdown fences.\n\n"
            "Current file contents:\n"
            f"```{language}\n{code}\n```"
        )

    def _get_llm(self) -> LocalAdapterLLM:
        if self._llm is None:
            from adapters.local_llm import LocalAdapterLLM

            self._llm = LocalAdapterLLM(config_path=self.config_path)
        return self._llm


def _extract_code_output(
    raw_output: str,
    *,
    file_path: Path,
    original_code: str,
    fallback: str,
    stage_name: str,
    diagnosis: BugDiagnosis | None = None,
) -> str:
    cleaned = raw_output.strip()
    if not cleaned:
        raise ValueError(f"{stage_name} stage returned empty output")

    candidate = cleaned

    # Step 1: extract largest fenced block if any exist
    while True:
        matches = _CODE_FENCE_RE.findall(candidate)
        if not matches:
            break
        candidate = max(matches, key=len).strip("\n")

    candidate = candidate.strip("\n")
    if not candidate:
        raise ValueError(f"{stage_name} stage returned empty output")

    # Step 2: strip any leading/trailing fence lines the regex missed
    lines = candidate.splitlines()
    while lines and re.match(r"^\s*```", lines[0]):
        lines.pop(0)
    while lines and re.match(r"^\s*```", lines[-1]):
        lines.pop()

    # Step 3: drop pure fence-only lines and strip inline fence markers
    cleaned_lines = []
    for line in lines:
        if re.fullmatch(r"`{3,}[a-zA-Z]*", line.strip()):
            continue
        line = re.sub(r"`{3,}[a-zA-Z]*", "", line)
        cleaned_lines.append(line)

    candidate = "\n".join(cleaned_lines).strip("\n")
    if not candidate:
        raise ValueError(f"{stage_name} stage returned empty output after fence stripping")

    candidate = _match_terminal_newline(candidate, fallback)
    _validate_generated_code(
        candidate,
        file_path=file_path,
        original_code=original_code,
        stage_name=stage_name,
        diagnosis=diagnosis,
    )
    return candidate

def _validate_generated_code(
    candidate: str,
    *,
    file_path: Path,
    original_code: str,
    stage_name: str,
    diagnosis: BugDiagnosis | None = None,
) -> None:
    if "```" in candidate:
        raise ValueError(f"{stage_name} stage returned markdown instead of raw file contents")
    if _looks_like_explanation(candidate):
        raise ValueError(f"{stage_name} stage returned explanatory text instead of full file contents")
    if _is_implausibly_small_rewrite(candidate, original_code):
        raise ValueError(f"{stage_name} stage returned an implausibly small rewrite; refusing to use it")

    language = _language_for_path(file_path)
    if language == "python":
        try:
            ast.parse(candidate, filename=str(file_path))
        except SyntaxError as exc:
            detail = exc.msg or "invalid syntax"
            if exc.lineno is not None:
                detail = f"{detail} at line {exc.lineno}"
            raise ValueError(f"{stage_name} stage returned invalid Python code: {detail}") from exc

    if diagnosis is not None:
        _validate_fix_scope(
            candidate,
            file_path=file_path,
            original_code=original_code,
            stage_name=stage_name,
            diagnosis=diagnosis,
        )


def _validate_fix_scope(
    candidate: str,
    *,
    file_path: Path,
    original_code: str,
    stage_name: str,
    diagnosis: BugDiagnosis,
) -> None:
    diff_text = _render_diff(file_path, original_code, candidate, from_label="original", to_label=stage_name)
    added, removed = _diff_stats(diff_text)
    total_changed_lines = added + removed
    max_allowed_changed_lines = _max_allowed_changed_lines(original_code)
    if total_changed_lines > max_allowed_changed_lines:
        raise ValueError(
            f"{stage_name} stage changed too much code (+{added}/-{removed}) for a single localized fix; "
            f"maximum allowed is {max_allowed_changed_lines} changed lines"
        )

    language = _language_for_path(file_path)
    if language == "python":
        original_symbols = _python_top_level_symbols(original_code)
        candidate_symbols = _python_top_level_symbols(candidate)
        if original_symbols and candidate_symbols and original_symbols != candidate_symbols:
            removed_symbols = sorted(original_symbols - candidate_symbols)
            added_symbols = sorted(candidate_symbols - original_symbols)
            raise ValueError(
                f"{stage_name} stage changed top-level symbols; added={added_symbols}, removed={removed_symbols}. "
                "Only the diagnosed bug should be fixed."
            )

        original_class_methods = _python_class_methods(original_code)
        candidate_class_methods = _python_class_methods(candidate)
        if original_class_methods and candidate_class_methods:
            for class_name, method_names in original_class_methods.items():
                candidate_method_names = candidate_class_methods.get(class_name)
                if candidate_method_names is None:
                    continue
                if method_names != candidate_method_names:
                    removed_methods = sorted(method_names - candidate_method_names)
                    added_methods = sorted(candidate_method_names - method_names)
                    raise ValueError(
                        f"{stage_name} stage changed methods on class {class_name}; "
                        f"added={added_methods}, removed={removed_methods}. Only the diagnosed bug should be fixed."
                    )


def _looks_like_explanation(text: str) -> bool:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return False

    first_lines = lines[:8]
    first_line = first_lines[0].lower()
    if first_line.startswith(_CODE_LINE_PREFIXES):
        return False
    if first_line.startswith('"""'):
        return False
    if first_line.startswith("```"):
        return True

    for line in first_lines[:3]:
        lowered = line.lower()
        if any(pattern.match(lowered) for pattern in _EXPLANATION_PATTERNS):
            return True

    bullet_lines = sum(1 for line in first_lines if re.match(r"^(?:\d+\.|[-*])\s", line))
    has_code_tokens = any(token in text for token in ("def ", "class ", "import ", "return ", "{", ";"))
    return bullet_lines >= 2 and not has_code_tokens


def _parse_diagnosis_output(
    raw_output: str,
    *,
    fallback_issue: str,
    file_path: Path,
) -> BugDiagnosis:
    payload = _extract_json_object(raw_output)
    if payload is None:
        return _fallback_diagnosis(fallback_issue, file_path=file_path)

    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        return _fallback_diagnosis(fallback_issue, file_path=file_path)

    summary = str(data.get("summary") or "").strip()
    if not summary:
        return _fallback_diagnosis(fallback_issue, file_path=file_path)

    evidence = data.get("evidence") or []
    if isinstance(evidence, str):
        evidence = [evidence]
    evidence = [str(item).strip() for item in evidence if str(item).strip()]

    suspicious_symbols = data.get("suspicious_symbols") or []
    if isinstance(suspicious_symbols, str):
        suspicious_symbols = [suspicious_symbols]
    suspicious_symbols = [str(item).strip() for item in suspicious_symbols if str(item).strip()]

    confidence_value = data.get("confidence", 0.0)
    try:
        confidence = float(confidence_value)
    except (TypeError, ValueError):
        confidence = 0.0

    return BugDiagnosis(
        summary=summary,
        category=str(data.get("category") or "unspecified").strip() or "unspecified",
        evidence=evidence,
        suspicious_symbols=suspicious_symbols,
        location_hint=str(data.get("location_hint") or "").strip() or None,
        confidence=max(0.0, min(confidence, 1.0)),
    )


def _extract_json_object(text: str) -> str | None:
    cleaned = text.strip()
    if not cleaned:
        return None

    candidates: list[str] = []
    fence_matches = _CODE_FENCE_RE.findall(cleaned)
    candidates.extend(match.strip() for match in fence_matches if match.strip())
    candidates.append(cleaned)

    for candidate in candidates:
        if candidate.startswith("{") and candidate.endswith("}"):
            return candidate
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end != -1 and end > start:
            possible_payload = candidate[start : end + 1]
            try:
                json.loads(possible_payload)
            except json.JSONDecodeError:
                continue
            return possible_payload
    return None


def _fallback_diagnosis(fallback_issue: str, *, file_path: Path) -> BugDiagnosis:
    summary = fallback_issue.strip()
    if not summary or summary == DEFAULT_ISSUE:
        summary = f"Find and fix the most likely localized correctness or runtime bug in {file_path.name}."
    return BugDiagnosis(summary=summary)


def _python_top_level_symbols(code: str) -> set[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return set()

    symbols: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            symbols.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    symbols.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            symbols.add(node.target.id)
    return symbols


def _python_class_methods(code: str) -> dict[str, set[str]]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {}

    methods_by_class: dict[str, set[str]] = {}
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        methods_by_class[node.name] = {
            child.name
            for child in node.body
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
    return methods_by_class


def _max_allowed_changed_lines(original_code: str) -> int:
    non_empty_line_count = len([line for line in original_code.splitlines() if line.strip()])
    return max(8, min(24, int(non_empty_line_count * 0.2) + 2))


def _is_implausibly_small_rewrite(candidate: str, original_code: str) -> bool:
    original_non_empty = [line for line in original_code.splitlines() if line.strip()]
    candidate_non_empty = [line for line in candidate.splitlines() if line.strip()]
    if len(original_non_empty) < 40:
        return False
    minimum_expected_lines = max(12, int(len(original_non_empty) * 0.4))
    return len(candidate_non_empty) < minimum_expected_lines


def _match_terminal_newline(text: str, reference: str) -> str:
    if reference.endswith("\n"):
        return text if text.endswith("\n") else f"{text}\n"
    return text.rstrip("\n")


def _render_diff(
    file_path: Path,
    before: str,
    after: str,
    *,
    from_label: str,
    to_label: str,
) -> str:
    if before == after:
        return ""

    diff_lines = difflib.unified_diff(
        before.splitlines(),
        after.splitlines(),
        fromfile=f"{file_path} ({from_label})",
        tofile=f"{file_path} ({to_label})",
        lineterm="",
    )
    return "\n".join(diff_lines)


def _diff_stats(diff_text: str) -> tuple[int, int]:
    added = 0
    removed = 0
    for line in diff_text.splitlines():
        if line.startswith("+++") or line.startswith("---") or line.startswith("@@"):
            continue
        if line.startswith("+"):
            added += 1
        elif line.startswith("-"):
            removed += 1
    return added, removed


def _extract_line_change_samples(diff_text: str, *, limit: int = 3) -> list[dict[str, Any]]:
    if not diff_text:
        return []

    samples: list[dict[str, Any]] = []
    old_line: int | None = None
    new_line: int | None = None
    pending_removed: list[tuple[int | None, str]] = []

    def flush_pending_removed() -> None:
        nonlocal pending_removed
        while pending_removed and len(samples) < limit:
            removed_line, removed_text = pending_removed.pop(0)
            samples.append(
                {
                    "kind": "removed",
                    "old_line": removed_line,
                    "new_line": None,
                    "before": removed_text,
                    "after": "",
                }
            )
        pending_removed = []

    for line in diff_text.splitlines():
        hunk_match = _DIFF_HUNK_RE.match(line)
        if hunk_match:
            flush_pending_removed()
            old_line = int(hunk_match.group("old"))
            new_line = int(hunk_match.group("new"))
            continue
        if line.startswith("+++") or line.startswith("---"):
            continue
        if old_line is None or new_line is None:
            continue
        if line.startswith(" "):
            flush_pending_removed()
            old_line += 1
            new_line += 1
            continue
        if line.startswith("-"):
            pending_removed.append((old_line, line[1:]))
            old_line += 1
            continue
        if line.startswith("+"):
            if pending_removed:
                removed_line, removed_text = pending_removed.pop(0)
                samples.append(
                    {
                        "kind": "modified",
                        "old_line": removed_line,
                        "new_line": new_line,
                        "before": removed_text,
                        "after": line[1:],
                    }
                )
            else:
                samples.append(
                    {
                        "kind": "added",
                        "old_line": None,
                        "new_line": new_line,
                        "before": "",
                        "after": line[1:],
                    }
                )
            new_line += 1
            if len(samples) >= limit:
                break

    if len(samples) < limit:
        flush_pending_removed()

    return samples[:limit]


def _should_skip_path(
    *,
    relative_path: str,
    include_tests: bool,
    include_hidden: bool,
    exclude_globs: Iterable[str],
) -> bool:
    parts = {part.lower() for part in Path(relative_path).parts}
    if DEFAULT_EXCLUDED_DIR_NAMES.intersection(parts):
        return True
    if not include_hidden and any(part.startswith(".") for part in Path(relative_path).parts if part not in {".", ""}):
        return True
    if not include_tests and _is_test_path(relative_path):
        return True
    return any(fnmatch.fnmatch(relative_path, pattern) for pattern in exclude_globs)


def _is_test_path(path: str) -> bool:
    normalized = path.replace("\\", "/")
    return bool(_TEST_PATH_RE.search(normalized))


def _read_text_file(file_path: Path) -> str | None:
    try:
        text = file_path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None
    if not text.strip() or "\x00" in text:
        return None
    return text


def _score_file(text: str, relative_path: str) -> tuple[int, list[str]]:
    score = 0
    reasons: list[str] = []

    def add_reason(weight: int, reason: str) -> None:
        nonlocal score
        score += weight
        if reason not in reasons:
            reasons.append(reason)

    for pattern, weight, reason in _HEURISTIC_RULES:
        if pattern.search(text):
            add_reason(weight, reason)

    line_count = len(text.splitlines())
    if line_count >= 500:
        add_reason(4, "very large file; refactor candidate")
    elif line_count >= 250:
        add_reason(2, "large file; refactor candidate")

    max_line_length = max((len(line) for line in text.splitlines()), default=0)
    if max_line_length >= 160:
        add_reason(2, "very long lines")
    elif max_line_length >= 120:
        add_reason(1, "long lines")

    branch_tokens = text.count("if ") + text.count("elif ") + text.count("else:") + text.count("switch") + text.count("catch (")
    if branch_tokens >= 40:
        add_reason(2, "high branching density")
    elif branch_tokens >= 20:
        add_reason(1, "moderate branching density")

    if _is_test_path(relative_path):
        add_reason(1, "test file")

    return score, reasons


def _build_candidate_issue(candidate: RepoFileCandidate) -> str:
    if candidate.reasons:
        reason_text = "; ".join(candidate.reasons[:3])
        return (
            "Inspect this file for exactly one likely correctness or runtime bug. "
            f"Priority signals: {reason_text}. "
            "Diagnose one concrete bug first, then make the smallest safe fix and keep the rest of the file stable."
        )
    return DEFAULT_ISSUE


def _normalize_extension(value: str) -> str:
    return value if value.startswith(".") else f".{value}"


def _language_for_path(file_path: Path) -> str:
    extension = file_path.suffix.lower()
    return {
        ".py": "python",
        ".js": "javascript",
        ".jsx": "jsx",
        ".ts": "typescript",
        ".tsx": "tsx",
        ".java": "java",
        ".go": "go",
        ".rb": "ruby",
        ".rs": "rust",
        ".cpp": "cpp",
        ".cc": "cpp",
        ".cxx": "cpp",
        ".c": "c",
        ".h": "c",
        ".hpp": "cpp",
        ".cs": "csharp",
        ".php": "php",
        ".swift": "swift",
        ".kt": "kotlin",
        ".scala": "scala",
        ".sh": "bash",
        ".yml": "yaml",
        ".yaml": "yaml",
        ".json": "json",
    }.get(extension, "text")
