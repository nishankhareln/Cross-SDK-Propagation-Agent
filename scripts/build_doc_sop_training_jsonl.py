"""
Build doc- and SOP-grounded training JSONL from stored text chunks plus code chunks.

Outputs:
- training_data/docs/doc_guard.jsonl
- training_data/sops/sop_guard.jsonl

Pattern:
- doc_chunks + code_chunks -> doc_guard
- sop_chunks + code_chunks -> sop_guard
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import settings
from vectordb.schema import CODE_COLLECTION, DOCS_COLLECTION, SOPS_COLLECTION


MAX_CONTEXT_SNIPPET_CHARS = 1200
MAX_CODE_MATCHES = 5
MIN_CODE_MATCH_SCORE = 10
MIN_TOP_CODE_MATCH_SCORE = 18
TEXT_CHUNK_LIMIT = 8000
MIN_TEXT_LENGTH = 120

STOPWORDS = {
    "the", "and", "for", "with", "this", "that", "from", "into", "your", "you",
    "are", "was", "were", "will", "would", "should", "could", "have", "has", "had",
    "what", "when", "where", "which", "while", "then", "than", "their", "there",
    "about", "using", "used", "use", "into", "over", "under", "after", "before",
    "document", "documentation", "section", "guide", "readme", "localstack",
    "system", "service", "workflow", "testing", "setup", "development",
}

EXCLUDED_PATH_HINTS = (
    "agents",
    "license",
    "code_of_conduct",
    "requirements-",
    "requirements_",
    "eula",
)


@dataclass
class TextSource:
    chunk_id: str
    collection: str
    source_repo: str
    source_file: str
    doc_title: str
    section_header: str
    raw_content: str
    searchable_text: str
    chunk_type: str
    doc_category: str


@dataclass
class CodeSource:
    chunk_id: str
    source_repo: str
    source_file: str
    symbol_name: str
    language: str
    chunk_type: str
    raw_content: str
    searchable_text: str
    line_start: int | None = None
    line_end: int | None = None


@dataclass
class CodeMatch:
    entry: CodeSource
    score: int
    exact_hits: int
    path_hits: int
    symbol_hits: int
    unique_hits: int


@dataclass
class AlignmentDecision:
    keep: bool
    score: int
    reasons: list[str]
    max_score: int
    total_exact_hits: int
    strong_match_count: int
    testing_match_count: int
    unique_related_files: int


def normalize_text(text: str) -> str:
    return re.sub(r"\r\n?", "\n", (text or "")).strip()


def normalize_display_path(path: str) -> str:
    raw = str(path or "").strip()
    if not raw:
        return raw
    normalized = raw.replace("\\", "/")
    marker = "/localstack/"
    lowered = normalized.lower()
    index = lowered.find(marker)
    if index >= 0:
        return normalized[index + len(marker):]
    return normalized


def compact_text(text: str, *, max_lines: int = 10, max_chars: int = 900) -> str:
    lines = [line.rstrip() for line in normalize_text(text).splitlines() if line.strip()]
    if not lines:
        return ""
    compact = "\n".join(lines[:max_lines]).strip()
    if len(compact) > max_chars:
        compact = compact[:max_chars].rstrip() + " ..."
    return compact


def dedupe_keep_order(items: list[str]) -> list[str]:
    seen = set()
    out = []
    for item in items:
        if not item or item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def split_identifier_words(text: str) -> list[str]:
    raw = re.sub(r"[^A-Za-z0-9_/.\-]+", " ", text or "")
    words: list[str] = []
    for token in raw.split():
        token = token.replace("/", " ").replace("_", " ").replace("-", " ")
        pieces = re.sub(r"([a-z])([A-Z])", r"\1 \2", token).split()
        for piece in pieces:
            lowered = piece.lower().strip(".")
            if len(lowered) >= 3 and lowered not in STOPWORDS and not lowered.isdigit():
                words.append(lowered)
    return words


def extract_top_terms(text: str, *, limit: int = 24) -> list[str]:
    counts: dict[str, int] = {}
    for term in split_identifier_words(text):
        counts[term] = counts.get(term, 0) + 1
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [term for term, _ in ranked[:limit]]


def extract_quoted_terms(text: str) -> list[str]:
    items: list[str] = []
    for match in re.findall(r"`([^`]{2,80})`", text or ""):
        items.extend(split_identifier_words(match))
    return dedupe_keep_order(items)


def path_segments(path: str) -> list[str]:
    segments = []
    for part in Path(path).parts:
        segments.extend(split_identifier_words(part))
    return dedupe_keep_order(segments)


def should_skip_text_source(path: str) -> bool:
    lowered = path.replace("\\", "/").lower()
    return any(hint in lowered for hint in EXCLUDED_PATH_HINTS)


def is_high_signal_text_source(source_file: str, raw_content: str, section_header: str) -> bool:
    if len(normalize_text(raw_content)) < MIN_TEXT_LENGTH:
        return False
    lowered_path = source_file.replace("\\", "/").lower()
    lowered = raw_content.lower()
    lowered_section = (section_header or "").lower()
    signal_terms = (
        "should",
        "must",
        "fixture",
        "snapshot",
        "integration test",
        "parity",
        "command",
        "workflow",
        "best practice",
        "anti-pattern",
        "api",
        "client",
        "provider",
        "router",
        "handler",
        "install",
        "localstack",
    )
    if any(term in lowered for term in signal_terms):
        return True
    if any(term in lowered_section for term in ("fixture", "testing", "command", "workflow", "practice", "parity")):
        return True
    return "/docs/" in lowered_path


def load_text_sources(collection_name: str) -> list[TextSource]:
    from qdrant_client import QdrantClient

    client = QdrantClient(path=settings.qdrant.path)
    entries: list[TextSource] = []
    offset = None

    while True:
        points, offset = client.scroll(
            collection_name=collection_name,
            offset=offset,
            limit=256,
            with_payload=True,
            with_vectors=False,
        )
        for point in points:
            payload = point.payload or {}
            source_file = str(payload.get("source_file") or "")
            raw_content = normalize_text(str(payload.get("raw_content") or payload.get("text") or ""))
            if not source_file or not raw_content:
                continue
            if should_skip_text_source(source_file):
                continue
            if not is_high_signal_text_source(source_file, raw_content, str(payload.get("section_header") or "")):
                continue

            doc_title = str(payload.get("doc_title") or Path(source_file).stem)
            section_header = str(payload.get("section_header") or "")
            searchable_text = " ".join(
                dedupe_keep_order(
                    [
                        source_file.lower(),
                        doc_title.lower(),
                        section_header.lower(),
                        raw_content.lower()[:TEXT_CHUNK_LIMIT],
                    ]
                )
            )
            entries.append(
                TextSource(
                    chunk_id=str(point.id),
                    collection=collection_name,
                    source_repo=str(payload.get("source_repo") or ""),
                    source_file=source_file,
                    doc_title=doc_title,
                    section_header=section_header,
                    raw_content=raw_content,
                    searchable_text=searchable_text,
                    chunk_type=str(payload.get("chunk_type") or ""),
                    doc_category=str(payload.get("doc_category") or ""),
                )
            )
        if offset is None:
            break

    return entries


def load_code_sources() -> list[CodeSource]:
    from qdrant_client import QdrantClient

    client = QdrantClient(path=settings.qdrant.path)
    entries: list[CodeSource] = []
    offset = None

    while True:
        points, offset = client.scroll(
            collection_name=CODE_COLLECTION,
            offset=offset,
            limit=256,
            with_payload=True,
            with_vectors=False,
        )
        for point in points:
            payload = point.payload or {}
            source_file = str(payload.get("source_file") or "")
            raw = normalize_text(str(payload.get("raw_content") or payload.get("text") or ""))
            if not source_file or not raw:
                continue
            symbol_name = str(payload.get("function_name") or payload.get("class_name") or Path(source_file).stem)
            searchable_text = " ".join(
                dedupe_keep_order(
                    [
                        source_file.lower(),
                        symbol_name.lower(),
                        raw.lower()[:4000],
                    ]
                )
            )
            entries.append(
                CodeSource(
                    chunk_id=str(point.id),
                    source_repo=str(payload.get("source_repo") or ""),
                    source_file=source_file,
                    symbol_name=symbol_name,
                    language=str(payload.get("language") or "python"),
                    chunk_type=str(payload.get("chunk_type") or ""),
                    raw_content=raw,
                    searchable_text=searchable_text,
                    line_start=payload.get("line_start"),
                    line_end=payload.get("line_end"),
                )
            )
        if offset is None:
            break

    return entries


def code_search_terms(source: TextSource) -> list[str]:
    text_terms = extract_top_terms(source.raw_content, limit=18)
    quoted_terms = extract_quoted_terms(source.raw_content)
    path_terms = split_identifier_words(source.source_file)
    source_path_terms = path_segments(source.source_file)
    title_terms = split_identifier_words(source.doc_title)
    section_terms = split_identifier_words(source.section_header)
    return dedupe_keep_order(quoted_terms + section_terms + title_terms + path_terms + source_path_terms + text_terms)


def infer_source_mode_terms(source: TextSource) -> tuple[set[str], bool]:
    path_terms = set(path_segments(source.source_file))
    text_terms = set(split_identifier_words(source.doc_title) + split_identifier_words(source.section_header))
    combined = path_terms | text_terms
    testing_focused = bool(combined & {"test", "tests", "testing", "fixture", "fixtures", "parity", "snapshot"})
    return combined, testing_focused


def score_code_source(entry: CodeSource, source: TextSource, terms: list[str]) -> CodeMatch | None:
    score = 0
    file_lower = entry.source_file.lower()
    symbol_lower = entry.symbol_name.lower()
    searchable = entry.searchable_text
    exact_hits = 0
    path_hits = 0
    symbol_hits = 0
    source_terms, testing_focused = infer_source_mode_terms(source)
    is_test_code = "/tests/" in file_lower or "\\tests\\" in entry.source_file.lower()
    is_fixture_code = "fixture" in file_lower or "fixtures.py" in file_lower

    if entry.chunk_type in {"code_function", "code_class"}:
        score += 4
    elif entry.chunk_type == "code_module":
        score += 2

    for term in terms:
        if term in symbol_lower:
            score += 8
            symbol_hits += 1
            exact_hits += 1
        if term in file_lower:
            score += 6
            path_hits += 1
            exact_hits += 1
        elif term in searchable:
            score += 2

    unique_hits = len({term for term in terms if term in searchable})
    score += min(unique_hits, 6)

    if testing_focused:
        if is_test_code:
            score += 8
        if is_fixture_code:
            score += 10
    else:
        if is_test_code:
            score -= 5

    if source_terms & {"cli", "lpm", "command", "commands"}:
        if "/cli/" in file_lower or "/packages/" in file_lower:
            score += 8
    if source_terms & {"cloudformation", "waitcondition", "wait", "stack"} and "cloudformation" in file_lower:
        score += 6
    if source_terms & {"apigateway", "api", "gateway"} and "apigateway" in file_lower:
        score += 6
    if source_terms & {"lambda"} and "lambda_" in file_lower:
        score += 6
    if source_terms & {"s3", "bucket"} and ("/s3/" in file_lower or "fixtures.py" in file_lower):
        score += 6

    if score < MIN_CODE_MATCH_SCORE:
        return None
    return CodeMatch(
        entry=entry,
        score=score,
        exact_hits=exact_hits,
        path_hits=path_hits,
        symbol_hits=symbol_hits,
        unique_hits=unique_hits,
    )


def select_code_context(
    source: TextSource,
    code_sources: list[CodeSource],
    *,
    max_chunks: int = MAX_CODE_MATCHES,
) -> list[CodeMatch]:
    terms = code_search_terms(source)
    matches: list[CodeMatch] = []
    for entry in code_sources:
        match = score_code_source(entry, source, terms)
        if match is not None:
            matches.append(match)

    matches.sort(
        key=lambda item: (
            -item.score,
            -item.exact_hits,
            -item.symbol_hits,
            len(item.entry.raw_content),
            item.entry.source_file,
        )
    )

    if not matches:
        return []
    if matches[0].score < MIN_TOP_CODE_MATCH_SCORE:
        return []

    selected: list[CodeMatch] = []
    seen_files = set()
    total_exact_hits = 0
    for match in matches:
        file_key = normalize_display_path(match.entry.source_file).lower()
        if file_key in seen_files and len(selected) >= max_chunks // 2:
            continue
        selected.append(match)
        seen_files.add(file_key)
        total_exact_hits += match.exact_hits
        if len(selected) >= max_chunks:
            break
    if total_exact_hits == 0:
        return []
    return selected


def evaluate_alignment_quality(source: TextSource, matches: list[CodeMatch], *, mode: str) -> AlignmentDecision:
    if len(matches) < 2:
        return AlignmentDecision(
            keep=False,
            score=0,
            reasons=["fewer than 2 relevant code chunks matched"],
            max_score=matches[0].score if matches else 0,
            total_exact_hits=sum(match.exact_hits for match in matches),
            strong_match_count=sum(1 for match in matches if match.score >= MIN_TOP_CODE_MATCH_SCORE),
            testing_match_count=0,
            unique_related_files=len({normalize_display_path(match.entry.source_file) for match in matches}),
        )

    reasons: list[str] = []
    score = 0
    max_score = matches[0].score
    total_exact_hits = sum(match.exact_hits for match in matches)
    strong_match_count = sum(1 for match in matches if match.score >= MIN_TOP_CODE_MATCH_SCORE)
    unique_related_files = len({normalize_display_path(match.entry.source_file) for match in matches})
    testing_match_count = 0
    for match in matches:
        lowered_file = normalize_display_path(match.entry.source_file).lower()
        if lowered_file.startswith("tests/") or "/tests/" in lowered_file or "fixture" in lowered_file:
            testing_match_count += 1

    if max_score >= 28:
        score += 30
    elif max_score >= 22:
        score += 20
    else:
        reasons.append("top code match is only moderately strong")

    if total_exact_hits >= 5:
        score += 20
    elif total_exact_hits >= 3:
        score += 10
    else:
        reasons.append("too few exact path or symbol anchors")

    if strong_match_count >= 2:
        score += 15
    else:
        reasons.append("only one strong implementation anchor")

    if unique_related_files >= 3:
        score += 10
    else:
        reasons.append("code context is too narrow")

    if mode == "sop":
        if testing_match_count >= 2:
            score += 15
        else:
            reasons.append("SOP row is missing enough test or fixture evidence")

    lowered_path = normalize_display_path(source.source_file).lower()
    lowered_section = (source.section_header or "").strip().lower()
    lowered_title = (source.doc_title or "").strip().lower()

    if mode == "doc" and ("docker.md" in lowered_path or "quickstart" in lowered_section):
        allowed_doc_terms = {"docker", "image", "container", "tag", "cli", "runtime", "bootstrap", "packages"}
        doc_code_terms = set()
        for match in matches:
            doc_code_terms.update(split_identifier_words(match.entry.source_file))
            doc_code_terms.update(split_identifier_words(match.entry.symbol_name))
        if not doc_code_terms & allowed_doc_terms:
            reasons.append("doc row looks broad or operational, but code anchors do not match the topic")

    if mode == "sop" and ("development-environment-setup" in lowered_path or "directory structure" in lowered_section):
        setup_terms = {"docker", "container", "bootstrap", "venv", "fixture", "pytest", "test", "volume", "mount"}
        sop_code_terms = set()
        for match in matches:
            sop_code_terms.update(split_identifier_words(match.entry.source_file))
            sop_code_terms.update(split_identifier_words(match.entry.symbol_name))
        if len(sop_code_terms & setup_terms) < 2:
            reasons.append("setup guidance is linked to unrelated implementation code")

    broad_headers = {"testing in localstack", "development environment setup", "what is localstack?", "overview"}
    if lowered_section in broad_headers or lowered_title in broad_headers:
        if max_score < 24 or strong_match_count < 2:
            reasons.append("broad source section needs stronger subsystem evidence")

    keep = score >= 55 and not reasons
    return AlignmentDecision(
        keep=keep,
        score=score,
        reasons=reasons,
        max_score=max_score,
        total_exact_hits=total_exact_hits,
        strong_match_count=strong_match_count,
        testing_match_count=testing_match_count,
        unique_related_files=unique_related_files,
    )


def code_excerpt(entry: CodeSource) -> str:
    snippet = entry.raw_content
    if len(snippet) > MAX_CONTEXT_SNIPPET_CHARS:
        snippet = snippet[:MAX_CONTEXT_SNIPPET_CHARS].rstrip() + "\n..."
    location = entry.source_file
    if entry.line_start and entry.line_end:
        location += f":{entry.line_start}-{entry.line_end}"
    return (
        f"### Code Evidence - `{entry.symbol_name}` - `{normalize_display_path(location)}`\n"
        f"```{entry.language or 'python'}\n{snippet}\n```"
    )


def format_code_context(entries: list[CodeSource]) -> str:
    return "\n\n".join(code_excerpt(entry) for entry in entries)


def build_related_files(entries: list[CodeSource]) -> list[str]:
    return dedupe_keep_order([normalize_display_path(entry.source_file) for entry in entries])


def build_expected_context(source: TextSource, mode: str) -> str:
    parts = [
        f"Source file: {normalize_display_path(source.source_file)}",
        f"Document title: {source.doc_title}",
    ]
    if source.section_header:
        parts.append(f"Section: {source.section_header}")
    parts.append("")
    parts.append("## Source Context")
    parts.append("")
    parts.append(compact_text(source.raw_content, max_lines=18, max_chars=1800))
    parts.append("")
    if mode == "sop":
        parts.append("Question: Review whether the implementation follows this SOP or operational guidance, and identify the smallest safe correction if not.")
    else:
        parts.append("Question: Review whether the implementation matches this documentation or requirement, and identify the smallest safe correction if not.")
    return "\n".join(parts).strip()


def build_assistant(mode: str, source: TextSource, code_entries: list[CodeSource]) -> str:
    focus = source.section_header or source.doc_title or Path(source.source_file).stem
    review_kind = "SOP / operational guidance" if mode == "sop" else "documentation / requirement"
    bullets = "\n".join(
        f"- [code] {normalize_display_path(entry.source_file)} :: {entry.symbol_name}"
        for entry in code_entries[:4]
    )
    return (
        f"Review target: {focus}\n\n"
        f"Expected source type:\n- {review_kind}\n\n"
        f"Observed implementation anchors:\n{bullets}\n\n"
        "Assessment:\n"
        "- Start with the strongest implementation anchor and verify it directly against the source text.\n"
        "- Compare the expected behavior from the text source against the retrieved implementation.\n"
        "- Call out the mismatch only if the evidence actually supports it.\n\n"
        "Smallest safe update:\n"
        "1. Confirm the relevant file and symbol first.\n"
        "2. Apply the narrowest implementation change that restores alignment.\n"
        "3. Preserve existing upstream and downstream behavior.\n\n"
        "Validation:\n"
        "- Re-run the same review against this source section.\n"
        "- Run the most relevant tests for the touched files.\n"
        "- Confirm the behavior now matches the documented requirement."
    )


def build_record(source: TextSource, code_entries: list[CodeSource], *, adapter: str, mode: str) -> dict:
    code_block = format_code_context(code_entries)
    user = (
        build_expected_context(source, mode)
        + "\n\n## Retrieved Implementation Context\n\n"
        + code_block
    )
    return {
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are an expert implementation reviewer for a coding agent. "
                    "Use the provided text source context and implementation context to determine whether the code "
                    "matches the intended documented behavior. When relevant, explain the mismatch, point to likely "
                    "code locations, and propose the smallest safe update and validation steps."
                ),
            },
            {"role": "user", "content": user},
            {"role": "assistant", "content": build_assistant(mode, source, code_entries)},
        ],
        "adapter": adapter,
        "repo": source.source_repo or "localstack/localstack",
        "source_type": "doc_code_alignment" if mode == "doc" else "sop_code_alignment",
        "source_file": normalize_display_path(source.source_file),
        "doc_title": source.doc_title,
        "section_header": source.section_header,
        "doc_category": source.doc_category or mode,
        "task_family": "requirement_alignment" if mode == "doc" else "procedure_alignment",
        "related_files": build_related_files(code_entries),
        "source_chunks": [source.chunk_id] + [entry.chunk_id for entry in code_entries],
        "code_context_count": len(code_entries),
        "synthetic": True,
        "verified": False,
    }


def build_audit_row(source: TextSource, matches: list[CodeMatch], decision: AlignmentDecision, *, adapter: str, mode: str) -> dict:
    return {
        "adapter": adapter,
        "mode": mode,
        "source_file": normalize_display_path(source.source_file),
        "doc_title": source.doc_title,
        "section_header": source.section_header,
        "decision": "keep" if decision.keep else "drop",
        "quality_score": decision.score,
        "quality_reasons": decision.reasons,
        "match_summary": {
            "top_score": decision.max_score,
            "total_exact_hits": decision.total_exact_hits,
            "strong_match_count": decision.strong_match_count,
            "testing_match_count": decision.testing_match_count,
            "unique_related_files": decision.unique_related_files,
        },
        "related_files": [
            {
                "source_file": normalize_display_path(match.entry.source_file),
                "symbol_name": match.entry.symbol_name,
                "score": match.score,
                "exact_hits": match.exact_hits,
                "path_hits": match.path_hits,
                "symbol_hits": match.symbol_hits,
                "unique_hits": match.unique_hits,
            }
            for match in matches
        ],
    }


def dedupe_rows(rows: list[dict]) -> list[dict]:
    seen = set()
    out = []
    for row in rows:
        key = (
            row.get("adapter"),
            row.get("source_file"),
            row.get("section_header"),
            row["messages"][1]["content"],
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


def build_rows(
    text_sources: list[TextSource],
    code_sources: list[CodeSource],
    *,
    adapter: str,
    mode: str,
) -> tuple[list[dict], list[dict]]:
    rows: list[dict] = []
    audit_rows: list[dict] = []
    for source in text_sources:
        matches = select_code_context(source, code_sources)
        decision = evaluate_alignment_quality(source, matches, mode=mode)
        audit_rows.append(build_audit_row(source, matches, decision, adapter=adapter, mode=mode))
        if not decision.keep:
            continue
        code_entries = [match.entry for match in matches]
        rows.append(build_record(source, code_entries, adapter=adapter, mode=mode))
    return dedupe_rows(rows), audit_rows


def validate_jsonl(output_path: Path) -> dict:
    total = 0
    invalid_json = 0
    missing_fields = 0
    empty_assistant = 0
    duplicates = 0
    seen = set()

    with output_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            total += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                invalid_json += 1
                continue
            if not all(key in row for key in ("messages", "adapter", "source_file", "related_files", "verified")):
                missing_fields += 1
                continue
            if len(row["messages"]) < 3:
                missing_fields += 1
                continue
            assistant = (row["messages"][2].get("content", "") or "").strip()
            if not assistant:
                empty_assistant += 1
            key = (row.get("source_file"), row["messages"][1]["content"])
            if key in seen:
                duplicates += 1
            seen.add(key)

    return {
        output_path.name: {
            "total_rows": total,
            "invalid_json_lines": invalid_json,
            "missing_fields_or_roles": missing_fields,
            "empty_assistant": empty_assistant,
            "duplicate_rows": duplicates,
            "valid_rows_estimate": max(total - invalid_json - missing_fields - empty_assistant, 0),
        }
    }


def write_dataset(
    output_dir: Path,
    output_file: str,
    rows: list[dict],
    summary_payload: dict,
    audit_rows: list[dict],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / output_file
    with output_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=True), encoding="utf-8")

    validation_path = output_dir / "validation_report.json"
    validation_path.write_text(json.dumps(validate_jsonl(output_path), indent=2, ensure_ascii=True), encoding="utf-8")

    audit_path = output_dir / "audit_report.json"
    audit_payload = {
        "total_sources_reviewed": len(audit_rows),
        "kept_rows": sum(1 for row in audit_rows if row["decision"] == "keep"),
        "dropped_rows": sum(1 for row in audit_rows if row["decision"] == "drop"),
        "rows": audit_rows,
    }
    audit_path.write_text(json.dumps(audit_payload, indent=2, ensure_ascii=True), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build doc_guard and sop_guard training JSONL from stored chunks.")
    parser.add_argument("--docs-output-dir", default="training_data/docs", help="Directory for doc training JSONL files")
    parser.add_argument("--sops-output-dir", default="training_data/sops", help="Directory for SOP training JSONL files")
    args = parser.parse_args()

    print("Step 1/3: Loading doc, SOP, and code chunks from Qdrant...")
    doc_sources = load_text_sources(DOCS_COLLECTION)
    sop_sources = load_text_sources(SOPS_COLLECTION)
    code_sources = load_code_sources()

    if not code_sources:
        raise SystemExit("No code chunks were found in code_chunks. Ingest code before creating doc/SOP training data.")
    if not doc_sources:
        raise SystemExit("No doc chunks were found in doc_chunks. Ingest docs before creating doc training data.")
    if not sop_sources:
        raise SystemExit("No SOP chunks were found in sop_chunks. Ingest SOPs before creating SOP training data.")

    print(f"  doc chunks: {len(doc_sources)}")
    print(f"  sop chunks: {len(sop_sources)}")
    print(f"  code chunks: {len(code_sources)}")

    print("Step 2/3: Building aligned records...")
    doc_rows, doc_audit = build_rows(doc_sources, code_sources, adapter="doc_guard", mode="doc")
    sop_rows, sop_audit = build_rows(sop_sources, code_sources, adapter="sop_guard", mode="sop")
    print(f"  doc_guard: {len(doc_rows)}")
    print(f"  sop_guard: {len(sop_rows)}")

    print("Step 3/3: Writing JSONL outputs...")
    docs_output_dir = Path(args.docs_output_dir)
    sops_output_dir = Path(args.sops_output_dir)

    write_dataset(
        docs_output_dir,
        "doc_guard.jsonl",
        doc_rows,
        {
            "source_collection": DOCS_COLLECTION,
            "text_chunk_count": len(doc_sources),
            "code_chunk_count": len(code_sources),
            "written_counts": {
                "doc_guard": {
                    "selected": len(doc_rows),
                    "written_file": str(docs_output_dir / "doc_guard.jsonl"),
                }
            },
            "audit": {
                "kept": sum(1 for row in doc_audit if row["decision"] == "keep"),
                "dropped": sum(1 for row in doc_audit if row["decision"] == "drop"),
                "audit_file": str(docs_output_dir / "audit_report.json"),
            },
        },
        doc_audit,
    )
    write_dataset(
        sops_output_dir,
        "sop_guard.jsonl",
        sop_rows,
        {
            "source_collection": SOPS_COLLECTION,
            "text_chunk_count": len(sop_sources),
            "code_chunk_count": len(code_sources),
            "written_counts": {
                "sop_guard": {
                    "selected": len(sop_rows),
                    "written_file": str(sops_output_dir / "sop_guard.jsonl"),
                }
            },
            "audit": {
                "kept": sum(1 for row in sop_audit if row["decision"] == "keep"),
                "dropped": sum(1 for row in sop_audit if row["decision"] == "drop"),
                "audit_file": str(sops_output_dir / "audit_report.json"),
            },
        },
        sop_audit,
    )

    print("")
    print("Done.")
    print(f"Docs JSONL output directory: {docs_output_dir.resolve()}")
    print(f"SOP JSONL output directory:  {sops_output_dir.resolve()}")


if __name__ == "__main__":
    main()
