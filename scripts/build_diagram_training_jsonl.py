"""
Build architecture-aligned diagram training JSONL from image chunks and code chunks.

This exporter is intentionally aligned with the runtime adapter the project needs:
diagram context + related implementation context -> architecture/code review output.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import settings


SYSTEM_PROMPT = (
    "You are an expert architecture reviewer for a coding agent. "
    "Use the provided diagram context and implementation context to check whether the code matches "
    "the intended architecture. When relevant, explain the mismatch, point to likely code locations, "
    "and propose the smallest safe implementation update and validation steps."
)

OUTPUT_FILE = "architecture_guard.jsonl"
MIN_CODE_MATCH_SCORE = 10
MAX_CONTEXT_SNIPPET_CHARS = 1200
MAX_COMPONENTS_PER_DIAGRAM = 10
MAX_CONNECTIONS_PER_DIAGRAM = 10
MAX_FLOW_STEPS_PER_DIAGRAM = 8
TEST_FILE_HINTS = ("/tests/", "\\tests\\", "/test_", "\\test_")

STOPWORDS = {
    "the",
    "and",
    "for",
    "that",
    "with",
    "from",
    "into",
    "this",
    "these",
    "those",
    "their",
    "then",
    "than",
    "when",
    "what",
    "where",
    "which",
    "while",
    "through",
    "using",
    "used",
    "user",
    "request",
    "response",
    "service",
    "system",
    "diagram",
    "layer",
    "stage",
    "flow",
    "step",
    "component",
    "optional",
}


@dataclass
class DiagramSource:
    diagram_key: str
    image_path: str
    title: str
    diagram_type: str = ""
    sections: dict[str, str] = field(default_factory=dict)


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


def normalize_text(text: str) -> str:
    return re.sub(r"\r\n?", "\n", (text or "")).strip()


def normalize_display_path(path: str, *, diagram: bool = False) -> str:
    raw = str(path or "").strip()
    if not raw:
        return raw

    normalized = raw.replace("\\", "/")
    lowered = normalized.lower()

    if diagram:
        return f"diagram/{Path(raw).name}"

    marker = "/localstack/"
    index = lowered.find(marker)
    if index >= 0:
        return normalized[index + len(marker):]

    try:
        return str(Path(raw).resolve().relative_to(PROJECT_ROOT)).replace("\\", "/")
    except Exception:
        return normalized


def strip_repeated_heading(text: str, label: str) -> str:
    pattern = re.compile(rf"(?im)^\s*{re.escape(label)}\s*:\s*")
    cleaned = normalize_text(text)
    while True:
        updated = pattern.sub("", cleaned, count=1).strip()
        if updated == cleaned:
            return cleaned
        cleaned = updated


def clean_section(name: str, text: str) -> str:
    text = normalize_text(text)
    if not text:
        return ""
    label = name.replace("_", " ")
    text = strip_repeated_heading(text, label)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_labeled_blocks(text: str) -> dict[str, str]:
    text = normalize_text(text)
    if not text:
        return {}

    blocks: dict[str, str] = {}
    current_key = None
    current_lines: list[str] = []

    def flush() -> None:
        nonlocal current_key, current_lines
        if current_key and current_lines:
            blocks[current_key] = clean_section(current_key, "\n".join(current_lines))
        current_key = None
        current_lines = []

    for line in text.splitlines():
        stripped = line.strip()
        match = re.match(r"^([A-Za-z][A-Za-z0-9 _/\-]{1,80})\s*:\s*(.*)$", stripped)
        if match:
            label = match.group(1).strip().lower().replace(" ", "_").replace("-", "_")
            if label in {"diagram_type", "overview", "components", "connections", "system_flow", "training_notes"}:
                flush()
                current_key = label
                inline = match.group(2).strip()
                if inline:
                    current_lines.append(inline)
                continue
        if current_key:
            current_lines.append(line)
    flush()
    return {key: value for key, value in blocks.items() if value}


def extract_diagram_type(full_text: str, fallback_text: str) -> str:
    for candidate in (normalize_text(full_text), normalize_text(fallback_text)):
        if not candidate:
            continue
        match = re.search(r"(?im)^diagram type:\s*(.+)$", candidate)
        if match:
            return match.group(1).strip()
        match = re.search(r"(?im)^type:\s*(.+)$", candidate)
        if match:
            return match.group(1).strip()
    return "technical architecture diagram"


def extract_top_level_bullets(text: str) -> list[str]:
    items: list[str] = []
    for line in normalize_text(text).splitlines():
        if not line.startswith("- "):
            continue
        candidate = line[2:].strip()
        if candidate:
            items.append(candidate)
    return items


def extract_components(text: str) -> list[str]:
    components: list[str] = []
    for item in extract_top_level_bullets(text):
        candidate = item
        if " - " in candidate:
            candidate = candidate.split(" - ", 1)[0].strip()
        if ":" in candidate and len(candidate.split(":", 1)[0].split()) <= 6:
            candidate = candidate.split(":", 1)[0].strip()
        candidate = re.sub(r"\s+\(.*?\)$", "", candidate).strip()
        if candidate and candidate not in components:
            components.append(candidate)
    return components


def extract_connections(text: str) -> list[str]:
    items = []
    for item in extract_top_level_bullets(text):
        if any(token in item for token in ("->", "\u2192", "<-", "\u2190", "--", "=>")) or " to " in item.lower():
            items.append(item)
    return items


def extract_flow_steps(text: str) -> list[str]:
    steps = []
    for line in normalize_text(text).splitlines():
        match = re.match(r"^\s*\d+\.\s+(.*)$", line)
        if match:
            step = match.group(1).strip()
            if step:
                steps.append(step)
    return steps


def compact_text(text: str, *, max_lines: int = 8, max_chars: int = 900) -> str:
    lines = [line.rstrip() for line in normalize_text(text).splitlines() if line.strip()]
    if not lines:
        return ""
    compact = "\n".join(lines[:max_lines]).strip()
    if len(compact) > max_chars:
        compact = compact[:max_chars].rstrip() + " ..."
    return compact


def is_test_file(path: str) -> bool:
    lowered = path.lower()
    return any(token in lowered for token in TEST_FILE_HINTS)


def has_term_overlap(text: str, terms: list[str]) -> bool:
    lowered = text.lower()
    return any(term in lowered for term in terms if term)


def related_connections(diagram: DiagramSource, label: str, *, limit: int = 4) -> list[str]:
    terms = split_identifier_words(label) or [label.lower()]
    matches = [item for item in extract_connections(diagram.sections.get("connections", "")) if has_term_overlap(item, terms)]
    return matches[:limit]


def related_flow_steps(diagram: DiagramSource, label: str, *, limit: int = 4) -> list[str]:
    terms = split_identifier_words(label) or [label.lower()]
    matches = [item for item in extract_flow_steps(diagram.sections.get("system_flow", "")) if has_term_overlap(item, terms)]
    return matches[:limit]


def overview_summary(diagram: DiagramSource) -> str:
    return compact_text(diagram.sections.get("overview", ""), max_lines=6, max_chars=700)


def build_architecture_context(diagram: DiagramSource) -> str:
    components = extract_components(diagram.sections.get("components", ""))[:MAX_COMPONENTS_PER_DIAGRAM]
    connections = extract_connections(diagram.sections.get("connections", ""))[:MAX_CONNECTIONS_PER_DIAGRAM]
    flow_steps = extract_flow_steps(diagram.sections.get("system_flow", ""))[:MAX_FLOW_STEPS_PER_DIAGRAM]
    parts = []
    if overview_summary(diagram):
        parts.append(f"Overview:\n{overview_summary(diagram)}")
    if components:
        parts.append("Key Components:\n" + "\n".join(f"- {item}" for item in components))
    if connections:
        parts.append("Key Connections:\n" + "\n".join(f"- {item}" for item in connections))
    if flow_steps:
        parts.append("Key Flow Steps:\n" + "\n".join(f"- {item}" for item in flow_steps))
    return "\n\n".join(parts).strip()


def build_component_context(diagram: DiagramSource, component: str, expected: str) -> str:
    parts = []
    if overview_summary(diagram):
        parts.append(f"Overview:\n{overview_summary(diagram)}")
    parts.append(f"Target Component:\n- {component}")
    if expected:
        parts.append(f"Expected Role:\n{compact_text(expected, max_lines=8, max_chars=600)}")
    conn = related_connections(diagram, component)
    if conn:
        parts.append("Related Connections:\n" + "\n".join(f"- {item}" for item in conn))
    flow = related_flow_steps(diagram, component)
    if flow:
        parts.append("Related Flow Steps:\n" + "\n".join(f"- {item}" for item in flow))
    return "\n\n".join(parts).strip()


def build_connection_context(diagram: DiagramSource, connection: str, expected: str) -> str:
    parts = []
    if overview_summary(diagram):
        parts.append(f"Overview:\n{overview_summary(diagram)}")
    parts.append(f"Target Connection:\n- {connection}")
    if expected:
        parts.append(f"Expected Behavior:\n{compact_text(expected, max_lines=8, max_chars=600)}")
    return "\n\n".join(parts).strip()


def build_flow_context(diagram: DiagramSource, step: str, expected: str) -> str:
    parts = []
    if overview_summary(diagram):
        parts.append(f"Overview:\n{overview_summary(diagram)}")
    parts.append(f"Target Flow Step:\n- {step}")
    if expected:
        parts.append(f"Expected Ordering:\n{compact_text(expected, max_lines=8, max_chars=500)}")
    return "\n\n".join(parts).strip()


def should_keep_component(diagram: DiagramSource, component: str) -> bool:
    expected = extract_expected_component_text(diagram, component).lower()
    lowered = component.lower()
    if "external caller/consumer" in expected:
        return False
    if lowered in {"client / sdk / terraform / awslocal", "client"}:
        return False
    return True


def split_identifier_words(text: str) -> list[str]:
    raw = re.sub(r"[^A-Za-z0-9_/]+", " ", text or "")
    words: list[str] = []
    for token in raw.split():
        pieces = re.sub(r"([a-z])([A-Z])", r"\1 \2", token).split()
        for piece in pieces:
            lowered = piece.lower()
            if len(lowered) >= 3 and lowered not in STOPWORDS:
                words.append(lowered)
    return words


def dedupe_keep_order(items: list[str]) -> list[str]:
    seen = set()
    out = []
    for item in items:
        if not item or item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def build_section_bundle(diagram: DiagramSource, section_names: list[str]) -> str:
    parts = []
    for name in section_names:
        content = clean_section(name, diagram.sections.get(name, ""))
        if not content:
            continue
        label = name.replace("_", " ").title()
        parts.append(f"{label}:\n{content}")
    return "\n\n".join(parts).strip()


def load_diagram_sources(diagram_dir: Path) -> list[DiagramSource]:
    try:
        from qdrant_client import QdrantClient
    except ImportError as exc:
        raise SystemExit("qdrant-client is required to export diagram training data.") from exc

    client = QdrantClient(path=settings.qdrant.path)
    collection = settings.qdrant.images_collection
    image_names = {path.name.lower() for path in diagram_dir.glob("*") if path.is_file()}
    by_key: dict[str, DiagramSource] = {}

    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection,
            offset=offset,
            limit=256,
            with_payload=True,
            with_vectors=False,
        )
        for point in points:
            payload = point.payload or {}
            image_path = str(payload.get("image_path") or payload.get("source_file") or "")
            if not image_path:
                continue
            if image_names and Path(image_path).name.lower() not in image_names:
                continue

            key = Path(image_path).name.lower()
            diagram = by_key.get(key)
            if diagram is None:
                diagram = DiagramSource(
                    diagram_key=key,
                    image_path=image_path,
                    title=str(payload.get("doc_title") or Path(image_path).stem),
                )
                by_key[key] = diagram

            section_header = str(payload.get("section_header") or "").strip().lower()
            raw_content = normalize_text(str(payload.get("raw_content") or payload.get("text") or ""))
            full_description = normalize_text(str(payload.get("image_description") or ""))

            if section_header and raw_content:
                diagram.sections[section_header] = clean_section(section_header, raw_content)
            if full_description and "full_diagram_description" not in diagram.sections:
                diagram.sections["full_diagram_description"] = clean_section("full_diagram_description", full_description)
            if not diagram.diagram_type:
                diagram.diagram_type = extract_diagram_type(full_description, raw_content)

        if offset is None:
            break

    diagrams: list[DiagramSource] = []
    for diagram in by_key.values():
        parsed = parse_labeled_blocks(diagram.sections.get("full_diagram_description", ""))
        for key in ("overview", "components", "connections", "system_flow", "training_notes"):
            if key not in diagram.sections and parsed.get(key):
                diagram.sections[key] = parsed[key]
        if not diagram.diagram_type:
            diagram.diagram_type = extract_diagram_type(
                diagram.sections.get("full_diagram_description", ""),
                diagram.sections.get("overview", ""),
            )
        diagrams.append(diagram)

    return sorted(diagrams, key=lambda item: item.diagram_key)


def load_code_sources() -> list[CodeSource]:
    try:
        from qdrant_client import QdrantClient
    except ImportError as exc:
        raise SystemExit("qdrant-client is required to export diagram training data.") from exc

    client = QdrantClient(path=settings.qdrant.path)
    collection = settings.qdrant.code_collection
    entries: list[CodeSource] = []

    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection,
            offset=offset,
            limit=256,
            with_payload=True,
            with_vectors=False,
        )
        for point in points:
            payload = point.payload or {}
            raw = normalize_text(str(payload.get("raw_content") or payload.get("text") or ""))
            source_file = str(payload.get("source_file") or "")
            if not raw or not source_file:
                continue
            symbol_name = str(
                payload.get("function_name")
                or payload.get("class_name")
                or Path(source_file).stem
            )
            searchable = " ".join(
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
                    searchable_text=searchable,
                    line_start=payload.get("line_start"),
                    line_end=payload.get("line_end"),
                )
            )
        if offset is None:
            break

    return entries


def code_search_terms(diagram: DiagramSource, focus_label: str, expected_text: str) -> list[str]:
    terms: list[str] = []
    terms.append(focus_label.lower())
    terms.extend(split_identifier_words(focus_label))
    terms.extend(split_identifier_words(expected_text))
    terms.extend(split_identifier_words(diagram.title))
    terms.extend(split_identifier_words(diagram.diagram_type))
    for component in extract_components(diagram.sections.get("components", ""))[:8]:
        terms.append(component.lower())
        terms.extend(split_identifier_words(component))
    return dedupe_keep_order(terms)


def score_code_source(entry: CodeSource, terms: list[str]) -> int:
    score = 0
    file_lower = entry.source_file.lower()
    symbol_lower = entry.symbol_name.lower()
    searchable = entry.searchable_text
    if entry.chunk_type in {"function", "class", "method"}:
        score += 5
    elif entry.chunk_type == "file":
        score += 2
    if is_test_file(entry.source_file):
        score -= 8
    for term in terms:
        if not term:
            continue
        if term in symbol_lower:
            score += 14
        elif term in file_lower:
            score += 10
        elif term in searchable:
            score += 3
        for token in split_identifier_words(term):
            if token in symbol_lower:
                score += 4
            elif token in file_lower:
                score += 3
            elif token in searchable:
                score += 1
    return score


def select_code_context(
    code_sources: list[CodeSource],
    diagram: DiagramSource,
    focus_label: str,
    expected_text: str,
    *,
    max_chunks: int = 4,
) -> list[CodeMatch]:
    terms = code_search_terms(diagram, focus_label, expected_text)
    ranked: list[CodeMatch] = []
    for entry in code_sources:
        score = score_code_source(entry, terms)
        if score >= MIN_CODE_MATCH_SCORE:
            ranked.append(CodeMatch(entry=entry, score=score))
    ranked.sort(key=lambda item: (-item.score, item.entry.source_file, item.entry.symbol_name))

    selected: list[CodeMatch] = []
    seen = set()
    selected_tests: list[CodeMatch] = []
    for match in ranked:
        entry = match.entry
        key = (entry.source_file, entry.symbol_name)
        if key in seen:
            continue
        seen.add(key)
        if is_test_file(entry.source_file):
            selected_tests.append(match)
            continue
        selected.append(match)
        if len(selected) >= max_chunks:
            break
    for match in selected_tests:
        if len(selected) >= max_chunks:
            break
        selected.append(match)
    return selected


def format_code_context(entries: list[CodeMatch]) -> str:
    if not entries:
        return "No directly matched implementation context was retrieved."

    parts = []
    for index, match in enumerate(entries, start=1):
        entry = match.entry
        location = normalize_display_path(entry.source_file)
        if entry.line_start is not None and entry.line_end is not None:
            location = f"{location}:{entry.line_start}-{entry.line_end}"
        snippet = entry.raw_content
        if len(snippet) > MAX_CONTEXT_SNIPPET_CHARS:
            snippet = snippet[:MAX_CONTEXT_SNIPPET_CHARS].rstrip() + "\n... truncated for training context ..."
        parts.append(
            f"### Code Evidence [{index}] {entry.symbol_name} - `{location}` (match_score={match.score})\n"
            f"```{entry.language}\n{snippet}\n```"
        )
    return "\n\n".join(parts)


def extract_expected_component_text(diagram: DiagramSource, component: str) -> str:
    components_text = clean_section("components", diagram.sections.get("components", ""))
    connections_text = clean_section("connections", diagram.sections.get("connections", ""))
    flow_text = clean_section("system_flow", diagram.sections.get("system_flow", ""))
    evidence = []
    for text in (components_text, connections_text, flow_text):
        for line in normalize_text(text).splitlines():
            if component.lower() in line.lower():
                evidence.append(line.strip())
    return "\n".join(dedupe_keep_order(evidence[:8])) or component


def extract_expected_connection_text(diagram: DiagramSource, connection: str) -> str:
    flow_text = clean_section("system_flow", diagram.sections.get("system_flow", ""))
    evidence = [connection]
    endpoints = split_identifier_words(connection)
    for line in normalize_text(flow_text).splitlines():
        lowered = line.lower()
        if any(token in lowered for token in endpoints):
            evidence.append(line.strip())
    return "\n".join(dedupe_keep_order(evidence[:8]))


def extract_expected_flow_text(diagram: DiagramSource, step: str) -> str:
    flow_steps = extract_flow_steps(diagram.sections.get("system_flow", ""))
    try:
        index = flow_steps.index(step)
    except ValueError:
        return step
    context = []
    if index > 0:
        context.append(f"Previous: {flow_steps[index - 1]}")
    context.append(f"Current: {flow_steps[index]}")
    if index + 1 < len(flow_steps):
        context.append(f"Next: {flow_steps[index + 1]}")
    return "\n".join(context)


def build_related_files(entries: list[CodeMatch]) -> list[str]:
    files = []
    for match in entries:
        entry = match.entry
        display = normalize_display_path(entry.source_file)
        if display not in files:
            files.append(display)
    return files[:10]


def build_review_answer(
    *,
    focus_label: str,
    expected_text: str,
    code_entries: list[CodeMatch],
    review_kind: str,
) -> str:
    lines = [f"Architecture target: {focus_label}", ""]
    expected = compact_text(expected_text or focus_label, max_lines=10, max_chars=900)
    lines.extend(["Expected architecture signal:", f"- {expected}", ""])

    if code_entries:
        lines.append("Observed implementation anchors:")
        for match in code_entries:
            entry = match.entry
            kind = "test" if is_test_file(entry.source_file) else "code"
            lines.append(f"- [{kind}] {normalize_display_path(entry.source_file)} :: {entry.symbol_name} (score={match.score})")
    else:
        lines.extend(
            [
                "Observed implementation anchors:",
                "- No strong implementation anchor was retrieved for this architecture target.",
            ]
        )
    lines.append("")

    lines.append("Assessment:")
    if not code_entries:
        lines.append("- Coverage is weak. Treat this as either a missing implementation area or a retrieval gap.")
    elif all(is_test_file(match.entry.source_file) for match in code_entries):
        lines.append("- Only test evidence matched. Verify the production implementation path before changing tests.")
    elif code_entries[0].score >= 24:
        lines.append("- Strong implementation anchor found. Start review at the highest-ranked production symbol.")
    else:
        lines.append("- Partial implementation anchor found. Review the surrounding call path before patching.")

    if review_kind == "component":
        lines.append("- Check that the component responsibility and its immediate upstream/downstream links are present.")
    elif review_kind == "connection":
        lines.append("- Check that the handoff between the two architectural endpoints exists in the same direction.")
    elif review_kind == "flow":
        lines.append("- Check that the pipeline ordering is preserved and that inputs flow into the next step.")
    else:
        lines.append("- Check the gateway/handler/router/provider chain end-to-end against the diagram.")
    lines.append("")

    lines.append("Smallest safe update:")
    if code_entries:
        primary = code_entries[0].entry
        lines.append(f"1. Start with `{normalize_display_path(primary.source_file)}` and symbol `{primary.symbol_name}`.")
    else:
        lines.append("1. Locate the nearest gateway/router/handler/provider module for this target.")

    if review_kind == "component":
        lines.extend(
            [
                "2. Add or correct the component responsibility without changing unrelated paths.",
                "3. Wire only the missing interaction points that the diagram explicitly requires.",
            ]
        )
    elif review_kind == "connection":
        lines.extend(
            [
                "2. Add or correct the direct handoff/call edge for this relationship.",
                "3. Keep the change narrow and preserve existing upstream/downstream behavior.",
            ]
        )
    elif review_kind == "flow":
        lines.extend(
            [
                "2. Restore the missing ordering constraint or pipeline step.",
                "3. Verify data from the previous step is available before the next step executes.",
            ]
        )
    else:
        lines.extend(
            [
                "2. Confirm each major architecture stage has a concrete code anchor.",
                "3. Patch the smallest gateway/router/handler/provider surface that closes the gap.",
            ]
        )

    lines.extend(
        [
            "",
            "Validation:",
            "- Re-run the architecture review query for the same diagram target.",
            "- Run the most relevant service or handler tests for the touched files.",
            "- Confirm the architectural order and responsibilities still match the diagram.",
        ]
    )
    return "\n".join(lines).strip()


def build_record(
    *,
    diagram: DiagramSource,
    user: str,
    assistant: str,
    source_sections: list[str],
    task_family: str,
    related_files: list[str],
    code_context_count: int,
) -> dict:
    component_tags = extract_components(diagram.sections.get("components", ""))[:20]
    flow_tags = extract_flow_steps(diagram.sections.get("system_flow", ""))[:20]
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "adapter": "architecture_guard",
        "repo": "localstack/localstack",
        "source_type": "diagram_code_alignment",
        "diagram_file": normalize_display_path(diagram.image_path, diagram=True),
        "diagram_title": diagram.title,
        "diagram_type": diagram.diagram_type,
        "source_sections": source_sections,
        "component_tags": component_tags,
        "flow_tags": flow_tags,
        "task_family": task_family,
        "quality_tier": "curated",
        "synthetic": True,
        "verified": False,
        "related_files": related_files,
        "code_context_count": code_context_count,
    }


def top_level_examples(diagram: DiagramSource, code_sources: list[CodeSource]) -> list[dict]:
    full_bundle = build_architecture_context(diagram)
    architecture_focus = "overall architecture"
    code_context = select_code_context(code_sources, diagram, architecture_focus, full_bundle, max_chunks=5)
    if len(code_context) < 2:
        return []
    code_block = format_code_context(code_context)
    related_files = build_related_files(code_context)
    assistant = build_review_answer(
        focus_label=architecture_focus,
        expected_text=full_bundle,
        code_entries=code_context,
        review_kind="architecture",
    )
    user = (
        f"Diagram file: {normalize_display_path(diagram.image_path, diagram=True)}\n"
        f"Diagram type: {diagram.diagram_type}\n\n"
        f"## Diagram Context\n\n{full_bundle}\n\n"
        f"## Retrieved Implementation Context\n\n{code_block}\n\n"
        "Question: Review whether the implementation matches the overall architecture and identify the smallest safe update if not."
    )
    return [
        build_record(
            diagram=diagram,
            user=user,
            assistant=assistant,
            source_sections=["overview", "components", "connections", "system_flow"],
            task_family="architecture_review",
            related_files=related_files,
            code_context_count=len(code_context),
        )
    ]


def component_examples(diagram: DiagramSource, code_sources: list[CodeSource]) -> list[dict]:
    rows = []
    for component in extract_components(diagram.sections.get("components", ""))[:MAX_COMPONENTS_PER_DIAGRAM]:
        if not should_keep_component(diagram, component):
            continue
        expected = extract_expected_component_text(diagram, component)
        full_bundle = build_component_context(diagram, component, expected)
        code_context = select_code_context(code_sources, diagram, component, expected, max_chunks=4)
        if not code_context:
            continue
        code_block = format_code_context(code_context)
        assistant = build_review_answer(
            focus_label=component,
            expected_text=expected,
            code_entries=code_context,
            review_kind="component",
        )
        related_files = build_related_files(code_context)
        user = (
            f"Diagram file: {normalize_display_path(diagram.image_path, diagram=True)}\n"
            f"Diagram type: {diagram.diagram_type}\n\n"
            f"## Diagram Context\n\n{full_bundle}\n\n"
            f"## Retrieved Implementation Context\n\n{code_block}\n\n"
            f"Question: Review whether the implementation covers the diagram component '{component}' and identify the smallest safe update if needed."
        )
        rows.append(
            build_record(
                diagram=diagram,
                user=user,
                assistant=assistant,
                source_sections=["components", "connections", "system_flow"],
                task_family="component_alignment",
                related_files=related_files,
                code_context_count=len(code_context),
            )
        )
    return rows


def connection_examples(diagram: DiagramSource, code_sources: list[CodeSource]) -> list[dict]:
    rows = []
    for connection in extract_connections(diagram.sections.get("connections", ""))[:MAX_CONNECTIONS_PER_DIAGRAM]:
        expected = extract_expected_connection_text(diagram, connection)
        full_bundle = build_connection_context(diagram, connection, expected)
        code_context = select_code_context(code_sources, diagram, connection, expected, max_chunks=4)
        if not code_context:
            continue
        code_block = format_code_context(code_context)
        assistant = build_review_answer(
            focus_label=connection,
            expected_text=expected,
            code_entries=code_context,
            review_kind="connection",
        )
        related_files = build_related_files(code_context)
        user = (
            f"Diagram file: {normalize_display_path(diagram.image_path, diagram=True)}\n"
            f"Diagram type: {diagram.diagram_type}\n\n"
            f"## Diagram Context\n\n{full_bundle}\n\n"
            f"## Retrieved Implementation Context\n\n{code_block}\n\n"
            f"Question: Review whether the implementation preserves the architectural relationship '{connection}'."
        )
        rows.append(
            build_record(
                diagram=diagram,
                user=user,
                assistant=assistant,
                source_sections=["components", "connections", "system_flow"],
                task_family="connection_alignment",
                related_files=related_files,
                code_context_count=len(code_context),
            )
        )
    return rows


def flow_examples(diagram: DiagramSource, code_sources: list[CodeSource]) -> list[dict]:
    rows = []
    for step in extract_flow_steps(diagram.sections.get("system_flow", ""))[:MAX_FLOW_STEPS_PER_DIAGRAM]:
        expected = extract_expected_flow_text(diagram, step)
        full_bundle = build_flow_context(diagram, step, expected)
        code_context = select_code_context(code_sources, diagram, step, expected, max_chunks=4)
        if not code_context:
            continue
        code_block = format_code_context(code_context)
        assistant = build_review_answer(
            focus_label=step,
            expected_text=expected,
            code_entries=code_context,
            review_kind="flow",
        )
        related_files = build_related_files(code_context)
        user = (
            f"Diagram file: {normalize_display_path(diagram.image_path, diagram=True)}\n"
            f"Diagram type: {diagram.diagram_type}\n\n"
            f"## Diagram Context\n\n{full_bundle}\n\n"
            f"## Retrieved Implementation Context\n\n{code_block}\n\n"
            f"Question: Review whether the implementation preserves the flow step '{step}' and identify the narrowest fix if it does not."
        )
        rows.append(
            build_record(
                diagram=diagram,
                user=user,
                assistant=assistant,
                source_sections=["overview", "connections", "system_flow"],
                task_family="flow_alignment",
                related_files=related_files,
                code_context_count=len(code_context),
            )
        )
    return rows


def build_examples(diagrams: list[DiagramSource], code_sources: list[CodeSource]) -> list[dict]:
    rows: list[dict] = []
    for diagram in diagrams:
        rows.extend(top_level_examples(diagram, code_sources))
        rows.extend(component_examples(diagram, code_sources))
        rows.extend(connection_examples(diagram, code_sources))
        rows.extend(flow_examples(diagram, code_sources))
    return dedupe_rows(rows)


def dedupe_rows(rows: list[dict]) -> list[dict]:
    seen = set()
    out = []
    for row in rows:
        key = (
            row.get("adapter"),
            row.get("diagram_file"),
            row.get("task_family"),
            row["messages"][1]["content"],
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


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
            if not all(key in row for key in ("messages", "adapter", "diagram_file", "related_files", "verified")):
                missing_fields += 1
                continue
            if len(row["messages"]) < 3:
                missing_fields += 1
                continue
            assistant = (row["messages"][2].get("content", "") or "").strip()
            if not assistant:
                empty_assistant += 1
            key = (row.get("diagram_file"), row["messages"][1]["content"])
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build architecture_guard training JSONL from stored diagram and code chunks."
    )
    parser.add_argument("--diagram-dir", default="diagram", help="Directory containing the original diagram files")
    parser.add_argument("--output-dir", default="training_data/diagram", help="Directory for diagram JSONL files")
    parser.add_argument(
        "--candidates-output",
        default="notes/diagram_candidates.json",
        help="Intermediate JSON summary path",
    )
    args = parser.parse_args()

    diagram_dir = Path(args.diagram_dir).resolve()
    if not diagram_dir.exists():
        raise SystemExit(f"Diagram directory does not exist: {diagram_dir}")

    candidates_output = Path(args.candidates_output)
    candidates_output.parent.mkdir(parents=True, exist_ok=True)

    print("Step 1/2: Loading diagram chunks and implementation chunks from Qdrant...")
    diagrams = load_diagram_sources(diagram_dir)
    if not diagrams:
        raise SystemExit("No diagram chunks were found in image_chunks for the provided diagram directory.")
    code_sources = load_code_sources()
    if not code_sources:
        raise SystemExit("No code chunks were found in code_chunks. Ingest code before exporting diagram training data.")

    rows = build_examples(diagrams, code_sources)
    candidate_payload = {
        "diagram_dir": str(diagram_dir),
        "diagram_count": len(diagrams),
        "code_chunk_count": len(code_sources),
        "counts": {"architecture_guard": len(rows)},
        "diagrams": [
            {
                "diagram_file": diagram.image_path,
                "diagram_title": diagram.title,
                "diagram_type": diagram.diagram_type,
                "available_sections": sorted(key for key, value in diagram.sections.items() if value),
            }
            for diagram in diagrams
        ],
    }
    candidates_output.write_text(json.dumps(candidate_payload, indent=2, ensure_ascii=True), encoding="utf-8")
    print(f"Wrote candidates to {candidates_output}")
    print(f"  architecture_guard: {len(rows)}")

    print("Step 2/2: Writing aligned diagram JSONL files...")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / OUTPUT_FILE
    with output_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")
    print(f"Wrote {len(rows)} records -> {output_path}")

    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "diagram_dir": str(diagram_dir),
                "diagram_count": len(diagrams),
                "code_chunk_count": len(code_sources),
                "written_counts": {
                    "architecture_guard": {
                        "selected": len(rows),
                        "written_file": str(output_path),
                    }
                },
                "note": "Legacy diagram_*.jsonl files can be ignored. architecture_guard.jsonl is the aligned training file.",
            },
            indent=2,
            ensure_ascii=True,
        ),
        encoding="utf-8",
    )
    print(f"Wrote summary -> {summary_path}")

    validation_path = output_dir / "validation_report.json"
    validation_path.write_text(json.dumps(validate_jsonl(output_path), indent=2, ensure_ascii=True), encoding="utf-8")
    print(f"Wrote validation report -> {validation_path}")
    print("")
    print("Done.")
    print(f"Diagram JSONL output directory: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
