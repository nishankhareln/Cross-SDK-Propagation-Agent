"""
ingestors/code_ingestor.py

AST-based code chunker using tree-sitter.

Why AST chunking (not simple line splitting):
  - Functions and classes are NEVER split in the middle
  - Every chunk is semantically complete (has its own context)
  - Metadata is extracted: function name, class name, line numbers, docstring
  - This is exactly what the document specifies (Step 2 of pipeline)

Supported: Python, Java, JavaScript, TypeScript, Go, Rust, C++
"""
import re
from pathlib import Path
from typing import Iterator, Optional

from core.models import Chunk, ChunkType
from configs import settings
from utils.logger import get_logger

logger = get_logger(__name__)


# ── Language parser registry ─────────────────────────────────────────────────

def _get_parser(language: str):
    """
    Get a tree-sitter parser for the given language.
    tree-sitter parsers are loaded lazily and cached.
    """
    try:
        import tree_sitter_python as tspython
        import tree_sitter_java as tsjava
        import tree_sitter_javascript as tsjs
        import tree_sitter_typescript as tsts
        import tree_sitter_go as tsgo
        import tree_sitter_cpp as tscpp
        import tree_sitter_rust as tsrust
        from tree_sitter import Language, Parser

        language_map = {
            "python":     Language(tspython.language()),
            "java":       Language(tsjava.language()),
            "javascript": Language(tsjs.language_javascript()),
            "typescript": Language(tsts.language_typescript()),
            "go":         Language(tsgo.language()),
            "cpp":        Language(tscpp.language()),
            "rust":       Language(tsrust.language()),
        }

        if language not in language_map:
            raise ValueError(f"Language '{language}' not supported")

        parser = Parser(language_map[language])
        return parser, language_map[language]

    except ImportError as e:
        raise ImportError(
            f"tree-sitter language not installed: {e}\n"
            f"Run: pip install tree-sitter-{language}"
        )


# ── AST node queries per language ────────────────────────────────────────────

# tree-sitter S-expression queries to find functions and classes
LANGUAGE_QUERIES = {
    "python": {
        "function": "(function_definition name: (identifier) @fn_name) @fn_body",
        "class":    "(class_definition name: (identifier) @class_name) @class_body",
        "docstring": '(expression_statement (string) @docstring)',
    },
    "java": {
        "function": "(method_declaration name: (identifier) @fn_name) @fn_body",
        "class":    "(class_declaration name: (identifier) @class_name) @class_body",
    },
    "javascript": {
        "function": """
            [(function_declaration name: (identifier) @fn_name) @fn_body
             (arrow_function) @fn_body]
        """,
        "class": "(class_declaration name: (identifier) @class_name) @class_body",
    },
    "typescript": {
        "function": """
            [(function_declaration name: (identifier) @fn_name) @fn_body
             (method_definition name: (property_identifier) @fn_name) @fn_body]
        """,
        "class": "(class_declaration name: (identifier) @class_name) @class_body",
    },
    "go": {
        "function": "(function_declaration name: (identifier) @fn_name) @fn_body",
        "class":    "(type_declaration name: (type_identifier) @class_name) @class_body",
    },
    "cpp": {
        "function": "(function_definition declarator: (function_declarator declarator: (identifier) @fn_name) @fn_body)",
        "class":    "[(class_specifier name: (type_identifier) @class_name) @class_body (struct_specifier name: (type_identifier) @class_name) @class_body]",
    },
    "rust": {
        "function": "(function_item name: (identifier) @fn_name) @fn_body",
        "class":    "(impl_item type: (type_identifier) @class_name) @class_body",
    },
}


# ── Fallback: simple regex chunker (when tree-sitter unavailable) ─────────────

class RegexCodeChunker:
    """
    Fallback chunker using regex when tree-sitter is not installed.
    Less precise but still splits at function/class boundaries.
    """

    PATTERNS = {
        "python": {
            "function": re.compile(r'^(def\s+\w+.*?(?=\ndef\s|\nclass\s|\Z))', re.MULTILINE | re.DOTALL),
            "class":    re.compile(r'^(class\s+\w+.*?(?=\nclass\s|\Z))', re.MULTILINE | re.DOTALL),
        },
        "java": {
            "function": re.compile(r'((?:public|private|protected|static|\s)+[\w<>\[\]]+\s+\w+\s*\([^)]*\)\s*\{[^}]*\})', re.DOTALL),
        },
        "javascript": {
            "function": re.compile(r'((?:async\s+)?function\s+\w+\s*\([^)]*\)\s*\{[^}]*\})', re.DOTALL),
        },
        "typescript": {
            "function": re.compile(r'((?:async\s+)?function\s+\w+\s*\([^)]*\)\s*\{[^}]*\})', re.DOTALL),
        },
        "go": {
            "function": re.compile(r'(func\s+(?:\(\w+\s+\*?\w+\)\s+)?\w+\s*\([^)]*\)[^{]*\{[^}]*\})', re.DOTALL),
        },
        "cpp": {
            "function": re.compile(r'([\w:<>,\s\*&]+ \w+\s*\([^;{]*\)\s*\{[^}]*\})', re.DOTALL),
            "class":    re.compile(r'((?:class|struct)\s+\w+[^;{]*\{[^}]*\}\s*;?)', re.DOTALL),
        },
        "rust": {
            "function": re.compile(r'(fn\s+\w+[^;{]*\{[^}]*\})', re.DOTALL),
            "class":    re.compile(r'(impl\s+\w+[^;{]*\{[^}]*\})', re.DOTALL),
        },
    }

    def chunk(self, source: str, language: str, file_path: str) -> list[Chunk]:
        chunks = []
        patterns = self.PATTERNS.get(language, {})

        for node_type, pattern in patterns.items():
            for match in pattern.finditer(source):
                text = match.group(1).strip()
                if len(text) < 20:  # Skip trivially small matches
                    continue

                # Try to extract name
                name_match = re.search(r'(?:def|func|function|class)\s+(\w+)', text)
                fn_name = name_match.group(1) if name_match else None

                line_start = source[:match.start()].count('\n') + 1
                line_end   = source[:match.end()].count('\n') + 1

                chunks.append(Chunk(
                    chunk_type=ChunkType.CODE_FUNCTION if node_type == "function" else ChunkType.CODE_CLASS,
                    text=text,
                    raw_content=text,
                    source_file=file_path,
                    language=language,
                    function_name=fn_name if node_type == "function" else None,
                    class_name=fn_name if node_type == "class" else None,
                    line_start=line_start,
                    line_end=line_end,
                    ast_node_type=node_type,
                    embedding_model=settings.embedding.model_name,
                    embedding_model_version=settings.embedding.model_version,
                ))

        return chunks


# ── Main AST code ingestor ───────────────────────────────────────────────────

class CodeIngestor:
    """
    Parses source code files using tree-sitter AST parsing.
    Produces one Chunk per function and one per class.

    Usage:
        ingestor = CodeIngestor()
        chunks = list(ingestor.ingest_file("src/auth/login.py"))
        # or
        chunks = list(ingestor.ingest_directory("src/"))
    """

    def __init__(self):
        self.cfg = settings.code_chunk
        self._fallback = RegexCodeChunker()
        self._tree_sitter_available = self._check_tree_sitter()

    def _check_tree_sitter(self) -> bool:
        try:
            import tree_sitter
            return True
        except ImportError:
            logger.warning("tree-sitter not installed, using regex fallback chunker")
            return False

    def _detect_language(self, file_path: Path) -> Optional[str]:
        """Map file extension to language name."""
        ext = file_path.suffix.lower()
        for lang, extensions in self.cfg.language_extensions.items():
            if ext in extensions:
                return lang
        return None

    def ingest_file(self, file_path: str | Path, repo_name: str = "", commit_hash: str = "") -> Iterator[Chunk]:
        """
        Parse one source file and yield Chunks.
        Uses AST if tree-sitter available, falls back to regex.
        """
        file_path = Path(file_path)
        language = self._detect_language(file_path)

        if language is None:
            logger.debug(f"Skipping unsupported file: {file_path}")
            return

        try:
            source = file_path.read_text(encoding="utf-8", errors="replace")
        except Exception as e:
            logger.error(f"Cannot read {file_path}: {e}")
            return

        if not source.strip():
            return

        # Collect top-level imports for context
        imports = self._extract_imports(source, language)

        if self._tree_sitter_available:
            chunks = list(self._ast_chunk(source, language, str(file_path), repo_name, commit_hash, imports))
        else:
            chunks = self._fallback_chunks(
                source, language, str(file_path), repo_name, commit_hash, imports
            )

        if not chunks:
            module_chunk = self._make_module_chunk(
                source=source,
                language=language,
                file_path=str(file_path),
                repo_name=repo_name,
                commit_hash=commit_hash,
                imports=imports,
            )
            if module_chunk is not None:
                chunks = [module_chunk]

        yield from chunks

    def _ast_chunk(self, source: str, language: str, file_path: str,
                   repo_name: str, commit_hash: str, imports: list) -> Iterator[Chunk]:
        """
        Use tree-sitter to parse and extract function/class chunks.
        Each chunk carries rich metadata: name, line range, docstring, signature.
        """
        try:
            from tree_sitter import Node
            parser, lang_obj = _get_parser(language)
        except Exception as e:
            logger.warning(f"tree-sitter parse failed for {file_path}: {e}, using fallback")
            yield from self._fallback_chunks(
                source, language, file_path, repo_name, commit_hash, imports
            )
            return

        source_bytes = source.encode("utf-8")
        tree = parser.parse(source_bytes)
        root = tree.root_node

        # Walk the AST and find function/class definitions
        for node in self._walk_ast(root):
            if language == "python":
                if node.type == "function_definition":
                    yield self._make_python_function_chunk(
                        node, source_bytes, file_path, repo_name, commit_hash, imports
                    )
                elif node.type == "class_definition":
                    yield self._make_python_class_chunk(
                        node, source_bytes, file_path, repo_name, commit_hash, imports
                    )
            elif language in ("java", "javascript", "typescript", "go", "cpp", "rust"):
                if node.type in ("method_declaration", "function_declaration",
                                 "method_definition", "arrow_function",
                                 "function_definition", "function_item"):
                    yield self._make_generic_function_chunk(
                        node, source_bytes, language, file_path, repo_name, commit_hash, imports
                    )
                elif node.type in ("class_declaration", "class_definition", "type_declaration",
                                   "class_specifier", "struct_specifier", "impl_item"):
                    yield self._make_generic_class_chunk(
                        node, source_bytes, language, file_path, repo_name, commit_hash, imports
                    )

    def _walk_ast(self, node):
        """Depth-first AST walk, yields all nodes."""
        yield node
        for child in node.children:
            yield from self._walk_ast(child)

    def _make_python_function_chunk(self, node, source_bytes: bytes,
                                     file_path: str, repo_name: str,
                                     commit_hash: str, imports: list) -> Chunk:
        """Extract a Python function with name, signature, docstring, line range."""
        code_text = source_bytes[node.start_byte:node.end_byte].decode("utf-8")

        # Extract function name
        fn_name = None
        for child in node.children:
            if child.type == "identifier":
                fn_name = source_bytes[child.start_byte:child.end_byte].decode("utf-8")
                break

        # Extract function signature (first line)
        first_line = code_text.split('\n')[0].strip()

        # Extract docstring (first statement if it's a string)
        docstring = None
        for child in node.children:
            if child.type == "block":
                for stmt in child.children:
                    if stmt.type == "expression_statement":
                        for s in stmt.children:
                            if s.type == "string":
                                docstring = source_bytes[s.start_byte:s.end_byte].decode("utf-8").strip('"\' ')

        # Build the enriched text representation for embedding
        # Format: signature + docstring + body — this is what gets embedded and searched
        enriched_text = self._build_enriched_text(
            chunk_type="function",
            name=fn_name,
            language="python",
            signature=first_line,
            docstring=docstring,
            code=code_text,
        )

        return Chunk(
            chunk_type=ChunkType.CODE_FUNCTION,
            text=enriched_text,
            raw_content=code_text,
            source_file=file_path,
            source_repo=repo_name,
            commit_hash=commit_hash,
            language="python",
            function_name=fn_name,
            function_signature=first_line,
            docstring=docstring,
            line_start=node.start_point[0] + 1,
            line_end=node.end_point[0] + 1,
            ast_node_type="function_definition",
            imports=imports,
            embedding_model=settings.embedding.model_name,
            embedding_model_version=settings.embedding.model_version,
        )

    def _make_python_class_chunk(self, node, source_bytes: bytes,
                                  file_path: str, repo_name: str,
                                  commit_hash: str, imports: list) -> Chunk:
        """Extract a Python class definition."""
        code_text = source_bytes[node.start_byte:node.end_byte].decode("utf-8")

        class_name = None
        for child in node.children:
            if child.type == "identifier":
                class_name = source_bytes[child.start_byte:child.end_byte].decode("utf-8")
                break

        enriched_text = self._build_enriched_text(
            chunk_type="class",
            name=class_name,
            language="python",
            code=code_text,
        )

        return Chunk(
            chunk_type=ChunkType.CODE_CLASS,
            text=enriched_text,
            raw_content=code_text,
            source_file=file_path,
            source_repo=repo_name,
            commit_hash=commit_hash,
            language="python",
            class_name=class_name,
            line_start=node.start_point[0] + 1,
            line_end=node.end_point[0] + 1,
            ast_node_type="class_definition",
            imports=imports,
            embedding_model=settings.embedding.model_name,
            embedding_model_version=settings.embedding.model_version,
        )

    def _make_generic_function_chunk(self, node, source_bytes: bytes, language: str,
                                      file_path: str, repo_name: str,
                                      commit_hash: str, imports: list) -> Chunk:
        """Generic function chunk for Java/JS/TS/Go."""
        code_text = source_bytes[node.start_byte:node.end_byte].decode("utf-8")

        fn_name = None
        for child in node.children:
            if child.type in ("identifier", "property_identifier", "type_identifier"):
                fn_name = source_bytes[child.start_byte:child.end_byte].decode("utf-8")
                break

        first_line = code_text.split('\n')[0].strip()
        if fn_name is None:
            # Fallback: grab token before first '('
            import re
            m = re.search(r'([A-Za-z_][A-Za-z0-9_:<>]*)\\s*\\(', first_line)
            if m:
                fn_name = m.group(1)
        enriched_text = self._build_enriched_text(
            chunk_type="function",
            name=fn_name,
            language=language,
            signature=first_line,
            code=code_text,
        )

        return Chunk(
            chunk_type=ChunkType.CODE_FUNCTION,
            text=enriched_text,
            raw_content=code_text,
            source_file=file_path,
            source_repo=repo_name,
            commit_hash=commit_hash,
            language=language,
            function_name=fn_name,
            function_signature=first_line,
            line_start=node.start_point[0] + 1,
            line_end=node.end_point[0] + 1,
            ast_node_type=node.type,
            imports=imports,
            embedding_model=settings.embedding.model_name,
            embedding_model_version=settings.embedding.model_version,
        )

    def _make_generic_class_chunk(self, node, source_bytes: bytes, language: str,
                                   file_path: str, repo_name: str,
                                   commit_hash: str, imports: list) -> Chunk:
        """Generic class chunk for Java/JS/TS/Go."""
        code_text = source_bytes[node.start_byte:node.end_byte].decode("utf-8")

        class_name = None
        for child in node.children:
            if child.type in ("identifier", "type_identifier"):
                class_name = source_bytes[child.start_byte:child.end_byte].decode("utf-8")
                break

        enriched_text = self._build_enriched_text("class", class_name, language, code=code_text)

        return Chunk(
            chunk_type=ChunkType.CODE_CLASS,
            text=enriched_text,
            raw_content=code_text,
            source_file=file_path,
            source_repo=repo_name,
            commit_hash=commit_hash,
            language=language,
            class_name=class_name,
            line_start=node.start_point[0] + 1,
            line_end=node.end_point[0] + 1,
            ast_node_type=node.type,
            imports=imports,
            embedding_model=settings.embedding.model_name,
            embedding_model_version=settings.embedding.model_version,
        )

    def _build_enriched_text(self, chunk_type: str, name: Optional[str],
                              language: str, signature: str = "",
                              docstring: Optional[str] = None,
                              code: str = "") -> str:
        """
        Build the text that gets embedded and stored for search.
        Format: structured header + code body.
        This enriched format makes both BM25 and dense search more effective.

        Example output:
            [FUNCTION] authenticate_user | language: python | file: auth/login.py
            Signature: def authenticate_user(username: str, password: str) -> bool
            Description: Authenticates a user against the database.
            Code:
            def authenticate_user(username: str, password: str) -> bool:
                ...
        """
        parts = [f"[{chunk_type.upper()}] {name or 'anonymous'} | language: {language}"]

        if signature:
            parts.append(f"Signature: {signature}")

        if docstring:
            # Clean up docstring formatting
            clean_doc = docstring.replace('"""', '').replace("'''", '').strip()
            if clean_doc:
                parts.append(f"Description: {clean_doc[:300]}")

        parts.append("Code:")
        parts.append(code[:2000])   # Cap to stay within embedding model limits

        return "\n".join(parts)

    def _fallback_chunks(
        self,
        source: str,
        language: str,
        file_path: str,
        repo_name: str,
        commit_hash: str,
        imports: list,
    ) -> list[Chunk]:
        chunks = self._fallback.chunk(source, language, file_path)
        for chunk in chunks:
            chunk.source_repo = repo_name
            chunk.commit_hash = commit_hash
            chunk.imports = imports
        return chunks

    def _make_module_chunk(
        self,
        source: str,
        language: str,
        file_path: str,
        repo_name: str,
        commit_hash: str,
        imports: list,
    ) -> Optional[Chunk]:
        """Index small code files even when no function/class chunks are found."""
        if len(source) // 4 > self.cfg.max_chunk_tokens:
            return None

        first_line = next((line.strip() for line in source.splitlines() if line.strip()), "")
        enriched_text = self._build_enriched_text(
            chunk_type="module",
            name=Path(file_path).stem,
            language=language,
            signature=first_line,
            code=source,
        )

        return Chunk(
            chunk_type=ChunkType.CODE_MODULE,
            text=enriched_text,
            raw_content=source,
            source_file=file_path,
            source_repo=repo_name,
            commit_hash=commit_hash,
            language=language,
            line_start=1,
            line_end=source.count("\n") + 1,
            ast_node_type="module",
            imports=imports,
            embedding_model=settings.embedding.model_name,
            embedding_model_version=settings.embedding.model_version,
        )

    def _extract_imports(self, source: str, language: str) -> list[str]:
        """Extract import statements for context."""
        imports = []
        if language == "python":
            pattern = re.compile(r'^(?:import|from)\s+.+', re.MULTILINE)
        elif language == "java":
            pattern = re.compile(r'^import\s+.+;', re.MULTILINE)
        elif language in ("javascript", "typescript"):
            pattern = re.compile(r'^(?:import|require)\s*.+', re.MULTILINE)
        elif language == "go":
            pattern = re.compile(r'^import\s+.+', re.MULTILINE)
        else:
            return imports

        matches = pattern.findall(source)
        return [m.strip() for m in matches[:20]]  # Cap at 20 imports

    def ingest_directory(self, directory: str | Path,
                         repo_name: str = "",
                         commit_hash: str = "",
                         exclude_patterns: list[str] = None) -> Iterator[Chunk]:
        """
        Walk a directory and ingest all supported source files.
        Skips: __pycache__, node_modules, .git, vendor, build, dist
        """
        exclude_patterns = exclude_patterns or [
            "__pycache__", "node_modules", ".git", "vendor",
            "build", "dist", ".tox", "venv", ".venv", "target"
        ]
        directory = Path(directory)

        for file_path in directory.rglob("*"):
            if not file_path.is_file():
                continue
            # Skip excluded directories
            if any(exc in file_path.parts for exc in exclude_patterns):
                continue
            # Skip hidden files
            if any(part.startswith('.') for part in file_path.parts[1:]):
                continue

            language = self._detect_language(file_path)
            if language is None:
                continue

            logger.info(f"Ingesting: {file_path} ({language})")
            yield from self.ingest_file(file_path, repo_name, commit_hash)
