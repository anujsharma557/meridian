# ============================================================
# meridian/src/parser/cst_extractor.py
#
# Core Parsing Layer — tree-sitter CST
#
# Uses tree-sitter to parse Python source files into a
# Concrete Syntax Tree (CST), then extracts structured
# information about every function and class:
#
#   - Name, file, line numbers
#   - Parameters
#   - Function calls made inside the body
#   - Control flow nodes (IF/FOR/WHILE/TRY) for pseudocode
#   - Docstring if present
#
# No LLM is used here. This is pure grammar-based analysis —
# fast, free, and deterministic.
# ============================================================

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import tree_sitter_python as tspython
from tree_sitter import Language, Parser, Node

# ── tree-sitter version compatibility ────────────────────────
# tree-sitter < 0.22: Language(ptr, name) + parser.set_language(lang)
# tree-sitter ≥ 0.22: Language(ptr)       + Parser(lang)
# We detect which API is available at import time and build a
# _make_parser() factory that works on either version.
try:
    # Try the newer single-argument API first
    PY_LANGUAGE = Language(tspython.language())
    _NEW_API = True
except TypeError:
    # Fall back to the older two-argument API
    PY_LANGUAGE = Language(tspython.language(), "python")
    _NEW_API = False


# ── Data models ──────────────────────────────────────────────

@dataclass
class FunctionInfo:
    """
    All structured information extracted for a single Python function.
    This is the primary unit of data flowing through the Meridian pipeline.
    """
    name:          str                  # Function name, e.g. "check_access"
    filepath:      str                  # Absolute path to source file
    module:        str                  # Module name derived from filepath
    start_line:    int                  # Line where function definition starts
    end_line:      int                  # Line where function definition ends
    parameters:    List[str]            # List of parameter names
    calls:         List[str]            # Functions/methods called inside body
    control_flow:  List[str]            # Raw control flow text (IF/FOR/TRY etc.)
    docstring:     Optional[str]        # Docstring if present, else None
    raw_code:      str                  # Full source text of the function
    complexity:    int = 0              # Cyclomatic complexity score (set later)
    summary:       Optional[str] = None # LLM-generated summary (set later)
    class_name:    Optional[str] = None # Parent class name if this is a method


@dataclass
class ClassInfo:
    """
    Structured information for a Python class definition.
    """
    name:       str           # Class name
    filepath:   str           # Source file
    module:     str           # Module name
    start_line: int
    end_line:   int
    bases:      List[str]     # Parent classes (inheritance)
    methods:    List[str]     # Names of methods defined in this class
    docstring:  Optional[str] = None
    summary:    Optional[str] = None


@dataclass
class FileParseResult:
    """
    Everything extracted from a single Python source file.
    """
    filepath:  str
    module:    str
    functions: List[FunctionInfo] = field(default_factory=list)
    classes:   List[ClassInfo]    = field(default_factory=list)
    imports:   List[str]          = field(default_factory=list)
    errors:    List[str]          = field(default_factory=list)


# ── Parser initialisation ─────────────────────────────────────

def _make_parser() -> Parser:
    """
    Create and configure a tree-sitter parser for Python.
    The parser is stateless and can be reused across files.
    Handles both the old API (set_language) and new API (Parser(lang)).
    """
    if _NEW_API:
        return Parser(PY_LANGUAGE)
    else:
        parser = Parser()
        parser.set_language(PY_LANGUAGE)
        return parser


# ── Helper: node text ─────────────────────────────────────────

def _node_text(node: Node, source: bytes) -> str:
    """
    Extract the raw source text for a given CST node.

    Args:
        node:   The tree-sitter node to extract text from.
        source: The full file content as bytes.

    Returns:
        Decoded UTF-8 string of the node's source span.
    """
    return source[node.start_byte:node.end_byte].decode("utf-8", errors="replace")


# ── Helper: extract docstring ─────────────────────────────────

def _extract_docstring(body_node: Node, source: bytes) -> Optional[str]:
    """
    Extract the docstring from a function or class body node.
    A docstring is the first statement if it's an expression_statement
    containing a string literal.

    Args:
        body_node: The 'block' node representing the function/class body.
        source:    Full file content as bytes.

    Returns:
        Cleaned docstring text, or None if not present.
    """
    if not body_node or not body_node.children:
        return None
    first = body_node.children[0]
    if first.type == "expression_statement":
        child = first.children[0] if first.children else None
        if child and child.type in ("string", "concatenated_string"):
            raw = _node_text(child, source)
            # Strip surrounding quotes and whitespace
            return raw.strip().strip('"""').strip("'''").strip('"').strip("'").strip()
    return None


# ── Helper: extract function calls ───────────────────────────

def _extract_calls(node: Node, source: bytes) -> List[str]:
    """
    Recursively walk a CST node to find all function/method call names.
    These become edges in the knowledge graph (caller → callee).

    Args:
        node:   Root node to search within (usually a function body).
        source: Full file content as bytes.

    Returns:
        Deduplicated list of called function/method names.
    """
    calls = []

    def _walk(n: Node):
        if n.type == "call":
            # The first child of a 'call' node is the function being called
            func_node = n.child_by_field_name("function")
            if func_node:
                calls.append(_node_text(func_node, source))
        for child in n.children:
            _walk(child)

    _walk(node)
    # Deduplicate while preserving order
    seen = set()
    unique = []
    for c in calls:
        if c not in seen:
            seen.add(c)
            unique.append(c)
    return unique


# ── Helper: extract control flow ─────────────────────────────

CONTROL_FLOW_TYPES = {
    "if_statement", "for_statement", "while_statement",
    "try_statement", "with_statement", "match_statement",
}

def _extract_control_flow(node: Node, source: bytes) -> List[str]:
    """
    Extract the text of top-level control flow statements from a function body.
    These are the decision points that get converted to pseudocode and
    sent to the LLM — not the entire function body.

    Args:
        node:   Function body node.
        source: Full file content as bytes.

    Returns:
        List of control flow statement texts (raw Python, not yet pseudocode).
    """
    flows = []

    def _walk(n: Node, depth: int = 0):
        # Only go 3 levels deep to avoid capturing deeply nested noise
        if depth > 3:
            return
        if n.type in CONTROL_FLOW_TYPES:
            flows.append(_node_text(n, source))
        else:
            for child in n.children:
                _walk(child, depth + 1)

    _walk(node)
    return flows


# ── Helper: extract parameters ───────────────────────────────

def _extract_parameters(params_node: Node, source: bytes) -> List[str]:
    """
    Extract parameter names from a function's parameter list node.
    Skips 'self' and 'cls' as these are implementation noise.

    Args:
        params_node: The 'parameters' node from the function definition.
        source:      Full file content as bytes.

    Returns:
        List of parameter name strings.
    """
    params = []
    if not params_node:
        return params
    for child in params_node.children:
        if child.type in ("identifier",):
            name = _node_text(child, source)
            if name not in ("self", "cls"):
                params.append(name)
        elif child.type in ("typed_parameter", "default_parameter",
                            "typed_default_parameter"):
            # e.g. "user: str" or "timeout=30"
            id_child = child.child_by_field_name("name") or child.children[0]
            if id_child:
                name = _node_text(id_child, source)
                if name not in ("self", "cls"):
                    params.append(name)
    return params


# ── Helper: derive module name ────────────────────────────────

def _filepath_to_module(filepath: Path) -> str:
    """
    Convert a file path to a dotted module name.
    e.g. /project/src/auth/validator.py → src.auth.validator

    Args:
        filepath: Absolute or relative path to the .py file.

    Returns:
        Dot-separated module name string.
    """
    parts = filepath.with_suffix("").parts
    # Find 'src' or similar package root to start from
    try:
        src_index = parts.index("src")
        return ".".join(parts[src_index:])
    except ValueError:
        # Fallback: use last 3 path components
        return ".".join(parts[-3:])


# ── Main extraction functions ─────────────────────────────────

def _extract_functions(tree_root: Node, source: bytes,
                        filepath: str, module: str) -> List[FunctionInfo]:
    """
    Walk the entire CST and extract all function/method definitions.

    Args:
        tree_root: Root node of the parsed CST.
        source:    Full file content as bytes.
        filepath:  Source file path string.
        module:    Module name for this file.

    Returns:
        List of FunctionInfo objects, one per function found.
    """
    functions = []

    def _walk(node: Node, current_class: Optional[str] = None):
        if node.type == "function_definition":
            name_node  = node.child_by_field_name("name")
            params_node = node.child_by_field_name("parameters")
            body_node  = node.child_by_field_name("body")

            if not name_node:
                return

            fn_name = _node_text(name_node, source)

            fn = FunctionInfo(
                name        = fn_name,
                filepath    = filepath,
                module      = module,
                start_line  = node.start_point[0] + 1,   # tree-sitter is 0-indexed
                end_line    = node.end_point[0] + 1,
                parameters  = _extract_parameters(params_node, source),
                calls       = _extract_calls(body_node, source) if body_node else [],
                control_flow= _extract_control_flow(body_node, source) if body_node else [],
                docstring   = _extract_docstring(body_node, source) if body_node else None,
                raw_code    = _node_text(node, source),
                class_name  = current_class,
            )
            functions.append(fn)

            # Recurse into function body (handles nested functions)
            if body_node:
                for child in body_node.children:
                    _walk(child, current_class)

        elif node.type == "class_definition":
            # Track class name so methods know their parent
            cls_name_node = node.child_by_field_name("name")
            cls_name = _node_text(cls_name_node, source) if cls_name_node else None
            for child in node.children:
                _walk(child, cls_name)
        else:
            for child in node.children:
                _walk(child, current_class)

    _walk(tree_root)
    return functions


def _extract_classes(tree_root: Node, source: bytes,
                      filepath: str, module: str) -> List[ClassInfo]:
    """
    Walk the CST and extract all class definitions.

    Args:
        tree_root: Root CST node.
        source:    Full file content as bytes.
        filepath:  Source file path string.
        module:    Module name.

    Returns:
        List of ClassInfo objects, one per class found.
    """
    classes = []

    def _walk(node: Node):
        if node.type == "class_definition":
            name_node = node.child_by_field_name("name")
            body_node = node.child_by_field_name("body")

            if not name_node:
                return

            # Extract base classes from superclasses node
            bases = []
            args_node = node.child_by_field_name("superclasses")
            if args_node:
                for child in args_node.children:
                    if child.type == "identifier":
                        bases.append(_node_text(child, source))

            # Find method names defined in this class
            methods = []
            if body_node:
                for child in body_node.children:
                    if child.type == "function_definition":
                        mn = child.child_by_field_name("name")
                        if mn:
                            methods.append(_node_text(mn, source))

            cls = ClassInfo(
                name       = _node_text(name_node, source),
                filepath   = filepath,
                module     = module,
                start_line = node.start_point[0] + 1,
                end_line   = node.end_point[0] + 1,
                bases      = bases,
                methods    = methods,
                docstring  = _extract_docstring(body_node, source) if body_node else None,
            )
            classes.append(cls)

        for child in node.children:
            _walk(child)

    _walk(tree_root)
    return classes


def _extract_imports(tree_root: Node, source: bytes) -> List[str]:
    """
    Extract all import statements from the file.
    These become edges in the dependency graph.

    Returns list of import strings e.g. ["import os", "from pathlib import Path"]
    """
    imports = []

    def _walk(node: Node):
        if node.type in ("import_statement", "import_from_statement"):
            imports.append(_node_text(node, source).strip())
        for child in node.children:
            _walk(child)

    _walk(tree_root)
    return imports


# ── Public API ────────────────────────────────────────────────

def parse_file(filepath: Path) -> FileParseResult:
    """
    Parse a single Python file and extract all structured information.

    This is the main entry point for the parsing layer.
    It reads the file, builds the CST, and extracts functions,
    classes, imports, and control flow — all without an LLM.

    Args:
        filepath: Path to the .py file to parse.

    Returns:
        FileParseResult containing all extracted information.
        On parse error, returns a result with the error recorded.
    """
    result = FileParseResult(
        filepath = str(filepath),
        module   = _filepath_to_module(filepath),
    )

    try:
        source = filepath.read_bytes()
        parser = _make_parser()
        tree   = parser.parse(source)

        result.functions = _extract_functions(tree.root_node, source,
                                               str(filepath), result.module)
        result.classes   = _extract_classes(tree.root_node, source,
                                             str(filepath), result.module)
        result.imports   = _extract_imports(tree.root_node, source)

    except Exception as e:
        result.errors.append(f"Parse error in {filepath}: {e}")

    return result


def parse_directory(directory: Path,
                    filepaths: Optional[List[Path]] = None) -> List[FileParseResult]:
    """
    Parse multiple Python files and return all results.

    Args:
        directory: Root directory (used for module name derivation).
        filepaths: Specific files to parse. If None, discovers all .py files.

    Returns:
        List of FileParseResult, one per file.
    """
    from parser.incremental import _walk_python_files  # avoid circular at top

    files   = filepaths if filepaths is not None else _walk_python_files(directory)
    results = []

    for fp in files:
        results.append(parse_file(fp))

    return results
