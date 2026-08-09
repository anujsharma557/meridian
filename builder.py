# ============================================================
# meridian/src/graph/builder.py
#
# Knowledge Graph Layer
#
# Builds a NetworkX directed graph from parsed Python files.
# Each node represents a function or class.
# Each edge represents a relationship:
#   - CALLS:    function A calls function B
#   - IMPORTS:  module A imports from module B
#   - INHERITS: class A extends class B
#   - CONTAINS: module A contains function B
#
# The graph is the central data structure of Meridian.
# All query operations (traversal, impact analysis,
# compliance checks) operate on this graph.
# ============================================================

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import networkx as nx

# Resolve src/ root so config and parser imports work when this module
# is imported directly (e.g. in tests) rather than via the CLI entry point.
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import MAX_TRAVERSAL_DEPTH
from parser.cst_extractor import FileParseResult, FunctionInfo, ClassInfo


# ── Node type constants ───────────────────────────────────────
# Used as the 'type' attribute on graph nodes

NODE_FUNCTION = "function"
NODE_CLASS    = "class"
NODE_MODULE   = "module"

# ── Edge type constants ───────────────────────────────────────
EDGE_CALLS    = "calls"
EDGE_IMPORTS  = "imports"
EDGE_INHERITS = "inherits"
EDGE_CONTAINS = "contains"


# ── Graph construction ────────────────────────────────────────

def build_graph(parse_results: List[FileParseResult]) -> nx.DiGraph:
    """
    Build a directed knowledge graph from a list of parsed files.

    Each FileParseResult contributes:
      - Function nodes (with all metadata as node attributes)
      - Class nodes
      - CALLS edges (function → function)
      - CONTAINS edges (module → function, class → method)
      - INHERITS edges (class → parent class)

    The resulting graph can be queried for dependencies,
    traversal, and impact analysis.

    Args:
        parse_results: List of FileParseResult from the parser.

    Returns:
        nx.DiGraph with all nodes and edges populated.
    """
    graph = nx.DiGraph()

    # ── Pass 1: Add all nodes ─────────────────────────────────
    # We add all nodes first so edges can reference them
    for result in parse_results:
        _add_module_node(graph, result)
        for fn in result.functions:
            _add_function_node(graph, fn)
        for cls in result.classes:
            _add_class_node(graph, cls)

    # ── Pass 2: Add all edges ─────────────────────────────────
    # Edges reference nodes by name, so all nodes must exist first
    for result in parse_results:
        _add_contains_edges(graph, result)
        _add_calls_edges(graph, result)
        _add_inherits_edges(graph, result)

    return graph


def _add_module_node(graph: nx.DiGraph, result: FileParseResult) -> None:
    """Add a module node for the given file."""
    graph.add_node(result.module, type=NODE_MODULE, filepath=result.filepath)


def _add_function_node(graph: nx.DiGraph, fn: FunctionInfo) -> None:
    """
    Add a function node with all available metadata.
    The unique key is the function's fully-qualified name:
    e.g. "src.auth.validator.check_access"
    """
    qualified_name = f"{fn.module}.{fn.name}"
    graph.add_node(
        qualified_name,
        type        = NODE_FUNCTION,
        name        = fn.name,
        module      = fn.module,
        filepath    = fn.filepath,
        start_line  = fn.start_line,
        end_line    = fn.end_line,
        parameters  = fn.parameters,
        complexity  = fn.complexity,
        summary     = fn.summary,
        class_name  = fn.class_name,
        docstring   = fn.docstring,
    )
    # Also index by short name for cross-reference lookups
    # (short names may collide, but they're useful for call resolution)
    graph.add_node(
        fn.name,
        type        = NODE_FUNCTION,
        name        = fn.name,
        module      = fn.module,
        filepath    = fn.filepath,
        start_line  = fn.start_line,
        end_line    = fn.end_line,
        parameters  = fn.parameters,
        complexity  = fn.complexity,
        summary     = fn.summary,
        class_name  = fn.class_name,
        docstring   = fn.docstring,
    )


def _add_class_node(graph: nx.DiGraph, cls: ClassInfo) -> None:
    """Add a class node with metadata."""
    qualified_name = f"{cls.module}.{cls.name}"
    graph.add_node(
        qualified_name,
        type       = NODE_CLASS,
        name       = cls.name,
        module     = cls.module,
        filepath   = cls.filepath,
        start_line = cls.start_line,
        end_line   = cls.end_line,
        bases      = cls.bases,
        methods    = cls.methods,
        summary    = cls.summary,
        docstring  = cls.docstring,
    )


def _add_contains_edges(graph: nx.DiGraph, result: FileParseResult) -> None:
    """
    Add CONTAINS edges:
      module → function  (module contains this function)
      class  → method    (class contains this method)
    """
    for fn in result.functions:
        graph.add_edge(result.module, fn.name, type=EDGE_CONTAINS)
        if fn.class_name:
            graph.add_edge(fn.class_name, fn.name, type=EDGE_CONTAINS)


def _add_calls_edges(graph: nx.DiGraph, result: FileParseResult) -> None:
    """
    Add CALLS edges:
      function_A → function_B  (A calls B)

    Only adds edges where the callee node exists in the graph
    (avoids edges to external library functions like print, len).
    """
    for fn in result.functions:
        for callee_name in fn.calls:
            # Resolve to qualified or short name
            if callee_name in graph:
                graph.add_edge(fn.name, callee_name, type=EDGE_CALLS)
            # Also try stripping self. prefix (method calls)
            stripped = callee_name.replace("self.", "").split("(")[0]
            if stripped in graph and stripped != fn.name:
                graph.add_edge(fn.name, stripped, type=EDGE_CALLS)


def _add_inherits_edges(graph: nx.DiGraph, result: FileParseResult) -> None:
    """
    Add INHERITS edges:
      ChildClass → ParentClass
    """
    for cls in result.classes:
        for base in cls.bases:
            if base in graph:
                graph.add_edge(cls.name, base, type=EDGE_INHERITS)


# ── Graph update (incremental scans) ─────────────────────────

def update_graph(graph: nx.DiGraph,
                  new_results: List[FileParseResult]) -> nx.DiGraph:
    """
    Update an existing graph with newly-parsed files.
    Used during incremental scans (Improvement 6) to avoid
    rebuilding the entire graph from scratch.

    Removes all nodes/edges from the updated files,
    then re-adds them with fresh data.

    Args:
        graph:       Existing graph to update.
        new_results: Parse results for the changed files only.

    Returns:
        The updated graph (same object, modified in-place).
    """
    # Remove all nodes from the affected modules
    modules_to_remove = {r.module for r in new_results}
    nodes_to_remove = [
        n for n, data in graph.nodes(data=True)
        if data.get("module") in modules_to_remove
    ]
    graph.remove_nodes_from(nodes_to_remove)

    # Re-add the fresh data
    for result in new_results:
        _add_module_node(graph, result)
        for fn in result.functions:
            _add_function_node(graph, fn)
        for cls in result.classes:
            _add_class_node(graph, cls)

    for result in new_results:
        _add_contains_edges(graph, result)
        _add_calls_edges(graph, result)
        _add_inherits_edges(graph, result)

    return graph


# ── Graph export ──────────────────────────────────────────────

def export_graph_json(graph: nx.DiGraph) -> dict:
    """
    Serialise the knowledge graph to a JSON-compatible dict.
    Suitable for saving to disk, sending via API, or
    loading into a Neo4j / visualisation tool.

    Returns:
        Dict with 'nodes' and 'edges' lists.
    """
    nodes = []
    for node_id, data in graph.nodes(data=True):
        nodes.append({"id": node_id, **data})

    edges = []
    for source, target, data in graph.edges(data=True):
        edges.append({"source": source, "target": target, **data})

    return {
        "nodes":      nodes,
        "edges":      edges,
        "node_count": graph.number_of_nodes(),
        "edge_count": graph.number_of_edges(),
    }


def export_graph_neo4j(graph: nx.DiGraph, uri: str, username: str, password: str) -> dict:
    """
    Export the knowledge graph to a Neo4j database.

    Writes all nodes and relationships using the Neo4j Python driver.
    Runs in two passes — nodes first, then edges — using MERGE so the
    function is safe to re-run (idempotent): existing nodes are updated
    with fresh metadata rather than duplicated.

    Requires the neo4j Python driver:
        pip install neo4j

    Args:
        graph:    The Meridian knowledge graph to export.
        uri:      Neo4j connection URI, e.g. "bolt://localhost:7687"
        username: Neo4j username, typically "neo4j"
        password: Neo4j password

    Returns:
        Dict with node_count and edge_count written.

    Raises:
        ImportError: If the neo4j package is not installed.
        Exception:   On connection or write failure.

    Example:
        export_graph_neo4j(g, "bolt://localhost:7687", "neo4j", "password")
    """
    try:
        from neo4j import GraphDatabase
    except ImportError:
        raise ImportError(
            "The neo4j package is required for Neo4j export.\n"
            "Install it with:  pip install neo4j"
        )

    driver = GraphDatabase.driver(uri, auth=(username, password))
    nodes_written = 0
    edges_written = 0

    with driver.session() as session:

        # ── Pass 1: Write all nodes ───────────────────────────
        # MERGE on id so re-runs update rather than duplicate.
        # Node label is set from the 'type' attribute (Function, Class, Module).
        for node_id, data in graph.nodes(data=True):
            node_type  = (data.get("type") or "node").capitalize()
            properties = {k: v for k, v in data.items()
                          if isinstance(v, (str, int, float, bool)) and v is not None}
            properties["id"] = node_id

            session.run(
                f"MERGE (n:{node_type} {{id: $id}}) SET n += $props",
                id=node_id,
                props=properties,
            )
            nodes_written += 1

        # ── Pass 2: Write all edges ───────────────────────────
        # MERGE on (source)-[rel]->(target) so relationships aren't duplicated.
        # Edge type is stored as the relationship type in Neo4j.
        for source, target, data in graph.edges(data=True):
            rel_type = (data.get("type") or "relates_to").upper()

            session.run(
                f"""
                MATCH (a {{id: $source}}), (b {{id: $target}})
                MERGE (a)-[r:{rel_type}]->(b)
                """,
                source=source,
                target=target,
            )
            edges_written += 1

    driver.close()

    return {
        "nodes_written": nodes_written,
        "edges_written": edges_written,
        "uri":           uri,
    }
