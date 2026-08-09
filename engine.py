# ============================================================
# meridian/src/query/engine.py
#
# Query Layer
#
# All operations that read from the knowledge graph:
#
#   1. Dependency traversal  — what does X depend on?
#   2. Impact analysis       — what breaks if X changes?
#   3. Codebase Q&A          — natural language queries via LLM
#   4. Compliance checks     — are all deps approved?
#   5. Dead code detection   — functions with no callers
# ============================================================

import sys
from pathlib import Path
from typing import Dict, List, Optional, Set

import networkx as nx

# Resolve src/ root so config and graph imports work when this module
# is used directly in tests or scripts rather than via the CLI.
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import MAX_TRAVERSAL_DEPTH, ANTHROPIC_API_KEY, LLM_MODEL, LLM_MAX_TOKENS, LLM_TEMPERATURE
from graph.builder import EDGE_CALLS, NODE_FUNCTION


# ── 1. Dependency traversal ───────────────────────────────────

def get_dependencies(graph: nx.DiGraph, fn_name: str,
                      depth: int = MAX_TRAVERSAL_DEPTH) -> Dict:
    """
    Find everything a function depends on (downstream dependencies).

    Traverses CALLS edges outward from fn_name up to 'depth' levels.
    Answers: "What does this function need to work?"

    Args:
        graph:   The knowledge graph.
        fn_name: Starting function name.
        depth:   Maximum traversal depth (prevents infinite loops).

    Returns:
        Dict with:
          - direct:   Functions called directly by fn_name
          - transitive: All functions reachable at any depth
          - by_level: Dict of {level: [fn_names]} for visualisation
    """
    if fn_name not in graph:
        return {"error": f"Function '{fn_name}' not found in graph."}

    direct      = []
    transitive  = set()
    by_level    = {}
    visited     = set()

    def _traverse(node: str, current_depth: int):
        if current_depth > depth or node in visited:
            return
        visited.add(node)
        level_nodes = []
        for _, callee, data in graph.out_edges(node, data=True):
            if data.get("type") == EDGE_CALLS:
                level_nodes.append(callee)
                transitive.add(callee)
                if current_depth == 1:
                    direct.append(callee)
                _traverse(callee, current_depth + 1)
        if level_nodes:
            by_level[current_depth] = by_level.get(current_depth, []) + level_nodes

    _traverse(fn_name, 1)

    return {
        "function":    fn_name,
        "direct":      direct,
        "transitive":  list(transitive - {fn_name}),
        "by_level":    by_level,
        "total_deps":  len(transitive),
    }


# ── 2. Impact analysis ────────────────────────────────────────

def get_impact(graph: nx.DiGraph, fn_name: str,
                depth: int = MAX_TRAVERSAL_DEPTH) -> Dict:
    """
    Find everything that would be affected if fn_name changes.

    Traverses CALLS edges INWARD (reverse direction) to find
    all callers of a function, directly and transitively.
    Answers: "What breaks if I change this function?"

    Args:
        graph:   The knowledge graph.
        fn_name: The function being changed.
        depth:   Maximum traversal depth.

    Returns:
        Dict with:
          - direct_callers:     Functions that directly call fn_name
          - all_affected:       Every function affected at any depth
          - by_module:          Affected functions grouped by module
          - risk_level:         'low' / 'medium' / 'high' based on count
    """
    if fn_name not in graph:
        return {"error": f"Function '{fn_name}' not found in graph."}

    direct_callers = []
    all_affected   = set()
    visited        = set()

    def _traverse_up(node: str, current_depth: int):
        if current_depth > depth or node in visited:
            return
        visited.add(node)
        for caller, _, data in graph.in_edges(node, data=True):
            if data.get("type") == EDGE_CALLS:
                all_affected.add(caller)
                if current_depth == 1:
                    direct_callers.append(caller)
                _traverse_up(caller, current_depth + 1)

    _traverse_up(fn_name, 1)

    # Group affected functions by module
    by_module: Dict[str, List[str]] = {}
    for affected_fn in all_affected:
        node_data = graph.nodes.get(affected_fn, {})
        module    = node_data.get("module", "unknown")
        by_module.setdefault(module, []).append(affected_fn)

    # Determine risk level
    count = len(all_affected)
    if count == 0:
        risk = "none"
    elif count <= 5:
        risk = "low"
    elif count <= 20:
        risk = "medium"
    else:
        risk = "high"

    return {
        "function":        fn_name,
        "direct_callers":  direct_callers,
        "all_affected":    list(all_affected),
        "by_module":       by_module,
        "affected_count":  count,
        "risk_level":      risk,
    }


# ── 3. Codebase Q&A (LLM over graph) ─────────────────────────

def query_codebase(graph: nx.DiGraph, question: str,
                    top_k: int = 10) -> str:
    """
    Answer a natural-language question about the codebase using the
    enriched knowledge graph as context for the LLM.

    How it works:
      1. Extract summaries from all function nodes in the graph
      2. Build a compact context string (summaries + relationships)
      3. Send the context + question to the LLM
      4. Return the LLM's answer

    This is much cheaper than sending raw code because we're sending
    summaries (created once, reused many times) not source code.

    Args:
        graph:    The enriched knowledge graph.
        question: Natural-language question about the codebase.
        top_k:    Maximum number of function summaries to include.

    Returns:
        LLM-generated answer string.
    """
    import anthropic

    # Collect function summaries from the graph
    summaries = []
    for node_id, data in graph.nodes(data=True):
        if data.get("type") == NODE_FUNCTION and data.get("summary"):
            summaries.append(
                f"- {data.get('name', node_id)} ({data.get('module', '')}): "
                f"{data['summary']}"
            )

    if not summaries:
        return "No function summaries available. Run a scan first."

    # Limit to top_k for token efficiency
    context = "\n".join(summaries[:top_k])

    prompt = f"""You are a software architect with full knowledge of this Python codebase.
Here are the key functions and what they do:

{context}

Question: {question}

Provide a clear, concise answer based on the codebase knowledge above."""

    try:
        client   = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        response = client.messages.create(
            model       = LLM_MODEL,
            max_tokens  = LLM_MAX_TOKENS,
            temperature = LLM_TEMPERATURE,   # Bug fix: was missing, now consistent
            messages    = [{"role": "user", "content": prompt}],
        )
        return response.content[0].text.strip()
    except Exception as e:
        return f"Query failed: {e}"


# ── 4. Compliance checks ──────────────────────────────────────

def check_compliance(graph: nx.DiGraph,
                      approved_modules: List[str]) -> Dict:
    """
    Check whether all imports in the codebase use only approved modules.

    Enterprise codebases often have a list of approved libraries
    (e.g. from an internal Artifactory). This check flags any
    function that imports from a non-approved module.

    Args:
        graph:            The knowledge graph.
        approved_modules: List of approved module/package names.

    Returns:
        Dict with:
          - violations: Functions importing unapproved modules
          - clean:      Count of functions with no violations
          - summary:    Human-readable summary
    """
    violations  = []
    clean_count = 0

    approved_set = set(approved_modules)

    for node_id, data in graph.nodes(data=True):
        if data.get("type") != NODE_FUNCTION:
            continue
        module = data.get("module", "")
        # Check if this function's module is in the approved list
        module_root = module.split(".")[0] if module else ""
        if module_root and module_root not in approved_set:
            violations.append({
                "function": data.get("name", node_id),
                "module":   module,
                "issue":    f"Module '{module_root}' is not in the approved list",
            })
        else:
            clean_count += 1

    return {
        "violations":       violations,
        "violation_count":  len(violations),
        "clean_count":      clean_count,
        "compliant":        len(violations) == 0,
        "summary":          (
            f"{len(violations)} compliance violation(s) found across "
            f"{len(violations) + clean_count} functions."
        ),
    }


# ── 5. Dead code detection ────────────────────────────────────

def find_dead_code(graph: nx.DiGraph,
                    entry_points: Optional[List[str]] = None) -> List[Dict]:
    """
    Find functions that are never called by anything else in the codebase.
    These are candidates for removal or consolidation.

    Args:
        graph:         The knowledge graph.
        entry_points:  Known entry point names (e.g. main, app, handler)
                       that are allowed to have zero callers.

    Returns:
        List of dicts describing uncalled functions:
          - name, module, filepath, start_line, summary
    """
    allowed = set(entry_points or ["main", "app", "handler", "run", "start"])
    dead    = []
    seen    = set()   # deduplicate — builder adds short AND qualified names

    for node_id, data in graph.nodes(data=True):
        if data.get("type") != NODE_FUNCTION:
            continue

        fn_name = data.get("name", node_id)

        # Builder adds each function twice: once as "fn_name" and once as
        # "module.fn_name". The qualified node has no inbound CALLS edges
        # (calls always point to the short name), so we skip qualified nodes
        # to avoid false positives.
        if "." in str(node_id) and str(node_id) != fn_name:
            continue

        # Skip known entry points
        if fn_name in allowed:
            continue

        # Skip dunder methods (called by Python internally)
        if fn_name.startswith("__") and fn_name.endswith("__"):
            continue

        # Deduplicate by function name
        if fn_name in seen:
            continue
        seen.add(fn_name)

        # Count inbound CALLS edges on the short-name node
        caller_count = sum(
            1 for _, _, d in graph.in_edges(node_id, data=True)
            if d.get("type") == EDGE_CALLS
        )

        if caller_count == 0:
            dead.append({
                "name":       fn_name,
                "module":     data.get("module", ""),
                "filepath":   data.get("filepath", ""),
                "start_line": data.get("start_line", 0),
                "summary":    data.get("summary", ""),
            })

    return sorted(dead, key=lambda x: x["module"])


# ── 6. Search by summary ──────────────────────────────────────

def search_by_summary(graph: nx.DiGraph, keyword: str) -> List[Dict]:
    """
    Find functions whose summary contains a keyword or phrase.
    Useful for finding all functions related to a business concept
    e.g. search_by_summary(graph, "invoice") or "authentication".

    Args:
        graph:   The knowledge graph.
        keyword: Search term (case-insensitive).

    Returns:
        List of matching function dicts.
    """
    keyword_lower = keyword.lower()
    results = []

    for node_id, data in graph.nodes(data=True):
        if data.get("type") != NODE_FUNCTION:
            continue
        summary = (data.get("summary") or "").lower()
        if keyword_lower in summary:
            results.append({
                "name":     data.get("name", node_id),
                "module":   data.get("module", ""),
                "filepath": data.get("filepath", ""),
                "summary":  data.get("summary", ""),
            })

    return results
