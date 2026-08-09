# ============================================================
# meridian/tests/test_graph.py
#
# Unit tests for the graph builder and query engine layers.
# Run with: pytest tests/ -v
#
# These tests use only in-memory graphs and temporary files —
# no LLM calls, no SQLite, no network access needed.
# ============================================================

import sys
from pathlib import Path

import networkx as nx
import pytest

# conftest.py already adds src/ to sys.path, but we add it here
# too so the file can be run directly (python tests/test_graph.py)
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from graph.builder import (
    build_graph,
    update_graph,
    export_graph_json,
    NODE_FUNCTION,
    NODE_CLASS,
    NODE_MODULE,
    EDGE_CALLS,
    EDGE_CONTAINS,
    EDGE_INHERITS,
)
from query.engine import (
    get_dependencies,
    get_impact,
    find_dead_code,
    search_by_summary,
    check_compliance,
)
from parser.cst_extractor import FileParseResult, FunctionInfo, ClassInfo


# ── Fixtures ──────────────────────────────────────────────────

def _make_fn(name: str, module: str = "mymodule",
             calls: list = None, summary: str = "") -> FunctionInfo:
    """Helper — build a minimal FunctionInfo for testing."""
    return FunctionInfo(
        name         = name,
        filepath     = f"/project/{module}.py",
        module       = module,
        start_line   = 1,
        end_line     = 10,
        parameters   = [],
        calls        = calls or [],
        control_flow = [],
        docstring    = None,
        raw_code     = f"def {name}(): pass",
        complexity   = 0,
        summary      = summary,
    )


def _make_cls(name: str, module: str = "mymodule",
              bases: list = None, methods: list = None) -> ClassInfo:
    """Helper — build a minimal ClassInfo for testing."""
    return ClassInfo(
        name       = name,
        filepath   = f"/project/{module}.py",
        module     = module,
        start_line = 1,
        end_line   = 20,
        bases      = bases or [],
        methods    = methods or [],
    )


def _make_result(module: str, functions=None, classes=None) -> FileParseResult:
    """Helper — build a minimal FileParseResult for testing."""
    result           = FileParseResult(filepath=f"/project/{module}.py", module=module)
    result.functions = functions or []
    result.classes   = classes  or []
    return result


@pytest.fixture
def simple_graph() -> nx.DiGraph:
    """
    A small graph used across multiple tests:

        handle_request
            ↓ calls
        process_order
            ↓ calls
        check_access          ← dead code (nothing calls this directly
                                from handle_request's perspective, BUT
                                process_order does call it)

    This gives us a 3-node chain to test traversal both ways.
    """
    fns = [
        _make_fn("handle_request", calls=["process_order"],
                 summary="Handles incoming HTTP requests."),
        _make_fn("process_order",  calls=["check_access"],
                 summary="Processes a customer order."),
        _make_fn("check_access",   calls=[],
                 summary="Checks user access permissions."),
    ]
    result = _make_result("mymodule", functions=fns)
    return build_graph([result])


# ── Graph builder tests ───────────────────────────────────────

class TestBuildGraph:

    def test_nodes_created(self, simple_graph):
        """All 3 functions plus the module should be nodes."""
        assert "handle_request" in simple_graph
        assert "process_order"  in simple_graph
        assert "check_access"   in simple_graph

    def test_node_type_attribute(self, simple_graph):
        """Every function node must carry type=NODE_FUNCTION."""
        assert simple_graph.nodes["handle_request"].get("type") == NODE_FUNCTION

    def test_node_summary_attribute(self, simple_graph):
        """Summary set on FunctionInfo must appear on the graph node."""
        assert "HTTP" in simple_graph.nodes["handle_request"].get("summary", "")

    def test_calls_edges_created(self, simple_graph):
        """CALLS edges must exist for every declared function call."""
        edges = {(u, v) for u, v, d in simple_graph.edges(data=True)
                 if d.get("type") == EDGE_CALLS}
        assert ("handle_request", "process_order") in edges
        assert ("process_order",  "check_access")  in edges

    def test_no_self_loop(self, simple_graph):
        """A function should never have a CALLS edge to itself."""
        for u, v in simple_graph.edges():
            assert u != v, f"Self-loop detected on node {u}"

    def test_class_node_created(self):
        """Classes should appear as nodes with type=NODE_CLASS (qualified name)."""
        cls    = _make_cls("MyService", module="services", methods=["run", "stop"])
        result = _make_result("services", classes=[cls])
        g      = build_graph([result])
        assert "services.MyService" in g

    def test_inherits_edge(self):
        """Child class → parent class INHERITS edge must be created."""
        parent = _make_cls("Base",  module="mymodule")
        child  = _make_cls("Child", module="mymodule", bases=["mymodule.Base"])
        result = _make_result("mymodule", classes=[parent, child])
        g      = build_graph([result])
        edges  = {(u, v) for u, v, d in g.edges(data=True)
                  if d.get("type") == EDGE_INHERITS}
        # builder: source = short class name, target = whatever is in bases list
        assert ("Child", "mymodule.Base") in edges

    def test_export_json_shape(self, simple_graph):
        """export_graph_json must return nodes and edges lists."""
        data = export_graph_json(simple_graph)
        assert "nodes" in data
        assert "edges" in data
        assert data["node_count"] == simple_graph.number_of_nodes()
        assert data["edge_count"] == simple_graph.number_of_edges()

    def test_update_graph_replaces_module(self, simple_graph):
        """update_graph should remove old nodes for changed module and re-add fresh ones."""
        new_fn  = _make_fn("new_handler", summary="Brand new function.")
        new_res = _make_result("mymodule", functions=[new_fn])
        updated = update_graph(simple_graph, [new_res])
        # Old function gone, new one present
        assert "new_handler" in updated
        # Old functions from that module should be removed
        assert "handle_request" not in updated


# ── Query engine tests ────────────────────────────────────────

class TestGetDependencies:

    def test_direct_deps(self, simple_graph):
        """handle_request directly calls process_order."""
        result = get_dependencies(simple_graph, "handle_request")
        assert "process_order" in result["direct"]

    def test_transitive_deps(self, simple_graph):
        """handle_request transitively depends on check_access via process_order."""
        result = get_dependencies(simple_graph, "handle_request")
        assert "check_access" in result["transitive"]

    def test_leaf_has_no_deps(self, simple_graph):
        """check_access calls nobody — should have zero dependencies."""
        result = get_dependencies(simple_graph, "check_access")
        assert result["total_deps"] == 0

    def test_unknown_function(self, simple_graph):
        """Non-existent function should return an error key."""
        result = get_dependencies(simple_graph, "nonexistent_fn")
        assert "error" in result


class TestGetImpact:

    def test_direct_callers(self, simple_graph):
        """process_order is directly called by handle_request."""
        result = get_impact(simple_graph, "process_order")
        assert "handle_request" in result["direct_callers"]

    def test_transitive_impact(self, simple_graph):
        """Changing check_access affects process_order AND handle_request."""
        result = get_impact(simple_graph, "check_access")
        assert "process_order"  in result["all_affected"]
        assert "handle_request" in result["all_affected"]

    def test_risk_levels(self, simple_graph):
        """check_access is called by 2 things — risk should be non-zero."""
        result = get_impact(simple_graph, "check_access")
        assert result["risk_level"] in ("low", "medium", "high")

    def test_root_has_no_callers(self, simple_graph):
        """handle_request is not called by anything — risk should be none."""
        result = get_impact(simple_graph, "handle_request")
        assert result["risk_level"] == "none"
        assert result["affected_count"] == 0


class TestFindDeadCode:

    def test_uncalled_function_detected(self):
        """A function with no callers should appear in dead code results."""
        fns = [
            _make_fn("used_fn",   calls=[]),
            _make_fn("unused_fn", calls=[]),
        ]
        # only used_fn gets called by something
        caller = _make_fn("caller", calls=["used_fn"])
        result = _make_result("mod", functions=[caller, fns[0], fns[1]])
        g      = build_graph([result])
        dead   = find_dead_code(g)
        names  = [d["name"] for d in dead]
        assert "unused_fn" in names

    def test_called_function_not_dead(self, simple_graph):
        """process_order is called by handle_request — must NOT appear as dead code."""
        dead  = find_dead_code(simple_graph)
        # find_dead_code returns dicts with 'name' key (the short function name)
        names = [d["name"] for d in dead]
        # process_order has an inbound CALLS edge so it is not dead
        assert "process_order" not in names
        # handle_request has no callers so it IS dead (it is an entry point)
        # — we do NOT assert it appears; that depends on entry_points default list

    def test_dunder_methods_excluded(self):
        """__init__ and __str__ are called by Python internally — never dead."""
        fns    = [_make_fn("__init__"), _make_fn("__str__")]
        result = _make_result("mod", functions=fns)
        g      = build_graph([result])
        dead   = find_dead_code(g)
        names  = [d["name"] for d in dead]
        assert "__init__" not in names
        assert "__str__"  not in names


class TestSearchBySummary:

    def test_keyword_match(self, simple_graph):
        """search_by_summary should find functions whose summary contains the keyword."""
        results = search_by_summary(simple_graph, "HTTP")
        names   = [r["name"] for r in results]
        assert "handle_request" in names

    def test_case_insensitive(self, simple_graph):
        """Search should be case-insensitive."""
        upper  = search_by_summary(simple_graph, "HTTP")
        lower  = search_by_summary(simple_graph, "http")
        assert len(upper) == len(lower)

    def test_no_match_returns_empty(self, simple_graph):
        """Non-matching keyword should return empty list."""
        results = search_by_summary(simple_graph, "xyznonexistentterm")
        assert results == []

    def test_partial_keyword_match(self, simple_graph):
        """Partial word match should work — 'permiss' matches 'permissions'."""
        results = search_by_summary(simple_graph, "permiss")
        names   = [r["name"] for r in results]
        assert "check_access" in names


class TestCheckCompliance:

    def test_compliant_when_all_approved(self, simple_graph):
        """If the function's module is approved, compliance should pass."""
        result = check_compliance(simple_graph, approved_modules=["mymodule"])
        assert result["compliant"] is True

    def test_violation_when_not_approved(self, simple_graph):
        """If the module is not in the approved list, there should be violations."""
        result = check_compliance(simple_graph, approved_modules=["other_module"])
        assert result["compliant"] is False
        assert result["violation_count"] > 0


# ── Pipeline stats test ───────────────────────────────────────

class TestSummariseStats:
    """
    Verify that SummariseStats fields are correctly populated
    (this was Bug 1 — they always showed 0 before the fix).
    """

    def test_auto_count_increments_for_trivial(self):
        """Trivial functions (complexity ≤ 2) should increment auto_count."""
        from llm.summariser import summarise_functions, SummariseStats
        from llm.cache import clear_cache
        clear_cache()

        # A getter has complexity 0 — it should be auto-labelled
        fns = [_make_fn("get_name")]
        _, stats = summarise_functions(fns, graph=None)
        assert stats.auto_count >= 1
        assert stats.llm_count  == 0
        assert stats.cache_count == 0

    def test_stats_are_dataclass(self):
        """SummariseStats must be importable and have the three expected fields."""
        from llm.summariser import SummariseStats
        s = SummariseStats()
        assert hasattr(s, "auto_count")
        assert hasattr(s, "cache_count")
        assert hasattr(s, "llm_count")
        assert s.auto_count  == 0
        assert s.cache_count == 0
        assert s.llm_count   == 0
