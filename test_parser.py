# ============================================================
# meridian/tests/test_parser.py
#
# Unit tests for the parsing and pseudocode layers.
# Run with: pytest tests/ -v
#
# sys.path is set up automatically by tests/conftest.py
# ============================================================

import pytest

from parser.pseudocode import (
    compute_complexity,
    is_trivial,
    auto_label,
    convert_to_pseudocode,
)
from parser.cst_extractor import parse_file
from llm.cache import hash_code, store_summary, get_summary, clear_cache


# ── Complexity tests ──────────────────────────────────────────

class TestComplexity:

    def test_trivial_getter(self):
        """A simple getter should have complexity 0."""
        code = "def get_name(self):\n    return self.name"
        assert compute_complexity(code) == 0

    def test_simple_if(self):
        """A function with one if should have complexity 1."""
        code = "def check(x):\n    if x > 0:\n        return True\n    return False"
        assert compute_complexity(code) == 1

    def test_complex_function(self):
        """A function with multiple branches should score higher."""
        code = """
def process(user, order):
    if not user:
        return None
    for item in order.items:
        if item.stock == 0:
            raise ValueError
        elif item.price < 0:
            return False
    try:
        save(order)
    except Exception:
        rollback()
    return True
"""
        score = compute_complexity(code)
        assert score >= 5

    def test_is_trivial_threshold(self):
        """Score <= 2 should be trivial."""
        assert is_trivial(0) is True
        assert is_trivial(2) is True
        assert is_trivial(3) is False


# ── Auto-label tests ──────────────────────────────────────────

class TestAutoLabel:

    def test_getter_label(self):
        label = auto_label("get_username", "def get_username(self): return self.username")
        assert "username" in label.lower()

    def test_setter_label(self):
        label = auto_label("set_password", "def set_password(self, pw): self.pw = pw")
        assert "password" in label.lower()

    def test_init_label(self):
        label = auto_label("__init__", "def __init__(self, x): self.x = x")
        assert "initialises" in label.lower() or "initialize" in label.lower()

    def test_bool_check_label(self):
        label = auto_label("is_active", "def is_active(self): return self.active")
        assert "active" in label.lower()


# ── Pseudocode conversion tests ───────────────────────────────

class TestPseudocode:

    def test_if_conversion(self):
        flows = ['if user.role == "admin":\n    return True']
        pseudo = convert_to_pseudocode(flows, "check_access")
        assert "IF" in pseudo
        assert "check_access" in pseudo

    def test_for_conversion(self):
        flows = ["for item in items:\n    process(item)"]
        pseudo = convert_to_pseudocode(flows, "process_items")
        assert "FOR EACH" in pseudo

    def test_empty_control_flow(self):
        pseudo = convert_to_pseudocode([], "simple_fn")
        assert "simple_fn" in pseudo
        assert "no branching" in pseudo


# ── Cache tests ───────────────────────────────────────────────

class TestCache:

    def setup_method(self):
        """Clear cache before each test."""
        clear_cache()

    def test_store_and_retrieve(self):
        code    = "def foo(): return 1"
        h       = hash_code(code)
        summary = "Returns the value 1."
        store_summary(h, "foo", "mymodule", summary)
        assert get_summary(h) == summary

    def test_cache_miss(self):
        assert get_summary("nonexistent_hash_abc123") is None

    def test_hash_consistency(self):
        """Same code should always produce the same hash."""
        code = "def bar(x): return x * 2"
        assert hash_code(code) == hash_code(code)

    def test_different_code_different_hash(self):
        code1 = "def foo(): return 1"
        code2 = "def foo(): return 2"
        assert hash_code(code1) != hash_code(code2)


# ── Parser integration test ───────────────────────────────────

class TestParser:

    def test_parse_simple_file(self, tmp_path):
        """Parser should extract function info from a simple file."""
        sample = tmp_path / "sample.py"
        sample.write_text("""
def greet(name: str) -> str:
    \"\"\"Return a greeting message.\"\"\"
    if not name:
        return "Hello!"
    return f"Hello, {name}!"

class Greeter:
    def __init__(self, prefix: str):
        self.prefix = prefix

    def greet(self, name: str) -> str:
        return f"{self.prefix}, {name}!"
""")
        result = parse_file(sample)
        assert len(result.errors) == 0
        fn_names = [fn.name for fn in result.functions]
        assert "greet" in fn_names
        cls_names = [cls.name for cls in result.classes]
        assert "Greeter" in cls_names

    def test_parse_imports(self, tmp_path):
        sample = tmp_path / "importer.py"
        sample.write_text("import os\nfrom pathlib import Path\n\ndef foo(): pass\n")
        result = parse_file(sample)
        assert any("import os" in imp for imp in result.imports)

    def test_parse_error_handled(self, tmp_path):
        """Parser should handle broken files without crashing."""
        bad_file = tmp_path / "broken.py"
        bad_file.write_bytes(b"\xff\xfe invalid utf8 \x00")
        result = parse_file(bad_file)
        # Should not raise — errors are recorded in result.errors
        assert isinstance(result.errors, list)
