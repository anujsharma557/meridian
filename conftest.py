# ============================================================
# meridian/tests/conftest.py
#
# Pytest configuration — runs automatically before any test.
#
# Problem it solves:
#   All source modules live under src/ and import each other
#   using bare names (e.g. "from config import ...").
#   Without this file, pytest cannot resolve those imports
#   because src/ is not on sys.path by default.
#
# Fix:
#   Insert src/ at the front of sys.path before any test
#   module is collected. This mirrors what cli.py already
#   does at runtime via sys.path.insert(0, ...).
# ============================================================

import sys
from pathlib import Path

# Add src/ to sys.path so all internal imports resolve correctly
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
