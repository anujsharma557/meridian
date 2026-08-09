# ============================================================
# meridian/config.py
#
# Central configuration for Meridian.
# All tuneable settings live here — never hardcode values
# in individual modules. Load API keys from .env file.
# ============================================================

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# ── Project root resolution ───────────────────────────────────
# We resolve the project root from this file's location rather
# than using a hardcoded path, so config.py works correctly
# regardless of where it lives (project root, src/, or installed
# as a package). The root is defined as the directory that contains
# either a .env file, a src/ folder, or this config.py itself.
#
# Search order:
#   1. Parent of src/ (standard layout: config.py inside src/)
#   2. Directory containing this file (flat layout)
#
_THIS_FILE = Path(__file__).resolve()
_CANDIDATE = _THIS_FILE.parent          # directory containing config.py

# If we are inside a src/ directory, step up one level to the project root
if _CANDIDATE.name == "src":
    PROJECT_ROOT = _CANDIDATE.parent
else:
    PROJECT_ROOT = _CANDIDATE

# Load .env from project root (contains ANTHROPIC_API_KEY etc.)
# Falls back silently if .env does not exist — env vars still work.
load_dotenv(PROJECT_ROOT / ".env")


# ── Project paths ────────────────────────────────────────────
BASE_DIR   = PROJECT_ROOT
DATA_DIR   = BASE_DIR / "data"
CACHE_DIR  = DATA_DIR / "cache"
CACHE_DB   = CACHE_DIR / "summaries.db"    # SQLite summary cache
HASH_DB    = CACHE_DIR / "file_hashes.db"  # Incremental scan hashes

# Ensure cache directories exist at import time.
# exist_ok=True means this is safe to call repeatedly.
CACHE_DIR.mkdir(parents=True, exist_ok=True)


# ── LLM settings ─────────────────────────────────────────────
ANTHROPIC_API_KEY  = os.getenv("ANTHROPIC_API_KEY", "")
LLM_MODEL          = "claude-sonnet-4-20250514"  # Model used for summarisation
LLM_MAX_TOKENS     = 2048                         # Max tokens per LLM response
LLM_BATCH_SIZE     = 15                           # Functions per batch LLM call
LLM_TEMPERATURE    = 0.2                          # Low temperature = consistent summaries


# ── Parser settings ──────────────────────────────────────────
# Only scan files with these extensions
SUPPORTED_EXTENSIONS = {".py"}

# Directories to always skip during scanning
IGNORED_DIRS = {
    "__pycache__", ".git", ".venv", "venv", "env",
    "node_modules", ".mypy_cache", ".pytest_cache",
    "dist", "build", "*.egg-info",
}


# ── Complexity filter thresholds (Improvement 4) ─────────────
# Functions with complexity score <= this are auto-labelled (no LLM)
COMPLEXITY_AUTO_LABEL_THRESHOLD = 2

# Complexity is measured by counting decision-point keywords
COMPLEXITY_KEYWORDS = {"if", "elif", "else", "for", "while", "try", "except", "and", "or"}


# ── Graph settings ───────────────────────────────────────────
# Maximum depth for traversal queries (prevent infinite loops)
MAX_TRAVERSAL_DEPTH = 10

# Number of caller/callee neighbours to inject as LLM context (Improvement 5)
CONTEXT_NEIGHBOUR_LIMIT = 5


# ── Output settings ──────────────────────────────────────────
DEFAULT_EXPORT_PATH = DATA_DIR / "graph_export.json"
