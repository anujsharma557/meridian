# ============================================================
# meridian/src/parser/incremental.py
#
# Improvement 6 — Incremental Parsing
#
# On every scan, we hash each Python file. Only files whose
# hash has changed since the last scan are re-parsed and
# re-enriched. Everything else reuses the cached graph data.
#
# This makes repeat scans on large codebases ~10x faster —
# a 10,000-line codebase that had 50 lines change only
# processes those 50 lines.
# ============================================================

import hashlib
import sqlite3
from pathlib import Path
from typing import List, Tuple

from config import HASH_DB, IGNORED_DIRS, SUPPORTED_EXTENSIONS


# ── Database setup ───────────────────────────────────────────

def _get_connection() -> sqlite3.Connection:
    """
    Open (or create) the SQLite database that stores file hashes.
    Called once per scan — the table is created if it doesn't exist.
    """
    conn = sqlite3.connect(HASH_DB)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS file_hashes (
            filepath  TEXT PRIMARY KEY,   -- absolute path to the file
            hash      TEXT NOT NULL,      -- sha256 of file contents
            scanned_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    return conn


# ── Core hashing logic ───────────────────────────────────────

def _hash_file(filepath: Path) -> str:
    """
    Compute a SHA-256 hash of a file's contents.

    SHA-256 is used because:
    - It's deterministic (same file always gives same hash)
    - It's fast enough for source files
    - It's collision-resistant (two different files won't match)

    Args:
        filepath: Path to the file to hash.

    Returns:
        Hex string of the SHA-256 digest (64 characters).
    """
    sha = hashlib.sha256()
    with open(filepath, "rb") as f:
        # Read in chunks to handle large files without loading all into memory
        for chunk in iter(lambda: f.read(8192), b""):
            sha.update(chunk)
    return sha.hexdigest()


# ── File discovery ───────────────────────────────────────────

def _walk_python_files(directory: Path) -> List[Path]:
    """
    Recursively find all Python files in a directory,
    skipping ignored folders (venv, __pycache__, .git, etc.).

    Args:
        directory: Root directory to scan from.

    Returns:
        Sorted list of Path objects for all .py files found.
    """
    results = []
    for path in directory.rglob("*"):
        # Skip any file inside an ignored directory
        if any(ignored in path.parts for ignored in IGNORED_DIRS):
            continue
        # Only include files with supported extensions
        if path.is_file() and path.suffix in SUPPORTED_EXTENSIONS:
            results.append(path)
    return sorted(results)


# ── Main public API ──────────────────────────────────────────

def get_changed_files(directory: Path) -> Tuple[List[Path], List[Path]]:
    """
    Compare current file hashes against stored hashes.
    Returns only the files that are new or have changed.

    This is the entry point called by the main scan pipeline.
    Unchanged files are skipped — their graph data is reused as-is.

    Args:
        directory: Root directory of the codebase to scan.

    Returns:
        Tuple of:
          - changed_files: Files that are new or modified since last scan
          - all_files: Every Python file found (for reference/reporting)
    """
    conn     = _get_connection()
    cursor   = conn.cursor()
    all_files    = _walk_python_files(directory)
    changed_files = []

    for filepath in all_files:
        str_path     = str(filepath)
        current_hash = _hash_file(filepath)

        # Look up stored hash for this file
        row = cursor.execute(
            "SELECT hash FROM file_hashes WHERE filepath = ?", (str_path,)
        ).fetchone()

        if row is None:
            # File is new — never seen before
            changed_files.append(filepath)
        elif row[0] != current_hash:
            # File has been modified since last scan
            changed_files.append(filepath)
        # else: hash matches → file unchanged → skip

    conn.close()
    return changed_files, all_files


def update_file_hashes(filepaths: List[Path]) -> None:
    """
    After successfully processing a batch of files, update their
    stored hashes so they won't be re-processed next scan.

    Called at the END of a scan, only for files that were
    successfully parsed and enriched.

    Args:
        filepaths: List of files whose hashes should be updated.
    """
    conn = _get_connection()
    for filepath in filepaths:
        conn.execute("""
            INSERT INTO file_hashes (filepath, hash)
            VALUES (?, ?)
            ON CONFLICT(filepath) DO UPDATE SET
                hash       = excluded.hash,
                scanned_at = CURRENT_TIMESTAMP
        """, (str(filepath), _hash_file(filepath)))
    conn.commit()
    conn.close()


def clear_hash_cache() -> None:
    """
    Wipe all stored file hashes, forcing a full re-scan next time.
    Useful when you want to rebuild the entire graph from scratch.
    """
    conn = _get_connection()
    conn.execute("DELETE FROM file_hashes")
    conn.commit()
    conn.close()
