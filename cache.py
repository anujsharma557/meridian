# ============================================================
# meridian/src/llm/cache.py
#
# Improvement 2 — Summary Caching
#
# Stores LLM-generated summaries in a SQLite database,
# keyed by the SHA-256 hash of the function's source code.
#
# Why hash the source code?
#   If a function's code hasn't changed, its summary won't
#   change either. By caching on code hash, we never call
#   the LLM twice for the same function — even across
#   different scan sessions or different machines (if the
#   cache DB is shared).
#
# Token saving on repeat scans: ~95%
# ============================================================

import hashlib
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from config import CACHE_DB


# ── Database setup ───────────────────────────────────────────

def _get_connection() -> sqlite3.Connection:
    """
    Open (or create) the SQLite summary cache database.
    The table is created on first use.

    Returns:
        An open sqlite3.Connection to the cache database.
    """
    conn = sqlite3.connect(CACHE_DB)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS summaries (
            code_hash   TEXT PRIMARY KEY,     -- SHA-256 of function source code
            fn_name     TEXT NOT NULL,        -- Function name (for readability)
            module      TEXT,                 -- Module path
            summary     TEXT NOT NULL,        -- LLM-generated business summary
            source      TEXT NOT NULL,        -- 'llm' or 'auto' (rule-based)
            created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            used_count  INTEGER DEFAULT 0     -- How many times this was reused
        )
    """)
    conn.commit()
    return conn


# ── Hash computation ─────────────────────────────────────────

def hash_code(source_code: str) -> str:
    """
    Compute a SHA-256 hash of function source code.
    Used as the cache key — if code is unchanged, hash is unchanged.

    Args:
        source_code: Raw Python source text of the function.

    Returns:
        64-character hex SHA-256 string.
    """
    return hashlib.sha256(source_code.encode("utf-8")).hexdigest()


# ── Cache read operations ─────────────────────────────────────

def get_summary(code_hash: str) -> Optional[str]:
    """
    Look up a cached summary by code hash.

    Args:
        code_hash: SHA-256 hash of the function's source code.

    Returns:
        Cached summary string if found, None if not in cache.
    """
    conn = _get_connection()
    row = conn.execute(
        "SELECT summary FROM summaries WHERE code_hash = ?", (code_hash,)
    ).fetchone()

    if row:
        # Increment usage counter — useful for analytics
        conn.execute(
            "UPDATE summaries SET used_count = used_count + 1 WHERE code_hash = ?",
            (code_hash,)
        )
        conn.commit()

    conn.close()
    return row[0] if row else None


def get_summaries_bulk(code_hashes: List[str]) -> Dict[str, str]:
    """
    Look up multiple summaries at once using a single SQL query.
    Much faster than calling get_summary() in a loop.

    Args:
        code_hashes: List of SHA-256 hash strings.

    Returns:
        Dict mapping code_hash → summary for all cache hits.
        Missing hashes are simply absent from the dict.
    """
    if not code_hashes:
        return {}

    conn = _get_connection()
    # Use SQL IN clause for bulk lookup
    placeholders = ",".join("?" * len(code_hashes))
    rows = conn.execute(
        f"SELECT code_hash, summary FROM summaries WHERE code_hash IN ({placeholders})",
        code_hashes
    ).fetchall()
    conn.close()

    return {row[0]: row[1] for row in rows}


# ── Cache write operations ────────────────────────────────────

def store_summary(code_hash: str, fn_name: str, module: str,
                   summary: str, source: str = "llm") -> None:
    """
    Store a new summary in the cache.

    Args:
        code_hash: SHA-256 hash of the function source.
        fn_name:   Function name (stored for human readability).
        module:    Module path of the function.
        summary:   The summary text to store.
        source:    'llm' for LLM-generated, 'auto' for rule-based.
    """
    conn = _get_connection()
    conn.execute("""
        INSERT INTO summaries (code_hash, fn_name, module, summary, source)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(code_hash) DO UPDATE SET
            summary    = excluded.summary,
            source     = excluded.source,
            created_at = CURRENT_TIMESTAMP
    """, (code_hash, fn_name, module, summary, source))
    conn.commit()
    conn.close()


def store_summaries_bulk(entries: List[Tuple[str, str, str, str, str]]) -> None:
    """
    Store multiple summaries in a single database transaction.
    Much faster than calling store_summary() in a loop.

    Args:
        entries: List of (code_hash, fn_name, module, summary, source) tuples.
    """
    if not entries:
        return

    conn = _get_connection()
    conn.executemany("""
        INSERT INTO summaries (code_hash, fn_name, module, summary, source)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(code_hash) DO UPDATE SET
            summary    = excluded.summary,
            source     = excluded.source,
            created_at = CURRENT_TIMESTAMP
    """, entries)
    conn.commit()
    conn.close()


# ── Cache management ──────────────────────────────────────────

def get_cache_stats() -> Dict:
    """
    Return statistics about the current state of the summary cache.
    Useful for CLI reporting and monitoring token savings.

    Returns:
        Dict with keys: total_entries, llm_entries, auto_entries,
                        total_reuses, oldest_entry, newest_entry
    """
    conn = _get_connection()
    row = conn.execute("""
        SELECT
            COUNT(*)                                          AS total,
            SUM(CASE WHEN source = 'llm'  THEN 1 ELSE 0 END) AS llm_count,
            SUM(CASE WHEN source = 'auto' THEN 1 ELSE 0 END) AS auto_count,
            SUM(used_count)                                   AS total_reuses,
            MIN(created_at)                                   AS oldest,
            MAX(created_at)                                   AS newest
        FROM summaries
    """).fetchone()
    conn.close()

    return {
        "total_entries": row[0],
        "llm_entries":   row[1],
        "auto_entries":  row[2],
        "total_reuses":  row[3],
        "oldest_entry":  row[4],
        "newest_entry":  row[5],
    }


def clear_cache() -> None:
    """
    Wipe all cached summaries, forcing full LLM re-summarisation next scan.
    Use with caution — this will increase LLM costs on next run.
    """
    conn = _get_connection()
    conn.execute("DELETE FROM summaries")
    conn.commit()
    conn.close()
