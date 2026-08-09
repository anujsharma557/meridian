# ============================================================
# meridian/src/pipeline.py
#
# Main Scan Pipeline — Orchestrator
#
# This is the top-level entry point that wires all layers together.
# It runs the complete Meridian pipeline end-to-end:
#
#   1. Incremental change detection (Imp 6)
#   2. CST parsing via tree-sitter
#   3. Complexity scoring + auto-labelling (Imp 4)
#   4. Summary cache check (Imp 2)
#   5. Pseudocode conversion (Imp 1)
#   6. Graph context injection (Imp 5)
#   7. Batch LLM summarisation (Imp 3)
#   8. Knowledge graph construction
#   9. JSON export
#
# Called by the CLI and can also be imported directly
# into other Python scripts or Jupyter notebooks.
# ============================================================

import json
import sys
import time
from pathlib import Path
from typing import Optional

# Ensure the src/ directory is on the path so all internal imports resolve
# correctly whether this file is run directly, imported by the CLI, or
# executed from a test via pytest.
sys.path.insert(0, str(Path(__file__).parent))

import networkx as nx
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich.table import Table

from config import DEFAULT_EXPORT_PATH
from parser.incremental import get_changed_files, update_file_hashes
from parser.cst_extractor import parse_directory
from llm.summariser import summarise_functions, summarise_classes, SummariseStats
from graph.builder import build_graph, update_graph, export_graph_json

console = Console()


# ── Pipeline result ───────────────────────────────────────────

class ScanResult:
    """
    Holds all outputs from a completed Meridian scan.
    Returned by run_scan() to the caller.
    """

    def __init__(self):
        self.graph:            Optional[nx.DiGraph] = None
        self.files_scanned:    int = 0
        self.files_changed:    int = 0
        self.functions_found:  int = 0
        self.functions_llm:    int = 0   # sent to LLM
        self.functions_cached: int = 0   # served from cache
        self.functions_auto:   int = 0   # auto-labelled (trivial)
        self.errors:           list = []
        self.duration_seconds: float = 0.0
        self.export_path:      Optional[str] = None

    def print_summary(self):
        """Print a formatted summary table to the terminal."""
        table = Table(title="Meridian Scan Complete", show_header=True)
        table.add_column("Metric",  style="dim")
        table.add_column("Value",   justify="right")

        table.add_row("Files scanned",         str(self.files_scanned))
        table.add_row("Files changed",          str(self.files_changed))
        table.add_row("Functions found",        str(self.functions_found))
        table.add_row("LLM calls (batch)",      str(self.functions_llm))
        table.add_row("Cache hits (free)",      str(self.functions_cached))
        table.add_row("Auto-labelled (trivial)",str(self.functions_auto))
        table.add_row("Errors",                 str(len(self.errors)))
        table.add_row("Duration",               f"{self.duration_seconds:.1f}s")
        if self.export_path:
            table.add_row("Export path",        self.export_path)

        console.print(table)


# ── Main pipeline ─────────────────────────────────────────────

def run_scan(
    directory:    Path,
    export_path:  Optional[Path] = None,
    full_rescan:  bool = False,
    existing_graph: Optional[nx.DiGraph] = None,
) -> ScanResult:
    """
    Run the full Meridian scan pipeline on a Python codebase directory.

    Args:
        directory:      Root directory of the codebase to scan.
        export_path:    Where to save the graph JSON. Uses default if None.
        full_rescan:    If True, ignore incremental cache and scan everything.
        existing_graph: Pass an existing graph to update incrementally.
                        If None, a new graph is built from scratch.

    Returns:
        ScanResult with graph, statistics, and export path.
    """
    result    = ScanResult()
    start     = time.time()
    out_path  = export_path or DEFAULT_EXPORT_PATH

    console.print(f"\n[bold]Meridian[/bold] scanning [cyan]{directory}[/cyan]\n")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        transient=True,
    ) as progress:

        # ── Step 1: Detect changed files (Improvement 6) ─────
        task = progress.add_task("Detecting changed files...", total=None)
        if full_rescan:
            from parser.incremental import _walk_python_files
            changed_files = _walk_python_files(directory)
            all_files     = changed_files
        else:
            changed_files, all_files = get_changed_files(directory)

        result.files_scanned  = len(all_files)
        result.files_changed  = len(changed_files)
        progress.update(task, description=f"[green]{len(changed_files)} file(s) to process")

        if not changed_files:
            console.print("[green]No changes detected. Graph is up to date.[/green]")
            result.graph          = existing_graph
            result.duration_seconds = time.time() - start
            return result

        # ── Step 2: Parse changed files ───────────────────────
        progress.update(task, description="Parsing Python files (tree-sitter)...")
        parse_results = parse_directory(directory, filepaths=changed_files)

        # Collect errors from parsing
        for pr in parse_results:
            result.errors.extend(pr.errors)

        # Collect all functions and classes from parse results
        all_functions = []
        all_classes   = []
        for pr in parse_results:
            all_functions.extend(pr.functions)
            all_classes.extend(pr.classes)

        result.functions_found = len(all_functions)
        progress.update(task, description=f"[green]Parsed {len(all_functions)} functions, {len(all_classes)} classes")

        # ── Step 3–7: Summarise functions (all improvements) ──
        progress.update(task, description="Enriching with LLM summaries...")

        # Pass existing graph for context injection (Improvement 5)
        # summarise_functions now returns (functions, SummariseStats) so we
        # can populate ScanResult accurately instead of always showing zeros.
        graph_for_context = existing_graph
        summarised, s_stats = summarise_functions(
            all_functions, graph=graph_for_context
        )

        # Wire the summariser breakdown into ScanResult
        result.functions_auto   = s_stats.auto_count
        result.functions_cached = s_stats.cache_count
        result.functions_llm    = s_stats.llm_count

        # Summarise classes (they were previously added to the graph
        # with summary=None — now they get real LLM descriptions too)
        if all_classes:
            progress.update(task, description=f"Enriching {len(all_classes)} class summaries...")
            summarise_classes(all_classes)

        progress.update(task, description="[green]Summaries complete")

        # ── Step 8: Build / update knowledge graph ────────────
        progress.update(task, description="Building knowledge graph...")

        if existing_graph is not None and not full_rescan:
            # Incremental update: only rebuild changed modules
            result.graph = update_graph(existing_graph, parse_results)
        else:
            # Full build: process all parse results
            result.graph = build_graph(parse_results)

        progress.update(task, description=f"[green]Graph built: {result.graph.number_of_nodes()} nodes")

        # ── Step 9: Export to JSON ────────────────────────────
        progress.update(task, description="Exporting graph to JSON...")
        graph_data = export_graph_json(result.graph)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(graph_data, f, indent=2)
        result.export_path = str(out_path)

        # ── Step 10: Update file hash cache ───────────────────
        update_file_hashes(changed_files)
        progress.update(task, description="[green]Done")

    result.duration_seconds = time.time() - start
    result.print_summary()

    if result.errors:
        console.print(f"\n[yellow]Warnings ({len(result.errors)}):[/yellow]")
        for err in result.errors[:5]:
            console.print(f"  [dim]{err}[/dim]")

    return result
