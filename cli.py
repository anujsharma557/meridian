# ============================================================
# meridian/src/cli.py
#
# Command-Line Interface
#
# Exposes all Meridian features as terminal commands.
# Built with Click for clean argument parsing and Rich
# for beautiful terminal output.
#
# Usage:
#   python cli.py scan ./myproject
#   python cli.py query ./myproject "how does authentication work?"
#   python cli.py impact ./myproject check_access
#   python cli.py deps ./myproject process_order
#   python cli.py dead-code ./myproject
#   python cli.py compliance ./myproject --approved os,sys,pathlib
#   python cli.py stats
# ============================================================

import json
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

# Add src to path so imports work
sys.path.insert(0, str(Path(__file__).parent))

from pipeline import run_scan
from llm.cache import get_cache_stats, clear_cache
from parser.incremental import clear_hash_cache

console = Console()


# ── CLI group ─────────────────────────────────────────────────

@click.group()
def cli():
    """
    Meridian — Python Codebase Knowledge Graph Tool

    Scans a Python codebase, builds a knowledge graph,
    enriches it with LLM summaries, and lets you query
    dependencies, impact, and business logic.
    """
    pass


# ── scan command ──────────────────────────────────────────────

@cli.command()
@click.argument("directory", type=click.Path(exists=True))
@click.option("--full", is_flag=True, help="Force full rescan (ignore incremental cache)")
@click.option("--export", type=click.Path(), default=None, help="Path to export graph JSON")
def scan(directory: str, full: bool, export: str):
    """
    Scan a Python codebase and build the knowledge graph.

    DIRECTORY is the root folder of the codebase to scan.

    Example:
        python cli.py scan ./myproject
        python cli.py scan ./myproject --full
        python cli.py scan ./myproject --export ./output/graph.json
    """
    dir_path    = Path(directory).resolve()
    export_path = Path(export) if export else None

    result = run_scan(
        directory    = dir_path,
        export_path  = export_path,
        full_rescan  = full,
    )

    if result.errors:
        console.print(f"\n[yellow]Completed with {len(result.errors)} warning(s)[/yellow]")
    else:
        console.print("\n[green]Scan completed successfully.[/green]")


# ── query command ─────────────────────────────────────────────

@cli.command()
@click.argument("directory", type=click.Path(exists=True))
@click.argument("question")
@click.option("--graph", type=click.Path(), default=None, help="Path to graph JSON file")
def query(directory: str, question: str, graph: str):
    """
    Ask a natural-language question about the codebase.

    DIRECTORY is the codebase root (used to locate graph JSON).
    QUESTION is a natural-language question about the code.

    Example:
        python cli.py query ./myproject "how does user authentication work?"
        python cli.py query ./myproject "which functions handle payment processing?"
    """
    from query.engine import query_codebase
    import networkx as nx

    graph_path = Path(graph) if graph else Path(directory) / "data" / "graph_export.json"

    if not graph_path.exists():
        console.print(f"[red]Graph not found at {graph_path}. Run 'scan' first.[/red]")
        return

    # Load graph from JSON
    g = _load_graph_from_json(graph_path)

    console.print(f"\n[bold]Question:[/bold] {question}\n")
    answer = query_codebase(g, question)
    console.print(Panel(answer, title="Answer", border_style="green"))


# ── impact command ────────────────────────────────────────────

@cli.command()
@click.argument("directory", type=click.Path(exists=True))
@click.argument("function_name")
@click.option("--graph", type=click.Path(), default=None)
def impact(directory: str, function_name: str, graph: str):
    """
    Show the blast radius of changing a function.

    Lists all functions that directly or transitively call
    FUNCTION_NAME, grouped by module.

    Example:
        python cli.py impact ./myproject check_access
    """
    from query.engine import get_impact

    graph_path = Path(graph) if graph else Path(directory) / "data" / "graph_export.json"
    g = _load_graph_from_json(graph_path)

    result = get_impact(g, function_name)

    if "error" in result:
        console.print(f"[red]{result['error']}[/red]")
        return

    risk_colors = {"none": "green", "low": "blue", "medium": "yellow", "high": "red"}
    risk_color  = risk_colors.get(result["risk_level"], "white")

    console.print(f"\n[bold]Impact analysis:[/bold] {function_name}")
    console.print(f"Risk level: [{risk_color}]{result['risk_level'].upper()}[/{risk_color}]")
    console.print(f"Affected functions: {result['affected_count']}\n")

    if result["by_module"]:
        table = Table(show_header=True)
        table.add_column("Module")
        table.add_column("Affected functions")
        for module, fns in result["by_module"].items():
            table.add_row(module, ", ".join(fns))
        console.print(table)
    else:
        console.print("[green]No other functions are affected.[/green]")


# ── deps command ──────────────────────────────────────────────

@cli.command()
@click.argument("directory", type=click.Path(exists=True))
@click.argument("function_name")
@click.option("--graph", type=click.Path(), default=None)
def deps(directory: str, function_name: str, graph: str):
    """
    Show all dependencies of a function.

    Lists all functions that FUNCTION_NAME calls, directly
    and transitively.

    Example:
        python cli.py deps ./myproject process_order
    """
    from query.engine import get_dependencies

    graph_path = Path(graph) if graph else Path(directory) / "data" / "graph_export.json"
    g = _load_graph_from_json(graph_path)

    result = get_dependencies(g, function_name)

    if "error" in result:
        console.print(f"[red]{result['error']}[/red]")
        return

    console.print(f"\n[bold]Dependencies of:[/bold] {function_name}")
    console.print(f"Direct calls: {len(result['direct'])}")
    console.print(f"Total (transitive): {result['total_deps']}\n")

    if result["by_level"]:
        table = Table(show_header=True)
        table.add_column("Depth")
        table.add_column("Functions")
        for level, fns in sorted(result["by_level"].items()):
            table.add_row(f"Level {level}", ", ".join(fns))
        console.print(table)


# ── dead-code command ─────────────────────────────────────────

@cli.command("dead-code")
@click.argument("directory", type=click.Path(exists=True))
@click.option("--graph", type=click.Path(), default=None)
def dead_code(directory: str, graph: str):
    """
    Find functions that are never called anywhere.

    Example:
        python cli.py dead-code ./myproject
    """
    from query.engine import find_dead_code

    graph_path = Path(graph) if graph else Path(directory) / "data" / "graph_export.json"
    g = _load_graph_from_json(graph_path)

    dead = find_dead_code(g)

    if not dead:
        console.print("[green]No dead code found.[/green]")
        return

    console.print(f"\n[yellow]Found {len(dead)} potentially unused function(s):[/yellow]\n")
    table = Table(show_header=True)
    table.add_column("Function")
    table.add_column("Module")
    table.add_column("Line")
    table.add_column("Summary")
    for fn in dead:
        table.add_row(fn["name"], fn["module"], str(fn["start_line"]), fn["summary"] or "—")
    console.print(table)


# ── search command ───────────────────────────────────────────

@cli.command()
@click.argument("directory", type=click.Path(exists=True))
@click.argument("keyword")
@click.option("--graph", type=click.Path(), default=None)
def search(directory: str, keyword: str, graph: str):
    """
    Search for functions by keyword in their business summary.

    Scans all LLM-generated summaries in the graph and returns
    every function whose summary contains the keyword. Useful for
    finding all code related to a business concept without reading
    the source — e.g. find everything related to "invoice" or
    "authentication" across the whole codebase.

    Example:
        python cli.py search ./myproject invoice
        python cli.py search ./myproject "user authentication"
    """
    from query.engine import search_by_summary

    graph_path = Path(graph) if graph else Path(directory) / "data" / "graph_export.json"

    if not graph_path.exists():
        console.print(f"[red]Graph not found at {graph_path}. Run 'scan' first.[/red]")
        return

    g       = _load_graph_from_json(graph_path)
    results = search_by_summary(g, keyword)

    if not results:
        console.print(f"[yellow]No functions found matching '{keyword}'.[/yellow]")
        return

    console.print(f"\n[bold]Found {len(results)} function(s) matching '{keyword}':[/bold]\n")
    table = Table(show_header=True)
    table.add_column("Function",  style="bold")
    table.add_column("Module",    style="dim")
    table.add_column("Summary")
    for r in results:
        table.add_row(r["name"], r["module"], r["summary"])
    console.print(table)


# ── compliance command ────────────────────────────────────────

@cli.command()
@click.argument("directory", type=click.Path(exists=True))
@click.option("--approved", required=True,
              help="Comma-separated list of approved module names. E.g. os,sys,pathlib")
@click.option("--graph", type=click.Path(), default=None)
def compliance(directory: str, approved: str, graph: str):
    """
    Check that all code uses only approved modules.

    Example:
        python cli.py compliance ./myproject --approved os,sys,pathlib,json
    """
    from query.engine import check_compliance

    graph_path    = Path(graph) if graph else Path(directory) / "data" / "graph_export.json"
    g             = _load_graph_from_json(graph_path)
    approved_list = [m.strip() for m in approved.split(",")]

    result = check_compliance(g, approved_list)

    if result["compliant"]:
        console.print(f"[green]All {result['clean_count']} functions are compliant.[/green]")
    else:
        console.print(f"[red]{result['summary']}[/red]\n")
        table = Table(show_header=True)
        table.add_column("Function")
        table.add_column("Module")
        table.add_column("Issue")
        for v in result["violations"]:
            table.add_row(v["function"], v["module"], v["issue"])
        console.print(table)


# ── visualise command ────────────────────────────────────────

@cli.command()
@click.argument("directory", type=click.Path(exists=True))
@click.option("--format", "fmt", default="html",
              type=click.Choice(["html", "png"], case_sensitive=False),
              show_default=True, help="Output format")
@click.option("--output", type=click.Path(), default=None,
              help="Output file path. Defaults to ./meridian_graph.html or .png")
@click.option("--max-nodes", default=200, show_default=True,
              help="Maximum nodes to render (largest by degree first)")
@click.option("--graph", type=click.Path(), default=None)
def visualise(directory: str, fmt: str, output: str, max_nodes: int, graph: str):
    """
    Render the knowledge graph as a visual diagram.

    HTML mode (default) — interactive diagram you can drag, zoom, and
    hover in any browser. Recommended for most codebases.

    PNG mode — static image, good for embedding in documents. Best
    for smaller codebases (under 80 nodes).

    Requires for HTML:  pip install pyvis
    Requires for PNG:   pip install matplotlib  (already in requirements)

    Example:
        python cli.py visualise ./myproject
        python cli.py visualise ./myproject --format png
        python cli.py visualise ./myproject --max-nodes 100 --output ./graph.html
    """
    from graph.visualise import export_graph_html, export_graph_png

    graph_path = Path(graph) if graph else Path(directory) / "data" / "graph_export.json"

    if not graph_path.exists():
        console.print(f"[red]Graph not found at {graph_path}. Run 'scan' first.[/red]")
        return

    g = _load_graph_from_json(graph_path)

    default_name = f"meridian_graph.{fmt}"
    out_path     = Path(output) if output else Path(directory) / default_name

    console.print(f"Rendering [cyan]{fmt.upper()}[/cyan] diagram ({g.number_of_nodes()} nodes)...")

    try:
        if fmt == "html":
            result_path = export_graph_html(g, out_path, max_nodes=max_nodes)
        else:
            result_path = export_graph_png(g, out_path, max_nodes=max_nodes)
        console.print(f"[green]Saved to {result_path}[/green]")
    except ImportError as e:
        console.print(f"[red]{e}[/red]")
    except Exception as e:
        console.print(f"[red]Visualisation failed: {e}[/red]")


# ── neo4j command ────────────────────────────────────────────

@cli.command()
@click.argument("directory", type=click.Path(exists=True))
@click.option("--uri",      default="bolt://localhost:7687", show_default=True,
              help="Neo4j connection URI")
@click.option("--username", default="neo4j", show_default=True,
              help="Neo4j username")
@click.option("--password", required=True, help="Neo4j password")
@click.option("--graph", type=click.Path(), default=None)
def neo4j(directory: str, uri: str, username: str, password: str, graph: str):
    """
    Export the knowledge graph to a Neo4j database.

    Writes all functions, classes, and relationships into Neo4j so you
    can explore the codebase visually using the Neo4j browser or run
    Cypher queries directly.

    Requires:  pip install neo4j
    Requires:  a running Neo4j instance (local or cloud)

    Example:
        python cli.py neo4j ./myproject --password secret
        python cli.py neo4j ./myproject --uri bolt://myserver:7687 --password secret
    """
    from graph.builder import export_graph_neo4j

    graph_path = Path(graph) if graph else Path(directory) / "data" / "graph_export.json"

    if not graph_path.exists():
        console.print(f"[red]Graph not found at {graph_path}. Run 'scan' first.[/red]")
        return

    g = _load_graph_from_json(graph_path)
    console.print(f"Exporting to Neo4j at [cyan]{uri}[/cyan]...")

    try:
        result = export_graph_neo4j(g, uri, username, password)
        console.print(f"[green]Export complete.[/green]")
        console.print(f"  Nodes written: {result['nodes_written']}")
        console.print(f"  Edges written: {result['edges_written']}")
        console.print(f"\nOpen [cyan]{uri.replace('bolt', 'http').replace('7687', '7474')}[/cyan] in your browser to explore.")
    except ImportError as e:
        console.print(f"[red]{e}[/red]")
    except Exception as e:
        console.print(f"[red]Neo4j export failed: {e}[/red]")


# ── stats command ─────────────────────────────────────────────

@cli.command()
def stats():
    """
    Show cache statistics — token savings, hit rates, etc.

    Example:
        python cli.py stats
    """
    cache_stats = get_cache_stats()

    table = Table(title="Meridian Cache Statistics", show_header=True)
    table.add_column("Metric", style="dim")
    table.add_column("Value", justify="right")
    table.add_row("Total cached summaries", str(cache_stats["total_entries"]))
    table.add_row("LLM-generated",          str(cache_stats["llm_entries"]))
    table.add_row("Auto-labelled (free)",   str(cache_stats["auto_entries"]))
    table.add_row("Times reused (0 tokens)",str(cache_stats["total_reuses"]))
    table.add_row("Oldest entry",           str(cache_stats["oldest_entry"]))
    table.add_row("Newest entry",           str(cache_stats["newest_entry"]))
    console.print(table)


# ── clear command ─────────────────────────────────────────────

@cli.command()
@click.option("--all",  "clear_all",   is_flag=True, help="Clear both caches")
@click.option("--summaries", is_flag=True, help="Clear summary cache only")
@click.option("--hashes",    is_flag=True, help="Clear file hash cache only")
def clear(clear_all: bool, summaries: bool, hashes: bool):
    """
    Clear cached data.

    Example:
        python cli.py clear --all
        python cli.py clear --summaries
    """
    if clear_all or summaries:
        clear_cache()
        console.print("[yellow]Summary cache cleared.[/yellow]")
    if clear_all or hashes:
        clear_hash_cache()
        console.print("[yellow]File hash cache cleared.[/yellow]")
    if not (clear_all or summaries or hashes):
        console.print("Specify --all, --summaries, or --hashes")


# ── Helper ────────────────────────────────────────────────────

def _load_graph_from_json(graph_path: Path):
    """
    Load a NetworkX graph from a Meridian JSON export file.

    Args:
        graph_path: Path to the graph_export.json file.

    Returns:
        nx.DiGraph reconstructed from the JSON.
    """
    import networkx as nx

    with open(graph_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    g = nx.DiGraph()
    for node in data.get("nodes", []):
        node_id = node.pop("id")
        g.add_node(node_id, **node)
    for edge in data.get("edges", []):
        source = edge.pop("source")
        target = edge.pop("target")
        g.add_edge(source, target, **edge)

    return g


# ── Entry point ───────────────────────────────────────────────

if __name__ == "__main__":
    cli()
