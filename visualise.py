# ============================================================
# meridian/src/graph/visualise.py
#
# Graph Visualisation
#
# Renders the Meridian knowledge graph as a visual diagram.
# Two output modes:
#
#   1. PNG image  — static diagram saved to disk using matplotlib
#   2. HTML file  — interactive diagram using pyvis (open in browser,
#                   drag nodes, zoom, click for details)
#
# Both modes colour-code nodes by type:
#   Purple  = function
#   Teal    = class
#   Gray    = module
#
# The HTML mode is recommended for large codebases — it is
# interactive and handles hundreds of nodes cleanly.
# ============================================================

import sys
from pathlib import Path
from typing import Optional

import networkx as nx

sys.path.insert(0, str(Path(__file__).parent.parent))

from graph.builder import NODE_FUNCTION, NODE_CLASS, NODE_MODULE


# ── Colour map ────────────────────────────────────────────────

NODE_COLOURS = {
    NODE_FUNCTION: "#7F77DD",   # purple
    NODE_CLASS:    "#1D9E75",   # teal
    NODE_MODULE:   "#888780",   # gray
}

NODE_SIZES = {
    NODE_FUNCTION: 800,
    NODE_CLASS:    1200,
    NODE_MODULE:   500,
}


# ── PNG export (matplotlib) ───────────────────────────────────

def export_graph_png(
    graph: nx.DiGraph,
    output_path: Path,
    max_nodes: int = 80,
    figsize: tuple = (18, 12),
) -> Path:
    """
    Render the knowledge graph as a static PNG image.

    Uses matplotlib + networkx's built-in spring layout. Best suited
    for small to medium codebases (up to ~80 nodes). For larger
    codebases use export_graph_html() instead.

    Args:
        graph:       The Meridian knowledge graph.
        output_path: Where to save the PNG file.
        max_nodes:   Cap on nodes to render (largest by degree first).
                     Prevents unreadable diagrams on large codebases.
        figsize:     Matplotlib figure size in inches (width, height).

    Returns:
        Path to the saved PNG file.

    Raises:
        ImportError: If matplotlib is not installed.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")           # Non-interactive backend — no GUI needed
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError(
            "matplotlib is required for PNG export.\n"
            "Install it with:  pip install matplotlib"
        )

    # If the graph is large, keep only the most-connected nodes
    if graph.number_of_nodes() > max_nodes:
        top_nodes = sorted(
            graph.nodes(),
            key=lambda n: graph.degree(n),
            reverse=True
        )[:max_nodes]
        subgraph = graph.subgraph(top_nodes)
    else:
        subgraph = graph

    # Assign colours and sizes based on node type
    node_colours = [
        NODE_COLOURS.get(subgraph.nodes[n].get("type"), "#D3D1C7")
        for n in subgraph.nodes()
    ]
    node_sizes = [
        NODE_SIZES.get(subgraph.nodes[n].get("type"), 600)
        for n in subgraph.nodes()
    ]

    # Use spring layout — balances node spacing well for code graphs
    pos = nx.spring_layout(subgraph, k=2.5, seed=42)

    fig, ax = plt.subplots(figsize=figsize)
    ax.set_facecolor("#FAFAF8")
    fig.patch.set_facecolor("#FAFAF8")

    nx.draw_networkx(
        subgraph,
        pos=pos,
        ax=ax,
        node_color=node_colours,
        node_size=node_sizes,
        font_size=7,
        font_color="#2C2C2A",
        font_weight="normal",
        edge_color="#D3D1C7",
        arrows=True,
        arrowsize=10,
        width=0.6,
        with_labels=True,
    )

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#7F77DD", label=f"Function ({sum(1 for n in subgraph.nodes() if subgraph.nodes[n].get('type') == NODE_FUNCTION)})"),
        Patch(facecolor="#1D9E75", label=f"Class ({sum(1 for n in subgraph.nodes() if subgraph.nodes[n].get('type') == NODE_CLASS)})"),
        Patch(facecolor="#888780", label=f"Module ({sum(1 for n in subgraph.nodes() if subgraph.nodes[n].get('type') == NODE_MODULE)})"),
    ]
    ax.legend(handles=legend_elements, loc="upper left", framealpha=0.9)
    ax.set_title(f"Meridian knowledge graph — {subgraph.number_of_nodes()} nodes, {subgraph.number_of_edges()} edges", pad=16)
    ax.axis("off")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    return output_path


# ── HTML export (pyvis interactive) ──────────────────────────

def export_graph_html(
    graph: nx.DiGraph,
    output_path: Path,
    max_nodes: int = 300,
) -> Path:
    """
    Render the knowledge graph as an interactive HTML file.

    Uses pyvis to produce a self-contained HTML file you can open
    in any browser. Features include:
      - Drag nodes to rearrange
      - Scroll to zoom
      - Hover nodes to see summary, module, and complexity
      - Click nodes to highlight their connections

    Recommended for large codebases where the PNG diagram becomes
    too dense to read.

    Args:
        graph:       The Meridian knowledge graph.
        output_path: Where to save the HTML file.
        max_nodes:   Cap on nodes to include. Largest by degree first.

    Returns:
        Path to the saved HTML file.

    Raises:
        ImportError: If pyvis is not installed.
    """
    try:
        from pyvis.network import Network
    except ImportError:
        raise ImportError(
            "pyvis is required for interactive HTML export.\n"
            "Install it with:  pip install pyvis"
        )

    # Trim to most-connected nodes if graph is very large
    if graph.number_of_nodes() > max_nodes:
        top_nodes = sorted(
            graph.nodes(),
            key=lambda n: graph.degree(n),
            reverse=True
        )[:max_nodes]
        subgraph = graph.subgraph(top_nodes)
    else:
        subgraph = graph

    net = Network(
        height="800px",
        width="100%",
        bgcolor="#FAFAF8",
        font_color="#2C2C2A",
        directed=True,
    )
    net.barnes_hut(gravity=-8000, spring_length=120)

    # Add nodes with colour, size, and tooltip showing the summary
    for node_id, data in subgraph.nodes(data=True):
        node_type = data.get("type", "node")
        colour    = NODE_COLOURS.get(node_type, "#D3D1C7")
        size      = {NODE_FUNCTION: 16, NODE_CLASS: 22, NODE_MODULE: 10}.get(node_type, 14)

        # Build tooltip text shown on hover
        tooltip_lines = [f"<b>{data.get('name', node_id)}</b>"]
        if data.get("summary"):
            tooltip_lines.append(f"<i>{data['summary']}</i>")
        if data.get("module"):
            tooltip_lines.append(f"Module: {data['module']}")
        if data.get("complexity") is not None:
            tooltip_lines.append(f"Complexity: {data['complexity']}")
        if data.get("filepath"):
            tooltip_lines.append(f"File: {Path(data['filepath']).name}")

        net.add_node(
            str(node_id),
            label=data.get("name", str(node_id)),
            color=colour,
            size=size,
            title="<br>".join(tooltip_lines),
        )

    # Add edges
    for source, target, data in subgraph.edges(data=True):
        edge_type = data.get("type", "")
        net.add_edge(
            str(source),
            str(target),
            title=edge_type,
            color="#B4B2A9",
            arrows="to",
            width=0.8,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    net.save_graph(str(output_path))
    return output_path
