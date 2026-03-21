"""Visualize a KG snapshot JSON file as a graph image.

Usage:
    python tools/visualize_kg.py data/kg_snapshots/expC_KG-ADAPT_scene69_task1_prepare_breakfast_kg.json
    python tools/visualize_kg.py data/kg_snapshots/expC_KG-ADAPT_scene69_task1_prepare_breakfast_kg.json \
        data/kg_snapshots/expC_KG-ADAPT_scene69_task2_movie_and_snack_night_kg.json
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx


# ── colour scheme ────────────────────────────────────────────────────────────
_COLOUR = {
    "room":       "#4A90D9",   # blue
    "receptacle": "#7ED321",   # green
    "object":     "#F5A623",   # orange
}
_EDGE_FRESH   = "#2ECC71"   # green  — w >= 0.95
_EDGE_GOOD    = "#F39C12"   # amber  — 0.80 <= w < 0.95
_EDGE_STALE   = "#E74C3C"   # red    — w < 0.80
_EDGE_STRUCT  = "#95A5A6"   # grey   — structural (receptacle/room src)


def _edge_colour(weight: float, is_structural: bool) -> str:
    if is_structural:
        return _EDGE_STRUCT
    if weight >= 0.95:
        return _EDGE_FRESH
    if weight >= 0.80:
        return _EDGE_GOOD
    return _EDGE_STALE


def load_kg(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def build_nx(data: dict) -> nx.DiGraph:
    G = nx.DiGraph()
    structural_ids = set()
    for n in data["nodes"]:
        subtype = n["attributes"].get("subtype", "object")
        G.add_node(n["id"],
                   label=n["attributes"].get("category", n["id"]),
                   subtype=subtype,
                   certainty=n.get("certainty", 1.0))
        if subtype in ("room", "receptacle"):
            structural_ids.add(n["id"])

    for e in data["edges"]:
        is_struct = e["src"] in structural_ids
        G.add_edge(e["src"], e["dst"],
                   relation=e["relation"],
                   weight=e["weight"],
                   last_obs=e["last_observed_task"],
                   is_structural=is_struct,
                   colour=_edge_colour(e["weight"], is_struct))
    return G, structural_ids


def draw_kg(data: dict, ax: plt.Axes, title: str) -> None:
    G, structural_ids = build_nx(data)

    # Layout: hierarchical — rooms at top, receptacles middle, objects bottom
    # Use spring layout seeded for reproducibility
    pos = nx.spring_layout(G, seed=42, k=2.5)

    node_colours = [_COLOUR.get(G.nodes[n].get("subtype", "object"), "#BDC3C7") for n in G.nodes]
    node_sizes   = [
        800 if G.nodes[n].get("subtype") == "room" else
        500 if G.nodes[n].get("subtype") == "receptacle" else 300
        for n in G.nodes
    ]
    labels = {n: G.nodes[n].get("label", n) for n in G.nodes}
    edge_colours = [G.edges[e]["colour"] for e in G.edges]
    edge_widths  = [2.0 if G.edges[e]["is_structural"] else
                    1.5 if G.edges[e]["weight"] >= 0.95 else 1.0
                    for e in G.edges]

    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colours,
                           node_size=node_sizes, alpha=0.9)
    nx.draw_networkx_labels(G, pos, labels=labels, ax=ax,
                            font_size=6, font_weight="bold")
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color=edge_colours,
                           width=edge_widths, arrows=True,
                           arrowsize=10, alpha=0.7,
                           connectionstyle="arc3,rad=0.1")

    # Edge weight labels (only for placement edges)
    edge_labels = {
        (u, v): f"{d['weight']:.2f}"
        for u, v, d in G.edges(data=True)
        if not d["is_structural"] and d["weight"] < 0.99
    }
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, ax=ax,
                                 font_size=5, label_pos=0.3)

    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    n_decayed = sum(1 for _, _, d in G.edges(data=True)
                    if not d["is_structural"] and d["weight"] < 0.99)
    ax.set_title(
        f"{title}\n"
        f"task={data['current_task']}  nodes={n_nodes}  edges={n_edges}  "
        f"decayed={n_decayed}",
        fontsize=9, pad=8,
    )
    ax.axis("off")


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize KG snapshot(s)")
    parser.add_argument("snapshots", nargs="+", help="Path(s) to KG JSON file(s)")
    parser.add_argument("-o", "--output", default=None,
                        help="Output PNG path (default: <first_snapshot>.png)")
    args = parser.parse_args()

    n = len(args.snapshots)
    fig, axes = plt.subplots(1, n, figsize=(10 * n, 10))
    if n == 1:
        axes = [axes]

    for ax, path in zip(axes, args.snapshots):
        data = load_kg(path)
        title = Path(path).stem.replace("_kg", "").replace("_", " ")
        draw_kg(data, ax, title)

    # Legend
    legend_handles = [
        mpatches.Patch(color=_COLOUR["room"],       label="Room"),
        mpatches.Patch(color=_COLOUR["receptacle"], label="Receptacle"),
        mpatches.Patch(color=_COLOUR["object"],     label="Object"),
        mpatches.Patch(color=_EDGE_STRUCT,  label="Structural edge (no decay)"),
        mpatches.Patch(color=_EDGE_FRESH,   label="Fresh placement (w≥0.95)"),
        mpatches.Patch(color=_EDGE_GOOD,    label="Slightly stale (0.80≤w<0.95)"),
        mpatches.Patch(color=_EDGE_STALE,   label="Stale (w<0.80)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=4,
               fontsize=8, framealpha=0.9)
    fig.tight_layout(rect=[0, 0.05, 1, 1])

    out = args.output or (Path(args.snapshots[0]).stem + "_vis.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
