#!/usr/bin/env python3
"""Export a static PNG graph from data/stats.json.

Creates web/graph.png (overwrites if present).

Run: python3 scripts/export_png.py
"""
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx

HERE = Path(__file__).resolve().parent.parent
DATA = HERE / "data" / "stats.json"
OUT = HERE / "web" / "graph.png"
OUT.parent.mkdir(parents=True, exist_ok=True)

def load_stats(path):
    return json.loads(path.read_text())

def build_graph(stats):
    # MultiGraph to allow explicit + implicit edges separately
    G = nx.MultiGraph()
    for n in stats["nodes"]:
        G.add_node(n["id"], label=n.get("label",""), type=n.get("type",""))

    for l in stats["links"]:
        src = l["source"]
        tgt = l["target"]
        if l.get("explicit",0):
            G.add_edge(src, tgt, key="explicit", type="explicit", weight=max(1, l["explicit"]))
        if l.get("implicit",0):
            G.add_edge(src, tgt, key="implicit", type="implicit", weight=max(1, l["implicit"]))
    return G

def draw_graph(G, outpath):
    # Position nodes with spring layout
    pos = nx.spring_layout(G, seed=42, k=0.6)

    plt.figure(figsize=(14,10))
    ax = plt.gca()
    ax.set_facecolor('white')
    plt.axis('off')

    # Draw nodes: separate term vs section
    term_nodes = [n for n,d in G.nodes(data=True) if d.get('type')=='term']
    section_nodes = [n for n,d in G.nodes(data=True) if d.get('type')=='section']

    nx.draw_networkx_nodes(G, pos, nodelist=term_nodes, node_color='#1f77b4', node_size=600, alpha=0.9)
    nx.draw_networkx_nodes(G, pos, nodelist=section_nodes, node_color='#ff7f0e', node_size=900, alpha=0.9)

    labels = {n: d.get('label', n) for n,d in G.nodes(data=True)}
    nx.draw_networkx_labels(G, pos, labels, font_size=10)

    # Draw edges: explicit first (solid), implicit (dashed)
    explicit_edges = [(u,v,data) for u,v,key,data in G.edges(keys=True, data=True) if data.get('type')=='explicit']
    implicit_edges = [(u,v,data) for u,v,key,data in G.edges(keys=True, data=True) if data.get('type')=='implicit']

    # simplify: draw each list
    if explicit_edges:
        ex_u = [u for u,v,d in explicit_edges]
        ex_v = [v for u,v,d in explicit_edges]
        ex_w = [math.log(d.get('weight',1)+1)*2 for u,v,d in explicit_edges]
        nx.draw_networkx_edges(G, pos, edgelist=list(zip(ex_u,ex_v)), width=ex_w, edge_color='#2ca02c', style='solid', alpha=0.9)

    if implicit_edges:
        im_u = [u for u,v,d in implicit_edges]
        im_v = [v for u,v,d in implicit_edges]
        im_w = [math.log(d.get('weight',1)+1)*1.4 for u,v,d in implicit_edges]
        nx.draw_networkx_edges(G, pos, edgelist=list(zip(im_u,im_v)), width=im_w, edge_color='#7f7f7f', style='dashed', alpha=0.8)

    # Legend
    from matplotlib.lines import Line2D
    legend_elems = [Line2D([0],[0], color='#2ca02c', lw=3, label='explicit mentions (solid)'),
                    Line2D([0],[0], color='#7f7f7f', lw=2, linestyle='--', label='implicit mentions (dashed)'),
                    Line2D([0],[0], marker='o', color='w', label='term', markerfacecolor='#1f77b4', markersize=10),
                    Line2D([0],[0], marker='o', color='w', label='section', markerfacecolor='#ff7f0e', markersize=12)]
    ax.legend(handles=legend_elems, loc='upper left')

    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def main():
    stats = load_stats(DATA)
    G = build_graph(stats)
    draw_graph(G, OUT)
    print('Wrote', OUT)

if __name__ == '__main__':
    main()
