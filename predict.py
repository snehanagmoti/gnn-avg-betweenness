"""
Rank the edges that could be added to a graph by how much they lower its average
betweenness, using the trained model and an exact check of its shortlist.

    python predict.py examples/ba_200.txt
    python predict.py my_graph.txt --top 20 --check
    python predict.py my_graph.graphml --models paper --out ranking.csv
    python predict.py big_graph.txt --exact          # exact method only, no model

Input: an edge list (one edge per line, "u v" or "u,v"; lines starting with # are skipped;
extra columns such as weights are ignored) or a .graphml / .gml / .gexf file.
The graph is treated as undirected and unweighted.  If it is not connected, the largest
connected component is used.

Steps: the saved models score every candidate edge, the best --shortlist edges get their
exact reduction, and the top --top of those are printed.  With --check the exact reduction
of every candidate is also computed, and the model's ranking is compared with the true one.
With --exact the model is skipped and every candidate is ranked by its exact reduction.
"""
import argparse
import os
import sys
import time

import networkx as nx
import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "v3"))
from common import (EDGE_FEATS, affected_set_clues, eval_one, histogram_clues,  # noqa: E402
                    missing_edges_of)
from evaluate import models  # noqa: E402
from src.fastgain import exact_gains_fast, scale_factor  # noqa: E402
from src.features import distance_matrix, edge_features  # noqa: E402
from train import model_inputs, predict  # noqa: E402


def read_graph(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".graphml":
        G = nx.read_graphml(path)
    elif ext == ".gml":
        G = nx.read_gml(path)
    elif ext == ".gexf":
        G = nx.read_gexf(path)
    else:
        G = nx.Graph()
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith(("#", "%")):
                    continue
                parts = line.replace(",", " ").split()
                if len(parts) >= 2:
                    G.add_edge(parts[0], parts[1])
    G = nx.Graph(G)                                  # drops direction and parallel edges
    G.remove_edges_from(list(nx.selfloop_edges(G)))
    return G


def prepare(G):
    """Keep the largest connected component and number the nodes 0..n-1."""
    if G.number_of_nodes() == 0:
        sys.exit("the graph has no edges")
    if not nx.is_connected(G):
        parts = sorted(nx.connected_components(G), key=len, reverse=True)
        print(f"note: the graph has {len(parts)} components; using the largest one "
              f"({len(parts[0])} of {G.number_of_nodes()} nodes)")
        G = G.subgraph(parts[0]).copy()
    labels = list(G.nodes())
    G = nx.convert_node_labels_to_integers(G, ordering="default")
    return G, labels


def exact_only(a, E, Di, c, avg_b, labels, t0):
    gain = exact_gains_fast(Di, E)
    order = np.argsort(-gain, kind="stable")
    print(f"exact reduction of every candidate in {time.time() - t0:.2f} s\n")
    print(f"{'rank':>4}  {'edge':<24} {'hops saved':>10}  {'reduction':>12}  {'new avg. betweenness':>20}")
    for i, e in enumerate(order[:a.top], 1):
        u, v = E[e]
        print(f"{i:>4}  {str(labels[u]) + ' - ' + str(labels[v]):<24} {gain[e]:>10.0f}  {gain[e] * c:>12.3e}"
              f"  {avg_b - gain[e] * c:>20.6f}")
    if a.out:
        with open(a.out, "w") as f:
            f.write("rank,u,v,hops_saved,reduction\n")
            for r, e in enumerate(order, 1):
                u, v = E[e]
                f.write(f"{r},{labels[u]},{labels[v]},{gain[e]:.0f},{gain[e] * c:.6e}\n")
        print(f"\nsaved {len(order)} rows to {a.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("graph", help="edge list file, or .graphml / .gml / .gexf")
    ap.add_argument("--top", type=int, default=10, help="how many edges to print (default 10)")
    ap.add_argument("--shortlist", type=int, default=100, help="edges checked exactly (default 100)")
    ap.add_argument("--models", choices=["ba", "paper"], default="ba",
                    help="ba: trained on BA graphs (default); paper: trained on BA, ER, trees and paths")
    ap.add_argument("--check", action="store_true",
                    help="also compute every candidate exactly and report how good the ranking was")
    ap.add_argument("--exact", action="store_true",
                    help="skip the model and rank every candidate by its exact reduction")
    ap.add_argument("--out", help="save the ranked shortlist (or every edge with --check) as CSV")
    a = ap.parse_args()

    t0 = time.time()
    G, labels = prepare(read_graph(a.graph))
    n, m = G.number_of_nodes(), G.number_of_edges()
    if n < 4:
        sys.exit("the graph needs at least 4 nodes")
    if n > 3000:
        print(f"note: {n} nodes; the distance matrix alone needs about {8 * n * n / 1e9:.1f} GB")

    D = distance_matrix(G)
    Di = D.astype(np.int64)
    E = missing_edges_of(G)
    if len(E) == 0:
        sys.exit("the graph is complete; there is no edge to add")
    c = scale_factor(n)
    avg_b = c * (np.triu(D, 1).sum() - n * (n - 1) / 2)      # sum over pairs of (d - 1)
    print(f"graph: {n} nodes, {m} edges, {len(E):,} candidate edges, "
          f"average betweenness {avg_b:.6f}")

    if a.exact:
        exact_only(a, E, Di, c, avg_b, labels, t0)
        return

    # inputs and model scores
    clues = np.concatenate([edge_features(G, E, EDGE_FEATS, D=D), affected_set_clues(Di, E),
                            histogram_clues(Di, E)], 1).astype(np.float32)
    t = model_inputs(G, E, clues)
    nets = models(f"final_{a.models}")
    score = np.mean([predict(net, t) for net in nets], axis=0)
    t1 = time.time()

    # exact check of the shortlist
    K = min(a.shortlist, len(E))
    short = np.argsort(-score, kind="stable")[:K]
    gain = exact_gains_fast(Di, E[short])
    order = short[np.argsort(-gain, kind="stable")]
    gain_of = dict(zip(short.tolist(), gain.tolist()))
    t2 = time.time()

    print(f"scored with {len(nets)} saved model(s) in {t1 - t0:.2f} s; "
          f"exact check of the top {K} in {t2 - t1:.3f} s\n")
    print(f"{'rank':>4}  {'edge':<24} {'hops saved':>10}  {'reduction':>12}  {'new avg. betweenness':>20}")
    for i, e in enumerate(order[:a.top], 1):
        u, v = E[e]
        g = gain_of[int(e)]
        print(f"{i:>4}  {str(labels[u]) + ' - ' + str(labels[v]):<24} {g:>10.0f}  {g * c:>12.3e}  {avg_b - g * c:>20.6f}")

    rows = [(int(e), gain_of[int(e)]) for e in order]
    if a.check:
        all_gain = exact_gains_fast(Di, E)
        red = all_gain * c
        res = eval_one(score, red)
        best = int(np.argmax(all_gain))
        pos = int(np.nonzero(np.argsort(-score, kind="stable") == best)[0][0]) + 1
        print(f"\ncheck against the exact reduction of all {len(E):,} candidates ({time.time() - t2:.2f} s):")
        print(f"  model alone           mAP@10 {res['map10']:.3f}   mAP@50 {res['map50']:.3f}   "
              f"NDCG@10 {res['ndcg10']:.3f}")
        print(f"  with the exact check  mAP@10 {res['ex100_map10']:.3f}   mAP@50 {res['ex100_map50']:.3f}"
              f"   (shortlist of 100)")
        print(f"  true top 10 inside the model's top 100: {res['rec10@100'] * 100:.0f}%")
        print(f"  the true best edge is at position {pos} of the model's ranking")
        rows = [(int(e), float(all_gain[e])) for e in np.argsort(-score, kind="stable")]

    if a.out:
        with open(a.out, "w") as f:
            f.write("model_rank,u,v,model_score,hops_saved,reduction\n")
            rank = {e: r for r, e in enumerate(np.argsort(-score, kind="stable").tolist(), 1)}
            for e, g in rows:
                u, v = E[e]
                f.write(f"{rank[e]},{labels[u]},{labels[v]},{score[e]:.4f},{g:.0f},{g * c:.6e}\n")
        print(f"\nsaved {len(rows)} rows to {a.out}")


if __name__ == "__main__":
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    main()
