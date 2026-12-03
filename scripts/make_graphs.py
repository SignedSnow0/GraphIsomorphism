#!/usr/bin/env python3
# Author: Hasan  Login: xhasanm00
# Project: GAL - Parallelization / Graph Isomorphism (FIT VUT)
"""Generate isomorphic / non-isomorphic graph pairs in the 'n m' + edge-list format.
Usage: python3 make_graphs.py [output_dir]      (needs: pip install networkx)
"""
import csv, pathlib, random, sys
import networkx as nx

out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "generated")
out.mkdir(parents=True, exist_ok=True)

def save(G, path):
    G = nx.convert_node_labels_to_integers(G, ordering="sorted")
    with open(path, "w") as f:
        f.write(f"{G.number_of_nodes()} {G.number_of_edges()}\n")
        f.writelines(f"{u} {v}\n" for u, v in G.edges())

def relabel(G, seed):
    G = nx.convert_node_labels_to_integers(G, ordering="sorted")
    nodes = sorted(G.nodes()); perm = nodes[:]
    random.Random(seed).shuffle(perm)
    return nx.relabel_nodes(G, dict(zip(nodes, perm)))

def different(G, seed):
    """Same degrees, different structure: swap edges until not isomorphic."""
    # Keep the search small: a handful of swaps is almost always enough, and
    # full isomorphism checks on very large graphs are expensive.
    for s in range(seed, seed + 5):
        H = G.copy(); nx.double_edge_swap(H, nswap=max(3, G.number_of_edges() // 20), max_tries=1000, seed=s)
        if not nx.is_isomorphic(G, H):
            return H
    return None

fams = []
for n in (20, 50, 100, 200, 500, 1000):
    fams.append((f"cycle{n}", nx.cycle_graph(n)))
for d in (4, 5, 6, 7, 8):
    fams.append((f"hypercube{d}", nx.hypercube_graph(d)))
for k in (5, 8, 12, 16, 20):
    fams.append((f"grid{k}x{k}", nx.grid_2d_graph(k, k)))
for n in (20, 40, 60, 100, 200):
    fams.append((f"reg3_{n}", nx.random_regular_graph(3, n, seed=n)))
    fams.append((f"gnp{n}", nx.gnp_random_graph(n, 0.2, seed=n)))
fams.append(("petersen", nx.petersen_graph()))
fams.append(("complete12", nx.complete_graph(12)))
for n in (60, 200):
    fams.append((f"tree{n}", nx.random_labeled_tree(n, seed=1)))

rows = []
for name, G in fams:
    save(G, out / f"{name}_iso_A.txt"); save(relabel(G, 7), out / f"{name}_iso_B.txt")
    rows.append([f"{name}_iso", "isomorphic"])
    # Non-isomorphic pairs are only generated for modest sizes: checking
# isomorphism on large regular/random graphs is expensive and can stall
# generation. Larger graphs are still benchmarked as isomorphic pairs.
    H = different(G, 1) if name.startswith(("reg", "gnp")) and G.number_of_nodes() <= 60 else None
    if H is not None:
        save(G, out / f"{name}_non_A.txt"); save(H, out / f"{name}_non_B.txt")
        rows.append([f"{name}_non", "not isomorphic"])
for n in (12, 30, 60, 120):  # classic 1-WL failure: one big cycle vs two cycles
    save(nx.cycle_graph(n), out / f"twocycles{n}_non_A.txt")
    save(nx.disjoint_union(nx.cycle_graph(n // 2), nx.cycle_graph(n // 2)), out / f"twocycles{n}_non_B.txt")
    rows.append([f"twocycles{n}_non", "not isomorphic"])

with open(out / "pairs.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["pair", "expected"]); w.writerows(rows)
print(f"{len(rows)} pairs written to {out}")