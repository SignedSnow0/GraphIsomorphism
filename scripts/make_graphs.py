#!/usr/bin/env python3
# Author: Hasan  Login: xhasanm00
# Project: GAL - Parallelization / Graph Isomorphism (FIT VUT)
"""Generate isomorphic / non-isomorphic graph pairs in the 'n m' + edge-list format.

Usage:
    python3 make_graphs.py [output_dir]

Every family (small benchmark and larger scaling graphs) is written to
'generated/' by default. Needs: pip install networkx.
"""
import argparse, csv, pathlib, random
import networkx as nx

ap = argparse.ArgumentParser(description=__doc__,
                             formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("output_dir", nargs="?", default="generated",
                help="output directory (default: generated)")
args = ap.parse_args()

out = pathlib.Path(args.output_dir)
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
    """Same degrees, different structure: swap edges until the structure changes.

    Exact isomorphism checks are affordable only for small graphs; above that a
    changed triangle count is used as a cheap non-isomorphism witness instead.
    """
    if G.number_of_nodes() <= 60:
        nswap, max_tries, attempts = max(3, G.number_of_edges() // 20), 1000, 5
        for s in range(seed, seed + attempts):
            H = G.copy()
            nx.double_edge_swap(H, nswap=nswap, max_tries=max_tries, seed=s)
            if not nx.is_isomorphic(G, H):
                return H
    else:
        t0 = sum(nx.triangles(G).values())
        nswap, max_tries, attempts = max(5, len(G) // 10), 10000, 200
        for s in range(seed, seed + attempts):
            H = G.copy()
            nx.double_edge_swap(H, nswap=nswap, max_tries=max_tries, seed=s)
            if sum(nx.triangles(H).values()) != t0:
                return H
    return None

def families():
    """(name, graph, with_non_isomorphic_pair) for every graph family."""
    fams = []
    # Each family ends with a 2x tier (twice the vertices of the previous maximum).
    for n in (20, 50, 100, 200, 500, 1000, 2000):
        fams.append((f"cycle{n}", nx.cycle_graph(n), False))
    for d in (4, 5, 6, 7, 8, 9, 10):
        fams.append((f"hypercube{d}", nx.hypercube_graph(d), False))
    for k in (5, 8, 12, 16, 20, 32, 45):
        fams.append((f"grid{k}x{k}", nx.grid_2d_graph(k, k), False))
    for n in (20, 40, 60, 100, 200, 400, 800):
        fams.append((f"reg3_{n}", nx.random_regular_graph(3, n, seed=n), True))
    for n in (20, 40, 60, 100, 200):
        fams.append((f"gnp{n}", nx.gnp_random_graph(n, 0.2, seed=n), n <= 60))
    # The second/sparser G(n,p) family needs distinct names at n=200 because
    # this file already contains the denser gnp200 graph above.
    for name, n, p in (("gnp200_p01", 200, 0.1), ("gnp500_p005", 500, 0.05),
                       ("gnp1000_p005", 1000, 0.05)):
        fams.append((name, nx.gnp_random_graph(n, p, seed=n), True))
    fams.append(("petersen", nx.petersen_graph(), False))
    for n in (12, 24):
        fams.append((f"complete{n}", nx.complete_graph(n), False))
    for n in (60, 200, 1000, 2000):
        fams.append((f"tree{n}", nx.random_labeled_tree(n, seed=1), False))
    return fams

rows = []
for name, G, with_non in families():
    save(G, out / f"{name}_iso_A.txt"); save(relabel(G, 7), out / f"{name}_iso_B.txt")
    rows.append([f"{name}_iso", "isomorphic"])
    H = different(G, 1) if with_non else None
    if H is not None:
        save(G, out / f"{name}_non_A.txt"); save(H, out / f"{name}_non_B.txt")
        rows.append([f"{name}_non", "not isomorphic"])

# classic 1-WL failure: one big cycle vs two cycles
for n in (12, 30, 60, 120, 200, 500, 1000):
    save(nx.cycle_graph(n), out / f"twocycles{n}_non_A.txt")
    save(nx.disjoint_union(nx.cycle_graph(n // 2), nx.cycle_graph(n // 2)), out / f"twocycles{n}_non_B.txt")
    rows.append([f"twocycles{n}_non", "not isomorphic"])

with open(out / "pairs.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["pair", "expected"]); w.writerows(rows)
print(f"{len(rows)} pairs written to {out}")
