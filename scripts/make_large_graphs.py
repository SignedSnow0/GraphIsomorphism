#!/usr/bin/env python3
# Author: Hasan  Login: xhasanm00
# Project: GAL - Parallelization / Graph Isomorphism (FIT VUT)
"""Generate LARGER isomorphic / non-isomorphic pairs (scaling experiment).
Usage: python3 make_large_graphs.py [output_dir]      (needs: pip install networkx)
Same file format and pairs.csv as make_graphs.py, so the bench mode works unchanged:
    cargo run --release -- bench generated_large 3 > bench_large.csv
"""
import csv, pathlib, random, sys
import networkx as nx

out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "generated_large")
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
    """Same degrees, different structure (degree-preserving swaps; only checked cheaply
    via a degree-invariant: the number of triangles must change)."""
    t0 = sum(nx.triangles(G).values())
    for s in range(seed, seed + 200):
        H = G.copy(); nx.double_edge_swap(H, nswap=max(5, len(G) // 10), max_tries=10000, seed=s)
        if sum(nx.triangles(H).values()) != t0:      # different triangle count => not isomorphic
            return H
    return None

fams = []
for n in (500, 1000):
    fams.append((f"cycle{n}", nx.cycle_graph(n), False))
for d in (7, 8, 9):
    fams.append((f"hypercube{d}", nx.hypercube_graph(d), False))
for k in (20, 32):
    fams.append((f"grid{k}x{k}", nx.grid_2d_graph(k, k), False))
for n in (100, 200, 400):
    fams.append((f"reg3_{n}", nx.random_regular_graph(3, n, seed=n), True))
for n, p in ((200, 0.1), (500, 0.05)):
    fams.append((f"gnp{n}", nx.gnp_random_graph(n, p, seed=n), True))
fams.append(("tree1000", nx.random_labeled_tree(1000, seed=1), False))

rows = []
for name, G, with_non in fams:
    save(G, out / f"{name}_iso_A.txt"); save(relabel(G, 7), out / f"{name}_iso_B.txt")
    rows.append([f"{name}_iso", "isomorphic"])
    H = different(G, 1) if with_non else None
    if H is not None:
        save(G, out / f"{name}_non_A.txt"); save(H, out / f"{name}_non_B.txt")
        rows.append([f"{name}_non", "not isomorphic"])
for n in (200, 500):  # one big cycle vs two half-size cycles
    save(nx.cycle_graph(n), out / f"twocycles{n}_non_A.txt")
    save(nx.disjoint_union(nx.cycle_graph(n // 2), nx.cycle_graph(n // 2)), out / f"twocycles{n}_non_B.txt")
    rows.append([f"twocycles{n}_non", "not isomorphic"])

with open(out / "pairs.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["pair", "expected"]); w.writerows(rows)
print(f"{len(rows)} pairs written to {out}")
