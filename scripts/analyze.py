#!/usr/bin/env python3
# Author: Hasan  Login: xhasanm00
# Project: GAL - Parallelization / Graph Isomorphism (FIT VUT)
"""Summarise bench.csv: median timings per pair, GPU/CPU ratio, and plots.

Usage: python3 scripts/analyze.py [bench.csv] [output_dir]
Needs: matplotlib (pip install matplotlib)
Writes: summary.csv, summary.md, time_vs_size.png, gpu_over_cpu.png, ratio_vs_size.png,
        speedup_vs_size.png
"""
import csv, math, pathlib, statistics as st, sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "bench.csv")
out = pathlib.Path(sys.argv[2] if len(sys.argv) > 2 else "results")
out.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE = "#2a6fb0", "#d9731a"

def family(pair):
    if pair.startswith("reg3"):
        return "reg3"
    return "".join(c for c in pair.split("_")[0] if c.isalpha() or c == "x").rstrip("x") \
        if not pair.startswith("grid") else "grid"

times = defaultdict(list)          # (pair, algo) -> [ms]
info, order, wrong = {}, [], 0
for r in csv.DictReader(open(src)):
    key = (r["pair"], r["algo"])
    times[key].append(float(r["time_ms"]))
    if r["pair"] not in info:
        info[r["pair"]] = (int(r["n"]), int(r["arcs"]), r["expected"])
        order.append(r["pair"])
    wrong += r["correct"] != "true"

rows = []
for p in order:
    n, arcs, expected = info[p]
    c, g = times[(p, "cpu")], times[(p, "gpu")]
    rows.append(dict(pair=p, family=family(p), n=n, arcs=arcs, expected=expected,
                     runs=len(c), cpu_ms=st.median(c), cpu_min=min(c), cpu_max=max(c),
                     gpu_ms=st.median(g), gpu_min=min(g), gpu_max=max(g),
                     ratio=st.median(g) / st.median(c),
                     speedup=st.median(c) / st.median(g)))

with open(out / "summary.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["pair", "family", "n", "arcs", "expected", "runs", "cpu_median_ms", "cpu_min_ms",
                "cpu_max_ms", "gpu_median_ms", "gpu_min_ms", "gpu_max_ms", "gpu_over_cpu"])
    for r in rows:
        w.writerow([r["pair"], r["family"], r["n"], r["arcs"], r["expected"], r["runs"],
                    f"{r['cpu_ms']:.4f}", f"{r['cpu_min']:.4f}", f"{r['cpu_max']:.4f}",
                    f"{r['gpu_ms']:.3f}", f"{r['gpu_min']:.3f}", f"{r['gpu_max']:.3f}",
                    f"{r['ratio']:.1f}"])

with open(out / "summary.md", "w") as f:
    f.write("| pair | n | expected | CPU median (ms) | GPU median (ms) | GPU / CPU |\n|---|---:|---|---:|---:|---:|\n")
    for r in sorted(rows, key=lambda r: (r["family"], r["n"], r["expected"])):
        f.write(f"| {r['pair']} | {r['n']} | {r['expected']} | {r['cpu_ms']:.3f} | {r['gpu_ms']:.1f} | {r['ratio']:.0f}x |\n")

# Plot 1: time vs size, both solvers (log-log)
fig, ax = plt.subplots(figsize=(6.4, 4.0))
for algo, colour, key in (("CPU", BLUE, "cpu_ms"), ("GPU", ORANGE, "gpu_ms")):
    ax.scatter([r["n"] for r in rows], [r[key] for r in rows], s=22, color=colour,
               alpha=0.8, label=algo, edgecolor="white", linewidth=0.4)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("vertices n"); ax.set_ylabel("median time per run (ms)")
ax.set_title("CPU and GPU solver time vs graph size", fontsize=10.5, loc="left")
ax.grid(True, which="both", alpha=0.25); ax.legend(frameon=False)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(out / "time_vs_size.png", dpi=200); plt.close(fig)

# Plot 2: GPU/CPU ratio per pair, sorted
srt = sorted(rows, key=lambda r: r["ratio"])
fig, ax = plt.subplots(figsize=(6.4, 6.2))
ax.barh([r["pair"] for r in srt], [r["ratio"] for r in srt],
        color=[ORANGE if r["expected"] == "isomorphic" else BLUE for r in srt])
ax.set_xscale("log"); ax.axvline(1, color="black", linewidth=0.8)
ax.set_xlabel("GPU time / CPU time (log scale, 1 = equal)")
ax.set_title("GPU / CPU time ratio per pair (1 = equal)", fontsize=10.5, loc="left")
ax.tick_params(axis="y", labelsize=7); ax.grid(True, axis="x", alpha=0.25)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=ORANGE, label="isomorphic pair"), Patch(color=BLUE, label="not isomorphic")],
          frameon=False, loc="lower right")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(out / "gpu_over_cpu.png", dpi=200); plt.close(fig)

# Plot 3: does the GPU/CPU gap shrink as graphs grow? (isomorphic pairs, families with >= 3 sizes)
fam = defaultdict(list)
for r in rows:
    if r["expected"] == "isomorphic":
        fam[r["family"]].append(r)
fig, ax = plt.subplots(figsize=(6.4, 3.8))
palette = ["#2a6fb0", "#d9731a", "#3a9d5d", "#8e5ea2", "#b5483a", "#6b6b6b"]
for colour, (name, rs) in zip(palette, sorted((k, v) for k, v in fam.items() if len(v) >= 3)):
    rs = sorted(rs, key=lambda r: r["n"])
    ax.plot([r["n"] for r in rs], [r["ratio"] for r in rs], marker="o", ms=4, color=colour, label=name)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("vertices n"); ax.set_ylabel("GPU time / CPU time")
ax.set_title("The GPU/CPU gap shrinks as the graphs grow (isomorphic pairs)", fontsize=10.5, loc="left")
ax.grid(True, which="both", alpha=0.25); ax.legend(frameon=False, fontsize=8, ncol=2)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
fig.tight_layout(); fig.savefig(out / "ratio_vs_size.png", dpi=200); plt.close(fig)

# Plot 4: GPU speedup over CPU vs size (1 = equal, above 1 = GPU faster)
fig, ax = plt.subplots(figsize=(6.4, 4.0))
for expected, colour in (("isomorphic", ORANGE), ("not isomorphic", BLUE)):
    rs = [r for r in rows if r["expected"] == expected]
    ax.scatter([r["n"] for r in rs], [r["speedup"] for r in rs], s=22, color=colour,
               alpha=0.8, label=f"{expected} pair", edgecolor="white", linewidth=0.4)
ax.axhline(1, color="black", linewidth=0.8, linestyle="--")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("vertices n"); ax.set_ylabel("GPU speedup (CPU/GPU; below 1 = GPU slower)")
ax.set_title("GPU speedup over CPU vs graph size", fontsize=10.5, loc="left")
ax.grid(True, which="both", alpha=0.25); ax.legend(frameon=False)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(out / "speedup_vs_size.png", dpi=200); plt.close(fig)

ratios = [r["ratio"] for r in rows]
gm = math.exp(st.mean(math.log(x) for x in ratios))
print(f"{len(rows)} pairs, {sum(r['runs'] for r in rows)} runs per solver, wrong answers: {wrong}")
print(f"GPU/CPU ratio: min {min(ratios):.0f}x, max {max(ratios):.0f}x, geometric mean {gm:.0f}x")
print(f"CPU range {min(r['cpu_ms'] for r in rows):.3f}-{max(r['cpu_ms'] for r in rows):.1f} ms, "
      f"GPU range {min(r['gpu_ms'] for r in rows):.2f}-{max(r['gpu_ms'] for r in rows):.0f} ms")
print(f"written to {out}/")
