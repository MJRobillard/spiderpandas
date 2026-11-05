"""Markdown tables for docs/benchmarks.md from a bench_libraries.py CSV."""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

COLUMNS = [
    "spiderpandas",
    "igraph",
    "igraph per-anchor",
    "networkit",
    "scipy",
    "rustworkx",
    "networkx",
]


def main(path: str, digits: int = 3) -> None:
    df = pd.read_csv(path)
    builds = df[df.workload == "build"].set_index("library").query_s
    q = df[df.workload != "build"].copy()
    q["total"] = q.query_s + q.setup_s.fillna(0)
    libs = [c for c in COLUMNS if c in set(q.library)]
    print("Build seconds: " + ", ".join(f"{k} {v:.1f}" for k, v in builds.items()) + "\n")
    print("| workload | k | anchors | " + " | ".join(libs) + " | speedup vs fastest other |")
    print("|" + "---|" * (len(libs) + 4))
    order = {"reach": 0, "distance": 1, "count": 2, "subset": 3}
    q["o"] = q.workload.map(order)
    q["k"] = q.k.fillna(-1).astype(int)
    keys = q[["o", "workload", "k", "anchors"]].drop_duplicates().sort_values(["o", "k", "anchors"])
    for _, row in keys.iterrows():
        sel = q[(q.workload == row.workload) & (q.k == row.k) & (q.anchors == row.anchors)]
        by = sel.set_index("library")
        spd = by.loc["spiderpandas", "query_s"]
        others = by.drop("spiderpandas").total
        fastest = others.idxmin()
        cells = []
        for lib in libs:
            if lib not in by.index or np.isnan(by.loc[lib, "query_s"]):
                cells.append("n/a")
                continue
            r = by.loc[lib]
            cell = f"{r.query_s:.{digits}f}"
            if lib != "spiderpandas" and r.setup_s and not np.isnan(r.setup_s) and r.setup_s > 0.05:
                cell += f" (+{r.setup_s:.1f} setup)"
            cells.append(cell)
        k_cell = "all" if row.k < 0 else str(row.k)
        print(
            f"| {row.workload} | {k_cell} | {row.anchors} | "
            + " | ".join(cells)
            + f" | {others.min() / spd:.2f}x ({fastest}) |"
        )


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3)
