"""Summarize bench_memory_graph.py CSVs: geometric-mean ratios against each baseline."""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd


def gmean(x: pd.Series) -> float:
    return float(np.exp(np.log(x).mean()))


def main(paths: list[str]) -> None:
    for path in paths:
        df = pd.read_csv(path)
        q = df[df.workload.isna() | (df.workload != "update")].copy() if "workload" in df else df
        key = ["direction", "anchors", "candidates", "k"]
        wide = q.pivot_table(index=key, columns="route", values="query_s", aggfunc="first")
        hand = [c for c in wide.columns if c.startswith("hand h=")]
        hand_p = [c for c in wide.columns if c.startswith("hand prepared h=")]
        wide["hand best"] = wide[hand].min(axis=1)
        wide["hand prepared best"] = wide[hand_p].min(axis=1)
        print(f"\n== {path}: {len(wide)} configurations")
        sem = wide.index.get_level_values("anchors").str.startswith("hazards")
        for name, sub in (("all", wide), ("semantic anchors", wide[sem]), ("sampled", wide[~sem])):
            r = {
                "spiderpandas / hand best": sub["spiderpandas"] / sub["hand best"],
                "spiderpandas / hand h=0": sub["spiderpandas"] / sub["hand h=0"],
                "prepared / hand prepared": sub["spiderpandas prepared"]
                / sub["hand prepared best"],
                "igraph / spiderpandas": sub["igraph per-candidate"] / sub["spiderpandas"],
                "scipy / spiderpandas": sub["scipy dijkstra, depth-limited"] / sub["spiderpandas"],
            }
            print(f"  [{name}, {len(sub)}]")
            for label, s in r.items():
                s = s.dropna()
                if len(s):
                    print(
                        f"    {label}: geomean {gmean(s):.2f}x "
                        f"(min {s.min():.2f}, max {s.max():.2f}, n={len(s)})"
                    )
        plan = wide["spiderpandas"] / wide["hand best"]
        print(
            f"  planner time over best hand split: median {plan.median():.2f}, max {plan.max():.2f}"
        )
        slow = q[q.route == "igraph per-candidate"]
        print(f"  igraph per-candidate timed out in {slow.query_s.isna().sum()} of {len(slow)}")
        exposed = q[q.route == "spiderpandas"][key + ["exposed", "n_candidates"]]
        exposed = exposed.assign(share=exposed.exposed / exposed.n_candidates)
        print("  share of candidates exposed, by k (semantic anchors):")
        print(
            exposed[exposed.anchors.str.startswith("hazards")]
            .groupby(["candidates", "k"])
            .share.first()
            .unstack()
            .round(3)
            .to_string()
        )


if __name__ == "__main__":
    main(sys.argv[1:])
