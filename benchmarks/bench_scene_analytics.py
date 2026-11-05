"""Offline scene-graph analytics: does searching from the anchors pay on real scene graphs?

The workload is dataset-level feature engineering: for **every object in a
corpus of scene graphs**, how many relations away is the nearest object of a
given class (reach within k, and hop distance)? The corpus is the union of all
scenes, one disjoint graph, so one query answers every scene at once.

Data is Visual Genome's ``relationships.json`` (public, 108k scene graphs). It
is 2D, not embodied, but it is the largest public corpus of scene graphs and
the only open one big enough to test at dataset scale; ReplicaSSG has 3,065
objects and 581 relations in total, and 3DSSG needs a signed terms-of-use form.

Download::

    mkdir -p data/scene/vg && cd data/scene/vg
    curl -LO https://homes.cs.washington.edu/~ranjay/visualgenome/data/dataset/relationships.json.zip
    python3 -c "import zipfile; zipfile.ZipFile('relationships.json.zip').extractall()"

Usage::

    uv run --extra fast --group bench python benchmarks/bench_scene_analytics.py \\
        data/scene/vg/relationships.json --csv benchmarks/results/scene_analytics.csv

Anchors are every object carrying one class label, chosen so that the class
holds about 0.01%, 0.1%, 1% and 10% of all objects.

The verdict rule is fixed here, before any run. Let the speedup be the fastest
competitor's query time over spiderpandas', every node, within 3 hops:

* PROVED if the speedup is at least 3 at three or more of the four anchor sets;
* DISPROVED if it is below 1.5 at two or more;
* otherwise INCONCLUSIVE.

Competitors are igraph, scipy, rustworkx and NetworkX, each on the union
graph through its fastest route, with every answer checked against
spiderpandas'. Timings are single-threaded warm bests; setup such as igraph's
super-source is reported separately and, in the verdict, added to the
competitor's time as well as left out, so both readings are shown.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import spiderpandas as spd
from bench_libraries import (
    Libraries,
    add_libraries_argument,
    best_of,
    best_of_query,
    layers_to_distance,
    selected_libraries,
    timed,
)

TARGET_PREVALENCE = (0.0001, 0.001, 0.01, 0.1)


def label_of(obj: dict[str, Any]) -> str:
    name = obj.get("name") or (obj.get("names") or ["?"])[0]
    return str(name).strip().lower()


def load_corpus(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Return src, dst (dense node numbers), each node's label code, and the labels.

    Parsing 740 MB of JSON takes minutes and several GB, so the result is
    cached next to the source.
    """
    cache = path.with_suffix(".npz")
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        return z["src"], z["dst"], z["label_code"], z["labels"].tolist()

    with open(path) as f:
        images = json.load(f)
    object_ids: list[int] = []
    object_labels: list[str] = []
    pairs: list[tuple[int, int]] = []
    for image in images:
        for rel in image["relationships"]:
            for end in ("subject", "object"):
                object_ids.append(rel[end]["object_id"])
                object_labels.append(label_of(rel[end]))
            pairs.append((rel["subject"]["object_id"], rel["object"]["object_id"]))
    del images

    ids = np.asarray(object_ids, dtype=np.int64)
    unique, first = np.unique(ids, return_index=True)
    labels, label_code_all = np.unique(np.asarray(object_labels), return_inverse=True)
    label_code = label_code_all[first].astype(np.int32)
    raw = np.asarray(pairs, dtype=np.int64)
    src = np.searchsorted(unique, raw[:, 0])
    dst = np.searchsorted(unique, raw[:, 1])
    np.savez(cache, src=src, dst=dst, label_code=label_code, labels=labels)
    return src, dst, label_code, labels.tolist()


def choose_class(label_code: np.ndarray, n_labels: int, target: float) -> int:
    """The class whose share of all nodes is nearest `target` on a log scale."""
    share = np.bincount(label_code, minlength=n_labels) / len(label_code)
    present = np.flatnonzero(share > 0)
    return int(present[np.argmin(np.abs(np.log(share[present] / target)))])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--networkx-max-anchors", type=int, default=2_000)
    add_libraries_argument(parser)
    args = parser.parse_args()
    use = selected_libraries(args)
    if "numba" not in spd.available_engines():
        parser.error("the numba engine is required: uv sync --extra fast")

    src, dst, label_code, labels = load_corpus(args.corpus)
    n = len(label_code)
    edges = pd.DataFrame({"src": src, "dst": dst})
    g, spd_build = timed(lambda: spd.Graph.from_pandas(edges, pd.DataFrame({"id": np.arange(n)})))
    libs = Libraries(src, dst, n, networkx_max_edges=10**9, libraries=use)
    n_components = spd_components(g)
    print(
        f"{args.corpus.name}: {n:,} objects, {len(src):,} relations, "
        f"{n_components:,} scenes (weak components), mean degree {len(src) / n:.2f}"
    )
    print(
        "build: "
        + ", ".join(f"{k} {v:.2f}s" for k, v in {"spiderpandas": spd_build, **libs.build}.items())
    )
    g.has_within(np.zeros(n, dtype=bool), 1, engine="numba")  # compile outside the timers

    rows: list[dict[str, Any]] = []
    in_degree = np.bincount(dst, minlength=n)
    for target in TARGET_PREVALENCE:
        cls = choose_class(label_code, len(labels), target)
        anchors = label_code == cls
        edge_share = in_degree[anchors].sum() / len(src)
        scene = f"{labels[cls]!r} {anchors.mean():.3%} of objects, {edge_share:.2%} of edges"
        nx_ok = libs.nxr is not None and anchors.sum() <= args.networkx_max_anchors
        print(f"\nanchors {scene}")

        def record(workload: str, k: Any, lib: str, query_s: float, setup_s: float = 0.0) -> None:
            rows.append(
                {
                    "anchors": labels[cls],
                    "prevalence": float(anchors.mean()),
                    "workload": workload,
                    "k": k,
                    "library": lib,
                    "query_s": query_s,
                    "setup_s": setup_s,
                }
            )

        for k in (1, 2, 3):
            truth, t = best_of(lambda: g.has_within(anchors, k).to_numpy(), args.repeat)
            record("reach", k, "spiderpandas", t)
            if libs.ig is not None:
                within, q, setup = best_of_query(lambda: libs.igraph_reach(anchors, k), args.repeat)
                assert np.array_equal(within, truth)
                record("reach", k, "igraph", q, setup)
            if libs.sp is not None:
                dist, t = best_of(lambda: libs.scipy_distance(anchors, limit=k), args.repeat)
                assert np.array_equal(dist >= 0, truth)
                record("reach", k, "scipy", t)
            if libs.rxr is not None:
                layers, t = best_of(lambda: libs.rustworkx_layers(anchors), args.repeat)
                reached = layers_to_distance(layers, n)
                assert np.array_equal((reached >= 0) & (reached <= k), truth)
                record("reach", k, "rustworkx", t)
            if nx_ok:
                layers, t = best_of(lambda: libs.networkx_layers(anchors, k), args.repeat)
                assert np.array_equal(layers_to_distance(layers, n) >= 0, truth)
                record("reach", k, "networkx", t)

        distance = g.distance_to(anchors).fillna(-1).to_numpy(dtype=np.int64)
        _, t = best_of(lambda: g.distance_to(anchors), args.repeat)
        record("distance", None, "spiderpandas", t)
        if libs.ig is not None:
            dist, q, setup = best_of_query(lambda: libs.igraph_distance(anchors), args.repeat)
            assert np.array_equal(dist, distance)
            record("distance", None, "igraph", q, setup)
        if libs.sp is not None:
            dist, t = best_of(lambda: libs.scipy_distance(anchors), args.repeat)
            assert np.array_equal(dist, distance)
            record("distance", None, "scipy", t)
        if libs.rxr is not None:
            layers, t = best_of(lambda: libs.rustworkx_layers(anchors), args.repeat)
            assert np.array_equal(layers_to_distance(layers, n), distance)
            record("distance", None, "rustworkx", t)
        if nx_ok:
            layers, t = best_of(lambda: libs.networkx_layers(anchors, None), args.repeat)
            assert np.array_equal(layers_to_distance(layers, n), distance)
            record("distance", None, "networkx", t)
        print("  all libraries agree", flush=True)

    table = pd.DataFrame(rows)
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.csv, index=False)

    table["total_s"] = table["query_s"] + table["setup_s"]
    queries = table.pivot_table(
        index=["prevalence", "workload", "k"],
        columns="library",
        values="query_s",
        aggfunc="first",
        dropna=False,
    )
    with pd.option_context("display.width", 250, "display.float_format", "{:.4f}".format):
        print("\nquery seconds, setup excluded")
        print(queries.to_string())

    verdict(table)


def spd_components(g: spd.Graph) -> int:
    from scipy.sparse.csgraph import connected_components

    return int(connected_components(g.out_csr, directed=False)[0])


def verdict(table: pd.DataFrame) -> None:
    reach3 = table[(table["workload"] == "reach") & (table["k"] == 3)]
    ratios: dict[str, list[float]] = {"query only": [], "with setup": []}
    print("\nevery node, within 3 hops: fastest competitor over spiderpandas")
    for prevalence, group in reach3.groupby("prevalence"):
        mine = group.loc[group["library"] == "spiderpandas", "query_s"].iloc[0]
        others = group[group["library"] != "spiderpandas"]
        query_ratio = others["query_s"].min() / mine
        total_ratio = others["total_s"].min() / mine
        ratios["query only"].append(query_ratio)
        ratios["with setup"].append(total_ratio)
        best = others.loc[others["query_s"].idxmin(), "library"]
        print(
            f"  prevalence {prevalence:.3%}: {query_ratio:.2f}x query only, "
            f"{total_ratio:.2f}x with setup (best: {best})"
        )
    for reading, values in ratios.items():
        wins = sum(v >= 3 for v in values)
        losses = sum(v < 1.5 for v in values)
        outcome = "PROVED" if wins >= 3 else "DISPROVED" if losses >= 2 else "INCONCLUSIVE"
        print(
            f"verdict ({reading}): {outcome} "
            f"({wins} of {len(values)} at 3x or more, {losses} below 1.5x)"
        )


if __name__ == "__main__":
    main()
