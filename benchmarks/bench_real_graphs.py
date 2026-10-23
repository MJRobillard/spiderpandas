"""Real-graph benchmark: candidate-subset exposure queries against every library.

Each dataset asks one question, "which of these candidates are within k hops of
an anchor?", on real topology:

==============  ============================================  ===========  ==========
dataset         anchors                                       candidates   direction
==============  ============================================  ===========  ==========
Higgs Twitter   0.1% and 1% of users, uniform; 0.1% hubs      1,000 users  out
Elliptic        transactions labeled illicit                  1,000        out
GEM + GLEIF     sanctioned entities; state-owned enterprises  GEM energy   both
                                                              companies
ACTIVSg grids   0.1% and 1% of buses                          1,000; all   both
==============  ============================================  ===========  ==========

Every competitor uses its fastest route, including answering for every node and
slicing the candidates out, and every answer must equal spiderpandas'. Graph
builds and component labeling are one-off costs, reported separately; queries
are the best of ``--repeat`` warm runs, with per-query setup reported beside the
query time. NetworkX is included for graphs up to ``--networkx-max-edges``.

Data, each optional (a dataset runs when its files are given):

- ``--higgs``: the Higgs Twitter follower graph, ``soc-twitter-higgs.edges``
  from Network Repository (https://networkrepository.com/soc-twitter-higgs.php),
  a mirror of SNAP's ``higgs-social_network``. Without the activity file the
  anchors are sampled, not the real early spreaders.
- ``--elliptic``: the Elliptic Bitcoin dataset directory (Kaggle).
- ``--gleif`` and ``--opensanctions``: GLEIF Level 1 and Level 2 Golden Copy
  CSVs (https://goldencopy.gleif.org/api/v2/golden-copies/publishes/latest),
  OpenSanctions' consolidated ``sanctions.targets.simple.csv`` and its
  ``special_interest`` ``entities.ftm.json``, which carries Global Energy
  Monitor's Global Energy Ownership Tracker (CC BY 4.0). OpenSanctions bulk
  data is free for non-commercial use only.
- ``--activsg``: MATPOWER case files of the ACTIVSg synthetic grids, from
  MATPOWER's ``data/`` directory.

Usage::

    uv sync --extra fast --group bench
    uv run python benchmarks/bench_real_graphs.py --higgs data/higgs/soc-twitter-higgs.edges \\
        --elliptic elliptic_bitcoin_dataset --gleif data/gleif --opensanctions data/opensanctions \\
        --activsg data/activsg/case_ACTIVSg25k.m data/activsg/case_ACTIVSg70k.m \\
        --csv benchmarks/results/real_graphs.csv
"""

from __future__ import annotations

import os

# Must be set before rustworkx is imported.
os.environ.setdefault("RAYON_NUM_THREADS", "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from collections.abc import Callable  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import spiderpandas as spd  # noqa: E402
from bench_direction import choose_anchors  # noqa: E402
from bench_libraries import Libraries, layers_to_distance  # noqa: E402
from bench_planner import elliptic_graph  # noqa: E402

LEI = re.compile(r"\b[A-Z0-9]{18}[0-9]{2}\b")


def best(fn: Callable[[], Any], repeat: int) -> tuple[Any, float, float]:
    """Run fn (returning an answer, or (answer, query_s, setup_s)) and keep the fastest query."""
    fn()
    result: tuple[Any, float, float] | None = None
    for _ in range(repeat):
        start = time.perf_counter()
        out = fn()
        elapsed = time.perf_counter() - start
        run = out if isinstance(out, tuple) else (out, elapsed, 0.0)
        if result is None or run[1] < result[1]:
            result = run
    assert result is not None
    return result


def directed_routes(libs: Libraries, g: spd.Graph, anchors, pos, k, comps, anchored):
    """Every library's fastest routes to "which candidates reach an anchor within k out-hops"."""
    n = g.n_nodes
    routes: dict[str, Callable[[], Any]] = {
        "igraph per-candidate": lambda: libs.igraph_subset(anchors, pos, k),
        "igraph per-candidate, component-filtered": lambda: filtered(
            lambda live: libs.igraph_subset(anchors, live, k), pos, comps, anchored
        ),
        "igraph super-source": lambda: (lambda r: (r[0][pos], r[1], r[2]))(
            libs.igraph_reach(anchors, k)
        ),
        "networkit reverse BFS": lambda: (lambda d, q, s: ((d[pos] >= 0) & (d[pos] <= k), q, s))(
            *libs.networkit_distance(anchors)
        ),
        "scipy dijkstra, depth-limited": lambda: libs.scipy_distance(anchors, limit=k)[pos] >= 0,
        "scipy per-candidate dijkstra": lambda: scipy_per_candidate(g.out_csr, anchors, pos, k),
        "rustworkx BFS layers": lambda: (lambda d: (d[pos] >= 0) & (d[pos] <= k))(
            layers_to_distance(libs.rustworkx_layers(anchors), n)
        ),
    }
    if anchors.sum() <= 5_000:
        routes["igraph per-anchor union"] = lambda: libs.igraph_reach_per_anchor(anchors, k)[pos]
    if libs.nxr is not None:
        routes["networkx per-candidate"] = lambda: libs.networkx_subset(anchors, pos, k)
        routes["networkx BFS layers"] = lambda: (
            layers_to_distance(libs.networkx_layers(anchors, k), n)[pos] >= 0
        )
    return routes


def undirected_routes(tools: dict[str, Any], anchors, pos, k, comps, anchored):
    """The same question, ignoring direction: igraph, scipy and networkit on undirected graphs."""
    from scipy.sparse.csgraph import dijkstra

    G, N, U, n = tools["igraph"], tools["networkit"], tools["csr"], tools["n"]
    aid = np.flatnonzero(anchors)

    def per_candidate(live):
        return np.array([bool(anchors[b].any()) for b in G.neighborhood(live.tolist(), order=k)])

    def anchor_union():
        within = np.zeros(n, dtype=bool)
        for ball in G.neighborhood(aid.tolist(), order=k):
            within[ball] = True
        return within[pos]

    def super_source():
        import networkit as nk

        start = time.perf_counter()
        z = N.addNode()
        N.addEdges((aid, np.full(len(aid), z)))
        setup = time.perf_counter() - start
        try:
            start = time.perf_counter()
            bfs = nk.distance.BFS(N, z, storePaths=False)
            bfs.run()
            query = time.perf_counter() - start
            d = np.asarray(bfs.getDistances()[:n])
        finally:
            start = time.perf_counter()
            N.removeNode(z)
            setup += time.perf_counter() - start
        return d[pos] <= k + 1, query, setup

    routes: dict[str, Callable[[], Any]] = {
        "igraph per-candidate, component-filtered": lambda: filtered(
            per_candidate, pos, comps, anchored
        ),
        "networkit super-source BFS": super_source,
        "scipy dijkstra, depth-limited": lambda: np.isfinite(
            dijkstra(U, directed=False, indices=aid, unweighted=True, limit=k, min_only=True)
        )[pos],
    }
    if len(aid) <= 5_000:
        routes["igraph per-anchor union"] = anchor_union
    if len(pos) <= 1_000:
        routes["igraph per-candidate"] = lambda: per_candidate(pos)
    return routes


def filtered(search, pos, comps, anchored):
    """Search only the candidates that share a component with an anchor."""
    live = anchored[comps[pos]]
    out = np.zeros(len(pos), dtype=bool)
    if live.any():
        out[live] = search(pos[live])
    return out


def scipy_per_candidate(forward, anchors, candidates, k, chunk=20):
    """A user's forward route: one depth-limited search per candidate, in chunks."""
    from scipy.sparse.csgraph import dijkstra

    anchor_idx = np.flatnonzero(anchors)
    out = np.empty(len(candidates), dtype=bool)
    for i in range(0, len(candidates), chunk):
        d = dijkstra(
            forward, directed=True, indices=candidates[i : i + chunk], unweighted=True, limit=k
        )
        out[i : i + chunk] = np.isfinite(d[:, anchor_idx]).any(axis=1)
    return out


def measure(name, g, anchor_sets, candidate_sets, ks, *, directed, args, rows):
    """Time spiderpandas and every route for each anchor set, candidate set and k."""
    n = g.n_nodes
    src, dst = g.out_csr.nonzero()
    one_off: dict[str, float] = {}
    if directed:
        libs = Libraries(src, dst, n, args.networkx_max_edges)
        one_off.update(libs.build)
        graph_for_components = libs.ig
        mode = "weak"
    else:
        import igraph as ig
        import networkit as nk

        nk.setNumberOfThreads(1)
        start = time.perf_counter()
        G = ig.Graph(n=n, edges=np.column_stack([src, dst]), directed=False)
        one_off["igraph"] = time.perf_counter() - start
        start = time.perf_counter()
        N = nk.Graph(n, directed=False)
        N.addEdges((src, dst))
        one_off["networkit"] = time.perf_counter() - start
        tools = {"igraph": G, "networkit": N, "csr": g._undirected_csr, "n": n}
        graph_for_components = G
        mode = "weak"
    start = time.perf_counter()
    comps = np.asarray(graph_for_components.connected_components(mode=mode).membership)
    one_off["igraph components"] = time.perf_counter() - start
    fresh = spd.Graph.from_pandas(
        pd.DataFrame({"src": src, "dst": dst}), pd.DataFrame({"id": np.arange(n)})
    )
    start = time.perf_counter()
    _ = fresh._components
    one_off["spiderpandas components"] = time.perf_counter() - start
    sizes = np.bincount(comps)
    print(
        f"\n{name}: {n:,} nodes, {len(src):,} edges; largest component {sizes.max() / n:.1%}; "
        f"branching factor {g.stats.branching_factor:.1f}; one-off: "
        + ", ".join(f"{k} {v:.2f} s" for k, v in one_off.items()),
        flush=True,
    )
    for lib, seconds in one_off.items():
        rows.append({"dataset": name, "workload": "one-off", "route": lib, "query_s": seconds})
    direction = "out" if directed else "both"
    for anchor_label, anchors in anchor_sets.items():
        anchored = np.zeros(sizes.size, dtype=bool)
        anchored[comps[anchors]] = True
        for cand_label, cand in candidate_sets.items():
            pos = np.flatnonzero(cand).astype(np.int64)
            for k in ks:

                def query():
                    return g.has_within(anchors, k, candidates=cand, direction=direction)

                result, t_spd, _ = best(query, args.repeat)
                truth = result.to_numpy()
                plan = result.attrs["plan"]
                routes = (
                    directed_routes(libs, g, anchors, pos, k, comps, anchored)
                    if directed
                    else undirected_routes(tools, anchors, pos, k, comps, anchored)
                )
                base = {
                    "dataset": name,
                    "workload": "subset",
                    "anchors": anchor_label,
                    "n_anchors": int(anchors.sum()),
                    "candidates": cand_label,
                    "n_candidates": len(pos),
                    "k": k,
                    "exposed": int(truth.sum()),
                }
                rows.append(
                    base
                    | {
                        "route": "spiderpandas",
                        "query_s": t_spd,
                        "plan": f"{plan.final.strategy} h={plan.final.backward_hops}",
                        "isolated": plan.n_isolated,
                    }
                )
                timings = {}
                for route, fn in routes.items():
                    out, q, setup = best(fn, args.repeat)
                    assert np.array_equal(np.asarray(out, dtype=bool), truth), route
                    timings[route] = q + setup
                    rows.append(base | {"route": route, "query_s": q, "setup_s": setup})
                fastest = min(timings, key=timings.get)
                print(
                    f"  {anchor_label} ({int(anchors.sum()):,}), "
                    f"{cand_label} ({len(pos):,}), k={k}: "
                    f"spiderpandas {t_spd * 1e3:.2f} ms; fastest other {fastest} "
                    f"{timings[fastest] * 1e3:.2f} ms -> {timings[fastest] / t_spd:.2f}x",
                    flush=True,
                )


def higgs(path: Path, args, rows) -> None:
    edges = pd.read_csv(path, sep=r"\s+", header=None, names=["src", "dst"], dtype=np.int64)
    edges = edges[edges.src != edges.dst]
    g = spd.Graph.from_pandas(edges, pd.DataFrame({"id": np.arange(edges.values.max() + 1)}))
    rng = np.random.default_rng(args.seed)
    cand = np.zeros(g.n_nodes, dtype=bool)
    cand[rng.choice(g.n_nodes, 1_000, replace=False)] = True
    anchor_sets = {
        f"{scheme} {share:.1%}": choose_anchors(g, scheme, int(share * g.n_nodes), rng)
        for scheme, share in (("uniform", 0.001), ("uniform", 0.01), ("hubs", 0.001))
    }
    measure("higgs", g, anchor_sets, {"random": cand}, (2, 3), directed=True, args=args, rows=rows)


def elliptic(path: Path, args, rows) -> None:
    g = elliptic_graph(path)
    rng = np.random.default_rng(args.seed)
    cand = np.zeros(g.n_nodes, dtype=bool)
    cand[rng.choice(g.n_nodes, 1_000, replace=False)] = True
    anchors = {"illicit": g.nodes["illicit"].to_numpy()}
    measure(
        "elliptic", g, anchors, {"random": cand}, (2, 4, 6), directed=True, args=args, rows=rows
    )


def ownership_graph(gleif: Path, opensanctions: Path) -> spd.Graph:
    """GLEIF parents plus GEM energy ownership, flagging sanctioned and state-owned entities."""
    nodes = pd.read_csv(
        next(gleif.glob("*-lei2-golden-copy.csv")),
        usecols=["LEI"],
        dtype=str,
        keep_default_na=False,
    ).rename(columns={"LEI": "id"})
    rr = pd.read_csv(
        next(gleif.glob("*-rr-golden-copy.csv")),
        usecols=[
            "Relationship.StartNode.NodeID",
            "Relationship.StartNode.NodeIDType",
            "Relationship.EndNode.NodeID",
            "Relationship.EndNode.NodeIDType",
            "Relationship.RelationshipStatus",
        ],
        dtype=str,
        keep_default_na=False,
    )
    rr.columns = ["src", "src_type", "dst", "dst_type", "status"]
    known = set(nodes["id"])
    edges = rr[
        (rr.status == "ACTIVE")
        & (rr.src_type == "LEI")
        & (rr.dst_type == "LEI")
        & rr.src.isin(known)
        & rr.dst.isin(known)
    ][["src", "dst"]]
    sanctioned_ids, sanctioned_leis = set(), set()
    with open(opensanctions / "sanctions.targets.simple.csv", newline="") as f:
        for row in csv.DictReader(f):
            sanctioned_ids.add(row["id"])
            sanctioned_leis.update(LEI.findall(row["identifiers"]))
    gem_node, gem_rows, links = {}, [], []
    with open(next(opensanctions.glob("*special_interest*entities.ftm.json"))) as f:
        for line in f:
            entity = json.loads(line)
            if "gem_energy_ownership" not in entity.get("datasets", []):
                continue
            props = entity.get("properties", {})
            if entity["schema"] == "Ownership":
                links.append((props["asset"][0], props["owner"][0]))  # child -> parent, as GLEIF
            elif entity["schema"] in ("Company", "Organization", "LegalEntity"):
                lei = next((x for x in props.get("leiCode", []) if x in known), None)
                gem_node[entity["id"]] = lei or entity["id"]
                gem_rows.append(
                    {
                        "id": lei or entity["id"],
                        "gem": True,
                        "soe": "gov.soe" in props.get("topics", []),
                        "sanctioned": entity["id"] in sanctioned_ids,
                    }
                )
    gem = pd.DataFrame(gem_rows).groupby("id", as_index=False).any()
    table = nodes.assign(sanctioned=nodes["id"].isin(sanctioned_leis))
    table = pd.concat([table, gem[~gem["id"].isin(known)][["id"]].assign(sanctioned=False)])
    table = table.merge(gem, on="id", how="left", suffixes=("", "_gem"))
    table = table.fillna({"gem": False, "soe": False, "sanctioned_gem": False}).infer_objects()
    table["sanctioned"] = table["sanctioned"] | table["sanctioned_gem"]
    gem_edges = pd.DataFrame(
        [(gem_node[a], gem_node[b]) for a, b in links if a in gem_node and b in gem_node],
        columns=["src", "dst"],
    )
    return spd.Graph.from_pandas(
        pd.concat([edges, gem_edges], ignore_index=True),
        table[["id", "sanctioned", "soe", "gem"]].astype(
            {"sanctioned": bool, "soe": bool, "gem": bool}
        ),
    )


def ownership(gleif: Path, opensanctions: Path, args, rows) -> None:
    g = ownership_graph(gleif, opensanctions)
    anchors = {
        "sanctioned": g.nodes["sanctioned"].to_numpy(),
        "state-owned": g.nodes["soe"].to_numpy(),
    }
    candidates = {"GEM energy companies": g.nodes["gem"].to_numpy()}
    measure("gem+gleif", g, anchors, candidates, (2, 3, 4), directed=False, args=args, rows=rows)


def matpower(path: Path) -> spd.Graph:
    """Buses and in-service branches of a MATPOWER case file."""
    text = path.read_text()

    def matrix(name: str) -> list[list[float]]:
        body = re.search(r"mpc\." + name + r"\s*=\s*\[(.*?)\];", text, re.S).group(1)
        rows = [r.split("%")[0].strip().rstrip(";").split() for r in body.splitlines()]
        return [list(map(float, r)) for r in rows if r]

    buses = pd.DataFrame({"id": [int(r[0]) for r in matrix("bus")]})
    branch = matrix("branch")
    in_service = [r for r in branch if int(r[10]) == 1]  # BR_STATUS
    edges = pd.DataFrame(
        {"src": [int(r[0]) for r in in_service], "dst": [int(r[1]) for r in in_service]}
    )
    return spd.Graph.from_pandas(edges, buses)


def grids(paths: list[Path], args, rows) -> None:
    for path in paths:
        g = matpower(path)
        rng = np.random.default_rng(args.seed)
        anchors = {}
        for share in (0.001, 0.01):
            mask = np.zeros(g.n_nodes, dtype=bool)
            mask[rng.choice(g.n_nodes, max(1, int(share * g.n_nodes)), replace=False)] = True
            anchors[f"uniform {share:.1%}"] = mask
        some = np.zeros(g.n_nodes, dtype=bool)
        some[rng.choice(g.n_nodes, min(1_000, g.n_nodes), replace=False)] = True
        candidates = {"random": some, "all": np.ones(g.n_nodes, dtype=bool)}
        measure(path.stem, g, anchors, candidates, (2, 4, 8), directed=False, args=args, rows=rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--higgs", type=Path, help="soc-twitter-higgs.edges")
    parser.add_argument("--elliptic", type=Path, help="Elliptic dataset directory")
    parser.add_argument("--gleif", type=Path, help="directory with the GLEIF Golden Copy CSVs")
    parser.add_argument("--opensanctions", type=Path, help="directory with OpenSanctions files")
    parser.add_argument("--activsg", type=Path, nargs="*", default=[], help="MATPOWER case files")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--networkx-max-edges", type=int, default=6_000_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--csv", help="write all measurements to this path")
    args = parser.parse_args()
    if "numba" not in spd.available_engines():
        parser.error("the numba engine is required: uv sync --extra fast")
    if bool(args.gleif) != bool(args.opensanctions):
        parser.error("--gleif and --opensanctions go together")

    # Compile the kernels before anything is timed.
    warm = spd.Graph.from_pandas(pd.DataFrame({"src": [0, 1], "dst": [1, 2]}))
    _ = warm._components
    for direction in ("out", "both"):
        warm.has_within([True, False, False], 2, direction=direction)
        warm.has_within([True, False, False], 2, direction=direction, strategy="bidirectional")

    rows: list[dict[str, Any]] = []
    if args.higgs:
        higgs(args.higgs, args, rows)
    if args.elliptic:
        elliptic(args.elliptic, args, rows)
    if args.gleif:
        ownership(args.gleif, args.opensanctions, args, rows)
    if args.activsg:
        grids(args.activsg, args, rows)
    if args.csv:
        pd.DataFrame(rows).to_csv(args.csv, index=False)


if __name__ == "__main__":
    main()
