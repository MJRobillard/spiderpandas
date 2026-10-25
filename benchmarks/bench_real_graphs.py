"""Real-graph benchmark: candidate-subset exposure queries against every library.

Each dataset asks one question, "which of these candidates are within k hops of
an anchor?", on real topology:

==============  ============================================  ===========  ==========
dataset         anchors                                       candidates   direction
==============  ============================================  ===========  ==========
Higgs Twitter   0.1% and 1% of users, uniform; 0.1% hubs      1,000 users  out
LiveJournal     as Higgs, plus 0.1% clustered                 1,000 users  out
Elliptic        transactions labeled illicit                  1,000        out
GEM + GLEIF     sanctioned entities; state-owned enterprises  GEM energy   both
                                                              companies
ACTIVSg grids   0.1% and 1% of buses                          1,000; all   both
ISCAS circuits  0.1% and 1% of gates                          outputs and  out
                                                              flip-flops
==============  ============================================  ===========  ==========

Every competitor uses its fastest route, including answering for every node and
slicing the candidates out, and every answer must equal spiderpandas'. Graph
builds and component labeling are one-off costs, reported separately; queries
are the best of ``--repeat`` warm runs, with per-query setup reported beside the
query time. Only igraph and scipy run by default; ``--libraries all`` adds
networkit, rustworkx and NetworkX, which is included for graphs up to
``--networkx-max-edges``.

Data, each optional (a dataset runs when its files are given):

- ``--higgs``: the Higgs Twitter follower graph, ``soc-twitter-higgs.edges``
  from Network Repository (https://networkrepository.com/soc-twitter-higgs.php),
  a mirror of SNAP's ``higgs-social_network``. Without the activity file the
  anchors are sampled, not the real early spreaders.
- ``--livejournal``: SNAP's ``soc-LiveJournal1.txt.gz``
  (https://snap.stanford.edu/data/soc-LiveJournal1.html), 4.8M users and 69M
  directed friendships.
- ``--elliptic``: the Elliptic Bitcoin dataset directory (Kaggle).
- ``--gleif`` and ``--opensanctions``: GLEIF Level 1 and Level 2 Golden Copy
  CSVs (https://goldencopy.gleif.org/api/v2/golden-copies/publishes/latest),
  OpenSanctions' consolidated ``sanctions.targets.simple.csv`` and its
  ``special_interest`` ``entities.ftm.json``, which carries Global Energy
  Monitor's Global Energy Ownership Tracker (CC BY 4.0). OpenSanctions bulk
  data is free for non-commercial use only.
- ``--activsg``: MATPOWER case files of the ACTIVSg synthetic grids, from
  MATPOWER's ``data/`` directory.
- ``--iscas``: ISCAS'85 and '89 gate-level netlists in ``.bench`` format, from
  ``ISCAS.7z`` at https://ddd.fit.cvut.cz/www/prj/Benchmarks/. Edges point from
  each gate to its fan-ins, so the question is which observation points a
  sampled gate drives within k gate levels. It also reads binary AIGER files,
  such as the EPFL suite's ten-million-gate circuits (CC BY 4.0,
  https://zenodo.org/records/2572934), and ITC'99's ``.bench`` netlists
  (``ITC99.7z`` at the same CVUT page).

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
import functools  # noqa: E402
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
from bench_libraries import (  # noqa: E402
    Libraries,
    add_libraries_argument,
    layers_to_distance,
    selected_libraries,
)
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
        "rustworkx BFS layers": lambda: (lambda d: (d[pos] >= 0) & (d[pos] <= k))(
            layers_to_distance(libs.rustworkx_layers(anchors), n)
        ),
    }
    if n <= 1_000_000:  # each chunk of searches returns a dense chunk-by-n distance matrix
        routes["scipy per-candidate dijkstra"] = lambda: scipy_per_candidate(
            g.out_csr, anchors, pos, k
        )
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
    use = selected_libraries(args)
    one_off: dict[str, float] = {}
    if directed:
        libs = Libraries(src, dst, n, args.networkx_max_edges, use)
        one_off.update(libs.build)
        graph_for_components = libs.ig
    else:
        G = N = None
        if "igraph" in use:
            import igraph as ig

            start = time.perf_counter()
            G = ig.Graph(n=n, edges=np.column_stack([src, dst]), directed=False)
            one_off["igraph"] = time.perf_counter() - start
        if "networkit" in use:
            import networkit as nk

            nk.setNumberOfThreads(1)
            start = time.perf_counter()
            N = nk.Graph(n, directed=False)
            N.addEdges((src, dst))
            one_off["networkit"] = time.perf_counter() - start
        tools = {"igraph": G, "networkit": N, "csr": g._undirected_csr, "n": n}
        graph_for_components = G
    fresh = spd.Graph.from_pandas(
        pd.DataFrame({"src": src, "dst": dst}), pd.DataFrame({"id": np.arange(n)})
    )
    start = time.perf_counter()
    spd_comps = fresh._components
    one_off["spiderpandas components"] = time.perf_counter() - start
    if graph_for_components is not None:
        start = time.perf_counter()
        comps = np.asarray(graph_for_components.connected_components(mode="weak").membership)
        one_off["igraph components"] = time.perf_counter() - start
    else:
        comps = spd_comps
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
        anchor_ids = g.ids[anchors]
        start = time.perf_counter()
        prepared = g.prepare_anchors(anchor_ids, direction=direction)
        prepare_s = time.perf_counter() - start
        rows.append(
            {"dataset": name, "workload": "one-off", "anchors": anchor_label}
            | {"route": "spiderpandas prepare_anchors", "query_s": prepare_s}
        )
        for cand_label, cand in candidate_sets.items():
            pos = np.flatnonzero(cand).astype(np.int64)
            cand_ids = g.ids[pos]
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
                routes = {r: fn for r, fn in routes.items() if r.split()[0] in use}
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
                answer, t_prep, _ = best(
                    lambda k=k, c=cand_ids: prepared.has_within(k, candidates=c), args.repeat
                )
                assert np.array_equal(answer.to_numpy(), truth), "spiderpandas prepared"
                rows.append(base | {"route": "spiderpandas prepared", "query_s": t_prep})
                timings = {}
                for route, fn in routes.items():
                    out, q, setup = best(fn, args.repeat)
                    assert np.array_equal(np.asarray(out, dtype=bool), truth), route
                    timings[route] = q + setup
                    rows.append(base | {"route": route, "query_s": q, "setup_s": setup})
                line = (
                    f"  {anchor_label} ({int(anchors.sum()):,}), "
                    f"{cand_label} ({len(pos):,}), k={k}: exposed {int(truth.sum())}; "
                    f"spiderpandas {t_spd * 1e3:.2f} ms, prepared {t_prep * 1e3:.2f} ms "
                    f"(after {prepare_s * 1e3:.1f} ms once)"
                )
                if timings:
                    fastest = min(timings, key=timings.get)
                    line += (
                        f"; fastest other {fastest} "
                        f"{timings[fastest] * 1e3:.2f} ms -> {timings[fastest] / t_spd:.2f}x, "
                        f"prepared {timings[fastest] / t_prep:.2f}x"
                    )
                print(line, flush=True)


def edge_list_graph(path: Path) -> spd.Graph:
    """A whitespace-separated integer edge list, ``#`` comments allowed, self-loops dropped."""
    edges = pd.read_csv(
        path, sep=r"\s+", header=None, names=["src", "dst"], dtype=np.int64, comment="#"
    )
    edges = edges[edges.src != edges.dst]
    return spd.Graph.from_pandas(edges, pd.DataFrame({"id": np.arange(edges.values.max() + 1)}))


def higgs(path: Path, args, rows) -> None:
    g = edge_list_graph(path)
    rng = np.random.default_rng(args.seed)
    cand = np.zeros(g.n_nodes, dtype=bool)
    cand[rng.choice(g.n_nodes, 1_000, replace=False)] = True
    anchor_sets = {
        f"{scheme} {share:.1%}": choose_anchors(g, scheme, int(share * g.n_nodes), rng)
        for scheme, share in (("uniform", 0.001), ("uniform", 0.01), ("hubs", 0.001))
    }
    measure("higgs", g, anchor_sets, {"random": cand}, (2, 3), directed=True, args=args, rows=rows)


def livejournal(path: Path, args, rows) -> None:
    """SNAP's LiveJournal friendships, with a clustered anchor set as the low-exposure case."""
    g = edge_list_graph(path)
    rng = np.random.default_rng(args.seed)
    cand = np.zeros(g.n_nodes, dtype=bool)
    cand[rng.choice(g.n_nodes, 1_000, replace=False)] = True
    anchor_sets = {
        f"{scheme} {share:.1%}": choose_anchors(g, scheme, int(share * g.n_nodes), rng)
        for scheme, share in (
            ("uniform", 0.001),
            ("uniform", 0.01),
            ("hubs", 0.001),
            ("clustered", 0.001),
        )
    }
    measure(
        "livejournal", g, anchor_sets, {"random": cand}, (2, 3), directed=True, args=args, rows=rows
    )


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


def bench_netlist(path: Path) -> tuple[spd.Graph, np.ndarray]:
    """Gates of an ISCAS ``.bench`` netlist, with an edge from each gate to each of its fan-ins.

    Out-hops walk a signal's fan-in cone, so a node reaches an anchor within k
    out-hops when the anchor drives it through at most k gates. Flip-flops keep
    their edges, so sequential circuits have cycles. Also returns the
    observation points: primary outputs and flip-flops (scan-observable).
    """
    ids: dict[str, int] = {}
    src, dst, observed = [], [], []
    for line in path.read_text().splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        if m := re.fullmatch(r"(INPUT|OUTPUT)\((\S+)\)", line):
            node = ids.setdefault(m.group(2), len(ids))
            if m.group(1) == "OUTPUT":
                observed.append(node)
            continue
        out, op, fanins = re.fullmatch(r"(\S+)\s*=\s*(\w+)\((.*)\)", line).groups()
        node = ids.setdefault(out, len(ids))
        if op.upper() == "DFF":
            observed.append(node)
        for name in fanins.split(","):
            src.append(node)
            dst.append(ids.setdefault(name.strip(), len(ids)))
    g = spd.Graph.from_pandas(
        pd.DataFrame({"src": src, "dst": dst}), pd.DataFrame({"id": np.arange(len(ids))})
    )
    mask = np.zeros(len(ids), dtype=bool)
    mask[observed] = True
    return g, mask


@functools.cache
def aiger_decoder() -> Callable[..., int]:
    """The compiled AIGER fan-in decoder, ``(buf, pos, first, n_ands, out) -> end``."""
    from numba import njit

    @njit(cache=True)
    def fanins(buf, pos, first, n_ands, out):
        # Each AND stores lhs - rhs0 and rhs0 - rhs1 as 7-bit little-endian varints.
        for i in range(n_ands):
            lhs = 2 * (first + i)
            rhs = lhs
            for j in range(2):
                delta, shift = 0, 0
                while True:
                    b = buf[pos]
                    pos += 1
                    delta |= np.int64(b & 0x7F) << shift
                    if b < 0x80:
                        break
                    shift += 7
                rhs -= delta
                out[2 * i + j] = rhs >> 1
        return pos

    return fanins


def aiger_netlist(
    path: Path, timings: dict[str, float] | None = None
) -> tuple[spd.Graph, np.ndarray]:
    """A binary AIGER (``.aig``) and-inverter graph, laid out as :func:`bench_netlist`.

    Variable v is node v - 1; edges to the constant are dropped. Inverters live
    on the edges in AIGER, so a gate level is one AND. `timings`, when given,
    receives the seconds spent reading, decoding and building the graph.
    """
    fanins = aiger_decoder()
    start = time.perf_counter()
    data = path.read_bytes()
    buf = np.frombuffer(data, dtype=np.uint8)
    lines, pos = [], 0
    header = None
    while header is None or len(lines) < header[2] + header[3]:
        end = data.index(b"\n", pos)
        text = data[pos:end].decode()
        pos = end + 1
        if header is None:
            kind, *counts = text.split()
            assert kind == "aig", f"{path} is not binary AIGER"
            header = list(map(int, counts))  # M I L O A
        else:
            lines.append(int(text.split()[0]))
    n_vars, n_inputs, n_latches, _, n_ands = header
    latch_next, output_lits = lines[:n_latches], lines[n_latches:]
    read_s = time.perf_counter() - start
    start = time.perf_counter()
    var = np.empty(2 * n_ands, dtype=np.int64)
    fanins(buf, pos, n_inputs + n_latches + 1, n_ands, var)
    gate = np.repeat(np.arange(n_inputs + n_latches + 1, n_vars + 1, dtype=np.int64), 2)
    latch = np.arange(n_inputs + 1, n_inputs + n_latches + 1, dtype=np.int64)
    src = np.concatenate([gate, latch])
    dst = np.concatenate([var, np.asarray(latch_next, dtype=np.int64) >> 1])
    keep = dst > 0
    edges = pd.DataFrame({"src": src[keep] - 1, "dst": dst[keep] - 1})
    decode_s = time.perf_counter() - start
    start = time.perf_counter()
    g = spd.Graph.from_pandas(edges, pd.DataFrame({"id": np.arange(n_vars)}))
    if timings is not None:
        timings.update(read=read_s, decode=decode_s, build=time.perf_counter() - start)
    observed = np.zeros(n_vars, dtype=bool)
    outs = np.asarray(output_lits, dtype=np.int64) >> 1
    observed[outs[outs > 0] - 1] = True
    observed[latch - 1] = True
    return g, observed


def iscas(paths: list[Path], args, rows) -> None:
    for path in paths:
        g, observed = aiger_netlist(path) if path.suffix == ".aig" else bench_netlist(path)
        rng = np.random.default_rng(args.seed)
        anchors = {}
        for share in (0.001, 0.01):
            mask = np.zeros(g.n_nodes, dtype=bool)
            mask[rng.choice(g.n_nodes, max(1, int(share * g.n_nodes)), replace=False)] = True
            anchors[f"uniform {share:.1%}"] = mask
        some = np.zeros(g.n_nodes, dtype=bool)
        some[rng.choice(g.n_nodes, min(1_000, g.n_nodes), replace=False)] = True
        candidates = {"outputs and flip-flops": observed, "random": some}
        measure(path.stem, g, anchors, candidates, (2, 4, 8), directed=True, args=args, rows=rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--higgs", type=Path, help="soc-twitter-higgs.edges")
    parser.add_argument("--livejournal", type=Path, help="SNAP soc-LiveJournal1.txt.gz")
    parser.add_argument("--elliptic", type=Path, help="Elliptic dataset directory")
    parser.add_argument("--gleif", type=Path, help="directory with the GLEIF Golden Copy CSVs")
    parser.add_argument("--opensanctions", type=Path, help="directory with OpenSanctions files")
    parser.add_argument("--activsg", type=Path, nargs="*", default=[], help="MATPOWER case files")
    parser.add_argument(
        "--iscas", type=Path, nargs="*", default=[], help="ISCAS .bench or AIGER .aig netlists"
    )
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--networkx-max-edges", type=int, default=6_000_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--csv", help="write all measurements to this path")
    add_libraries_argument(parser)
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
        warm.prepare_anchors(warm.ids[:1], direction=direction).has_within(2)

    rows: list[dict[str, Any]] = []
    if args.higgs:
        higgs(args.higgs, args, rows)
    if args.livejournal:
        livejournal(args.livejournal, args, rows)
    if args.elliptic:
        elliptic(args.elliptic, args, rows)
    if args.gleif:
        ownership(args.gleif, args.opensanctions, args, rows)
    if args.activsg:
        grids(args.activsg, args, rows)
    if args.iscas:
        iscas(args.iscas, args, rows)
    if args.csv:
        pd.DataFrame(rows).to_csv(args.csv, index=False)


if __name__ == "__main__":
    main()
