"""Agent-memory-graph benchmark: ConceptNet with semantic anchors, hand-written baselines, updates.

The question is the one an embodied agent's memory asks: "which of these
objects are within k hops of a hazard?", on a commonsense graph with millions
of edges, hub-heavy and changing. Three things the library benchmarks do not
cover:

1. **Semantic anchors on a hub-heavy graph.** ConceptNet's English subgraph,
   with hazards (things that are dangerous, poisonous, weapons, cause injury)
   as anchors and household objects (things found in kitchens, bedrooms, ...)
   as candidates. Sampled anchor sets of the same size (uniform, hubs) are run
   beside them as controls.
2. **Hand-written baselines.** A competent engineer would not call igraph
   per candidate; they would write a compiled search. Every split of the
   family in ``theory.md`` §6 is written here as a separate numba routine with
   no planner: ``hand h=0`` searches from each candidate, ``hand h=k`` from
   the anchors (push only), and ``hand h=j`` in between. The fastest fixed
   split in hindsight is the bar the planner has to meet.
3. **Updates.** spiderpandas has no incremental update, so a changed graph is a
   rebuild. ``--updates`` times one update-then-query cycle for batches of
   new edges, against igraph's incremental ``add_edges`` and a hand-rolled CSR
   rebuild, and reports the number of queries between updates at which a
   rebuild pays for itself.

Usage::

    uv sync --extra fast --group bench
    uv run python benchmarks/bench_memory_graph.py \\
        --conceptnet data/conceptnet/conceptnet-assertions-5.7.0.csv.gz \\
        --direction both --csv benchmarks/results/memory_graph_both.csv --updates

ConceptNet 5.7 assertions: https://github.com/commonsense/conceptnet5/wiki/Downloads
(CC BY-SA 4.0). The English-English edges are cached next to the download.
"""

from __future__ import annotations

import os

os.environ.setdefault("RAYON_NUM_THREADS", "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import time  # noqa: E402
from collections.abc import Callable  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from numba import njit  # noqa: E402

import spiderpandas as spd  # noqa: E402
from bench_direction import choose_anchors  # noqa: E402
from bench_libraries import Libraries  # noqa: E402

# -- ConceptNet ---------------------------------------------------------------

HAZARD_PROPERTIES = (
    "dangerous hazardous harmful poisonous toxic deadly flammable explosive venomous "
    "sharp scalding lethal"
).split()
HAZARD_CLASSES = "weapon poison hazard danger toxin explosive".split()
HAZARD_EFFECTS = "injury death harm burn fire pain wound cut".split()
HOUSEHOLD_PLACES = (
    "kitchen house bedroom bathroom garage living_room office home dining_room basement"
).split()


def load_conceptnet(path: Path) -> pd.DataFrame:
    """English-English assertions as ``rel, s, e`` with ``/c/en/word`` ids (POS suffix dropped)."""
    cache = path.with_name("en_edges.pkl")
    if cache.exists():
        return pd.read_pickle(cache)
    parts = []
    reader = pd.read_csv(
        path,
        sep="\t",
        header=None,
        usecols=[1, 2, 3],
        names=["rel", "s", "e"],
        dtype=str,
        quoting=csv.QUOTE_NONE,
        chunksize=2_000_000,
    )
    for chunk in reader:
        chunk = chunk[chunk.s.str.startswith("/c/en/") & chunk.e.str.startswith("/c/en/")]
        chunk = chunk[chunk.rel != "/r/ExternalURL"]
        chunk = chunk.assign(
            s=chunk.s.str.extract(r"^(/c/en/[^/]+)", expand=False),
            e=chunk.e.str.extract(r"^(/c/en/[^/]+)", expand=False),
        )
        parts.append(chunk[chunk.s != chunk.e])
    edges = pd.concat(parts, ignore_index=True)
    edges.to_pickle(cache)
    return edges


def word(w: str) -> str:
    return f"/c/en/{w}"


def semantic_sets(raw: pd.DataFrame) -> dict[str, set[str]]:
    """Hazards and household objects, read off ConceptNet's own relations."""
    rel = raw.rel.str.removeprefix("/r/")
    hazard_words = {word(w) for w in HAZARD_PROPERTIES + HAZARD_CLASSES + HAZARD_EFFECTS}
    by_property = raw.s[(rel == "HasProperty") & raw.e.isin({word(w) for w in HAZARD_PROPERTIES})]
    by_class = raw.s[(rel == "IsA") & raw.e.isin({word(w) for w in HAZARD_CLASSES})]
    by_effect = raw.s[(rel == "Causes") & raw.e.isin({word(w) for w in HAZARD_EFFECTS})]
    hazards = hazard_words | set(by_property) | set(by_class) | set(by_effect)
    places = {word(w) for w in HOUSEHOLD_PLACES}
    household = set(raw.s[(rel == "AtLocation") & raw.e.isin(places)]) - hazards
    located = set(raw.s[rel == "AtLocation"]) - hazards
    return {"hazards": hazards, "household": household, "located": located}


def build_graph(
    raw: pd.DataFrame, direction: str
) -> tuple[spd.Graph, np.ndarray, np.ndarray, pd.DataFrame]:
    """The deduplicated graph, its integer edge list, and the edge table with string ids."""
    pairs = raw[["s", "e"]].rename(columns={"s": "src", "e": "dst"})
    if direction == "both":
        pairs = pd.concat([pairs, pairs.rename(columns={"src": "dst", "dst": "src"})])
    pairs = pairs.drop_duplicates().reset_index(drop=True)
    ids = pd.Index(pd.unique(pd.concat([pairs.src, pairs.dst], ignore_index=True)))
    g = spd.Graph.from_pandas(pairs, pd.DataFrame({"id": ids}))
    src, dst = g.out_csr.nonzero()
    return g, np.asarray(src, dtype=np.int64), np.asarray(dst, dtype=np.int64), pairs


# -- hand-written baselines: every split of theory.md §6, no planner ------------


@njit(cache=True)
def backward_labels(indptr, indices, anchors, h):
    """Exact distance to the nearest anchor for every node within h steps, else -1 (push only)."""
    n = anchors.shape[0]
    label = np.full(n, -1, np.int32)
    queue = np.empty(n, np.int64)
    tail = 0
    for v in range(n):
        if anchors[v]:
            label[v] = 0
            queue[tail] = v
            tail += 1
    head = 0
    for depth in range(h):
        end = tail
        while head < end:
            v = queue[head]
            head += 1
            for e in range(indptr[v], indptr[v + 1]):
                w = indices[e]
                if label[w] < 0:
                    label[w] = depth + 1
                    queue[tail] = w
                    tail += 1
    return label


@njit(cache=True)
def forward_hits(indptr, indices, label, cands, depth):
    """Per candidate: is a labeled node within `depth` hops? Stops at the first one."""
    n = label.shape[0]
    seen = np.zeros(n, np.int32)
    queue = np.empty(n, np.int64)
    out = np.zeros(cands.shape[0], np.bool_)
    for i in range(cands.shape[0]):
        c = cands[i]
        if label[c] >= 0:
            out[i] = True
            continue
        stamp = i + 1
        seen[c] = stamp
        queue[0] = c
        head = 0
        tail = 1
        found = False
        for _ in range(depth):
            end = tail
            while head < end and not found:
                v = queue[head]
                head += 1
                for e in range(indptr[v], indptr[v + 1]):
                    w = indices[e]
                    if seen[w] != stamp:
                        if label[w] >= 0:
                            found = True
                            break
                        seen[w] = stamp
                        queue[tail] = w
                        tail += 1
            if found:
                break
        out[i] = found
    return out


def hand_split(fwd, bwd, anchors, cands, k, h):
    """Search h hops from the anchors, then k-h from each candidate."""
    label = backward_labels(bwd.indptr, bwd.indices, anchors, h)
    return forward_hits(fwd.indptr, fwd.indices, label, cands, k - h)


def csr_pair(src, dst, n):
    """Forward and backward CSR, as a hand-rolled engine would build them."""
    ones = np.ones(len(src), dtype=np.int8)
    fwd = sp.csr_array((ones, (src, dst)), shape=(n, n))
    bwd = sp.csr_array((ones, (dst, src)), shape=(n, n))
    return fwd, bwd


# -- timing -------------------------------------------------------------------


def best(fn: Callable[[], Any], repeat: int, slow: float = 10.0) -> tuple[Any, float]:
    """The fastest of `repeat` warm runs (after one warm-up); slow runs are not repeated."""
    out = fn()
    fastest = float("inf")
    for _ in range(repeat):
        start = time.perf_counter()
        out = fn()
        fastest = min(fastest, time.perf_counter() - start)
        if fastest > slow:
            break
    return out, fastest


def once(fn: Callable[[], Any]) -> tuple[Any, float]:
    start = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - start


def budgeted_subset(subset, anchors, pos, k, budget=60.0, batch=100):
    """A per-candidate library route in batches; None when the time budget runs out."""
    out = np.empty(len(pos), dtype=bool)
    start = time.perf_counter()
    for i in range(0, len(pos), batch):
        out[i : i + batch] = subset(anchors, pos[i : i + batch], k)
        if time.perf_counter() - start > budget:
            return None
    return out


# -- the benchmark ------------------------------------------------------------


def run_queries(g, libs, fwd, bwd, anchor_sets, cand_sets, ks, args, rows, direction):
    for a_label, anchors in anchor_sets.items():
        a_ids = g.ids[anchors]
        start = time.perf_counter()
        prepared = g.prepare_anchors(a_ids, direction="out")
        prepare_s = time.perf_counter() - start
        edge_share = float(np.diff(g.in_csr.indptr)[anchors].sum()) / g.out_csr.nnz
        print(
            f"\nanchors {a_label}: {int(anchors.sum()):,} nodes "
            f"({anchors.mean():.3%} of nodes, {edge_share:.2%} of edges); "
            f"prepare {prepare_s * 1e3:.0f} ms",
            flush=True,
        )
        for c_label, cand in cand_sets.items():
            pos = np.flatnonzero(cand).astype(np.int64)
            c_ids = g.ids[pos]
            for k in ks:
                base = {
                    "direction": direction,
                    "anchors": a_label,
                    "n_anchors": int(anchors.sum()),
                    "edge_share": edge_share,
                    "candidates": c_label,
                    "n_candidates": len(pos),
                    "k": k,
                }
                result, t_spd = best(
                    lambda: g.has_within(anchors, k, candidates=cand, direction="out"), args.repeat
                )
                truth = result.to_numpy()
                plan = result.attrs["plan"]
                base["exposed"] = int(truth.sum())
                timings: dict[str, float] = {}
                rows.append(
                    base
                    | {
                        "route": "spiderpandas",
                        "query_s": t_spd,
                        "plan": f"{plan.final.strategy} h={plan.final.backward_hops}",
                    }
                )
                timings["spiderpandas"] = t_spd
                answer, t_prep = best(lambda: prepared.has_within(k, candidates=c_ids), args.repeat)
                assert np.array_equal(answer.to_numpy(), truth), "prepared"
                rows.append(base | {"route": "spiderpandas prepared", "query_s": t_prep})

                hand = {}
                for h in range(k + 1):
                    out, t = best(lambda h=h: hand_split(fwd, bwd, anchors, pos, k, h), args.repeat)
                    assert np.array_equal(out, truth), f"hand h={h}"
                    hand[h] = t
                    rows.append(base | {"route": f"hand h={h}", "query_s": t})
                # The same split with its labels computed once, as prepare_anchors does.
                prepared_hand = {}
                for h in range(k + 1):
                    label = backward_labels(bwd.indptr, bwd.indices, anchors, h)
                    out, t = best(
                        lambda h=h, label=label: forward_hits(
                            fwd.indptr, fwd.indices, label, pos, k - h
                        ),
                        args.repeat,
                    )
                    assert np.array_equal(out, truth), f"hand prepared h={h}"
                    prepared_hand[h] = t
                    rows.append(base | {"route": f"hand prepared h={h}", "query_s": t})
                hp_best = min(prepared_hand, key=prepared_hand.get)
                h_best = min(hand, key=hand.get)
                timings["hand (best split in hindsight)"] = hand[h_best]
                timings["hand h=0 (per candidate)"] = hand[0]
                timings["hand h=k (from anchors)"] = hand[k]

                if k <= 3:
                    out, t = once(lambda: budgeted_subset(libs.igraph_subset, anchors, pos, k))
                    if out is not None:
                        assert np.array_equal(out, truth), "igraph"
                        rows.append(base | {"route": "igraph per-candidate", "query_s": t})
                        timings["igraph per-candidate"] = t
                    else:
                        rows.append(base | {"route": "igraph per-candidate", "query_s": np.nan})
                out, t = once(lambda: libs.scipy_distance(anchors, limit=k)[pos] >= 0)
                assert np.array_equal(out, truth), "scipy"
                rows.append(base | {"route": "scipy dijkstra, depth-limited", "query_s": t})
                timings["scipy dijkstra, depth-limited"] = t

                others = {r: v for r, v in timings.items() if r != "spiderpandas"}
                fastest = min(others, key=others.get)
                print(
                    f"  {c_label} ({len(pos):,}), k={k}: exposed {int(truth.sum()):,}; "
                    f"spiderpandas {t_spd * 1e3:.2f} ms [{plan.final.strategy} "
                    f"h={plan.final.backward_hops}], prepared {t_prep * 1e3:.2f} ms "
                    f"(hand prepared best h={hp_best} {prepared_hand[hp_best] * 1e3:.2f} ms); "
                    f"hand best h={h_best} {hand[h_best] * 1e3:.2f} ms "
                    f"(h=0 {hand[0] * 1e3:.2f}, h=k {hand[k] * 1e3:.2f}); "
                    f"fastest other: {fastest} {others[fastest] * 1e3:.2f} ms "
                    f"-> {others[fastest] / t_spd:.2f}x",
                    flush=True,
                )


def run_updates(raw_pairs, g, src, dst, anchors, cand, args, rows, direction):
    """One update-then-query cycle per system, for growing batches of new edges."""
    import igraph as ig

    n = g.n_nodes
    k = 3
    pos = np.flatnonzero(cand).astype(np.int64)
    rng = np.random.default_rng(args.seed + 1)
    degree = np.bincount(dst, minlength=n) + 1.0
    degree /= degree.sum()
    ids = g.ids.to_numpy()
    nodes = pd.DataFrame({"id": ids})
    print(f"\nupdates: {len(src):,} edges, query = reach within {k} hops, {len(pos):,} candidates")
    for batch in (1, 100, 10_000, 100_000):
        new_src = rng.integers(n, size=batch)
        new_dst = rng.choice(n, size=batch, p=degree)
        if direction == "both":
            new_src, new_dst = (
                np.concatenate([new_src, new_dst]),
                np.concatenate([new_dst, new_src]),
            )
        new_pairs = pd.DataFrame({"src": ids[new_src], "dst": ids[new_dst]})
        base = {"direction": direction, "workload": "update", "batch": batch, "k": k}

        # spiderpandas: concatenate, rebuild, first query (which pays for lazy per-graph state).
        start = time.perf_counter()
        table = pd.concat([raw_pairs, new_pairs], ignore_index=True)
        g2 = spd.Graph.from_pandas(table, nodes)
        rebuild = time.perf_counter() - start
        start = time.perf_counter()
        truth = g2.has_within(anchors, k, candidates=cand, direction="out").to_numpy()
        first = time.perf_counter() - start
        start = time.perf_counter()
        g2.has_within(anchors, k, candidates=cand, direction="out")
        warm = time.perf_counter() - start
        rows.append(base | {"route": "spiderpandas", "update_s": rebuild, "first_query_s": first})
        rows.append(base | {"route": "spiderpandas warm", "query_s": warm})

        # hand-rolled: rebuild both CSRs, then the best-in-hindsight split.
        all_src = np.concatenate([src, new_src])
        all_dst = np.concatenate([dst, new_dst])
        start = time.perf_counter()
        fwd2, bwd2 = csr_pair(all_src, all_dst, n)
        hand_rebuild = time.perf_counter() - start
        costs = {}
        for h in range(k + 1):
            out, t = best(lambda h=h: hand_split(fwd2, bwd2, anchors, pos, k, h), 2)
            costs[h] = t
        hand_query = min(costs.values())
        rows.append(
            base
            | {"route": "hand-rolled CSR", "update_s": hand_rebuild, "first_query_s": hand_query}
        )

        # igraph: incremental add_edges (the base graph is rebuilt per batch to stay comparable).
        G = ig.Graph(n=n, edges=np.column_stack([src, dst]), directed=True)
        start = time.perf_counter()
        G.add_edges(np.column_stack([new_src, new_dst]).tolist())
        add = time.perf_counter() - start

        def igraph_subset(a, p, kk):
            balls = G.neighborhood(p.tolist(), order=kk, mode="out")
            return np.array([bool(a[ball].any()) for ball in balls])

        out, iq = once(lambda: budgeted_subset(igraph_subset, anchors, pos, k))
        if out is not None:
            assert np.array_equal(out, truth), "igraph update"
        rows.append(base | {"route": "igraph incremental", "update_s": add, "first_query_s": iq})
        print(
            f"  +{batch:,} edges: spiderpandas rebuild {rebuild:.2f} s + first query "
            f"{first * 1e3:.1f} ms (warm {warm * 1e3:.1f} ms); hand-rolled rebuild "
            f"{hand_rebuild:.2f} s + {hand_query * 1e3:.1f} ms; igraph add {add * 1e3:.1f} ms "
            f"+ query {iq * 1e3:.0f} ms",
            flush=True,
        )


def export_for_kuzu(out: Path, g, src, dst, anchors, cand_sets) -> None:
    """Write the graph, anchors, candidates and spiderpandas' answers for bench_kuzu_memory.py."""
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"src": src, "dst": dst}).to_csv(out / "edges.csv", index=False, header=False)
    pd.DataFrame({"id": np.arange(g.n_nodes), "anchor": anchors}).to_csv(
        out / "nodes.csv", index=False, header=False
    )
    for label, cand in cand_sets.items():
        np.save(out / f"cands_{label}.npy", np.flatnonzero(cand))
        for k in (2, 3, 4):
            truth = g.has_within(anchors, k, candidates=cand, direction="out").to_numpy()
            np.save(out / f"truth_{label}_k{k}.npy", truth)
    print(f"exported to {out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--conceptnet", type=Path, required=True)
    parser.add_argument("--direction", choices=["both", "out"], default="both")
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--updates", action="store_true")
    parser.add_argument("--export", type=Path, help="write a bundle for bench_kuzu_memory.py")
    parser.add_argument("--csv", help="write all measurements to this path")
    args = parser.parse_args()

    raw = load_conceptnet(args.conceptnet)
    sets = semantic_sets(raw)
    g, src, dst, pairs = build_graph(raw, args.direction)
    n = g.n_nodes
    print(
        f"conceptnet en ({args.direction}): {n:,} nodes, {g.out_csr.nnz:,} edges; "
        f"branching factor {g.stats.branching_factor:.1f}; mean degree "
        f"{g.out_csr.nnz / n:.1f}",
        flush=True,
    )
    in_graph = set(g.ids)
    hazards = g.ids.isin(sets["hazards"] & in_graph)
    household = g.ids.isin(sets["household"] & in_graph)
    located = g.ids.isin(sets["located"] & in_graph)
    print(
        f"hazards {hazards.sum():,}; household objects {household.sum():,}; "
        f"located objects {located.sum():,}",
        flush=True,
    )

    rng = np.random.default_rng(args.seed)
    sample = np.zeros(n, dtype=bool)
    sample[rng.choice(np.flatnonzero(located), min(1_000, located.sum()), replace=False)] = True
    random1k = np.zeros(n, dtype=bool)
    random1k[rng.choice(n, 1_000, replace=False)] = True
    anchor_sets = {
        "hazards (semantic)": hazards,
        f"uniform, same size ({hazards.sum():,})": choose_anchors(
            g, "uniform", int(hazards.sum()), rng
        ),
        f"hubs, same size ({hazards.sum():,})": choose_anchors(g, "hubs", int(hazards.sum()), rng),
    }
    cand_sets = {
        f"household objects ({household.sum():,})": household,
        "located objects, sample (1,000)": sample,
        "random nodes (1,000)": random1k,
        f"all located objects ({located.sum():,})": located,
    }

    # Compile the kernels before anything is timed.
    warm_f, warm_b = csr_pair(np.array([0, 1]), np.array([1, 2]), 3)
    hand_split(warm_f, warm_b, np.array([False, False, True]), np.array([0, 1]), 2, 1)
    libs = Libraries(src, dst, n, 0, ["igraph", "scipy"])
    g.has_within(hazards, 2, candidates=sample)
    g.prepare_anchors(g.ids[hazards]).has_within(2, candidates=g.ids[:5])

    rows: list[dict[str, Any]] = []
    fwd, bwd = csr_pair(src, dst, n)
    run_queries(g, libs, fwd, bwd, anchor_sets, cand_sets, args.ks, args, rows, args.direction)
    if args.updates:
        run_updates(pairs, g, src, dst, hazards, sample, args, rows, args.direction)
    if args.export:
        export_for_kuzu(
            args.export, g, src, dst, hazards, {"household": household, "random": random1k}
        )
    if args.csv:
        pd.DataFrame(rows).to_csv(args.csv, index=False)


if __name__ == "__main__":
    main()
