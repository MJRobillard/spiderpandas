"""Embedded graph database baseline for bench_memory_graph.py: Kuzu.

Kuzu ships wheels for CPython 3.12 only at the time of writing, so this runs
in its own environment on a bundle written by ``bench_memory_graph.py
--export DIR``, and checks every answer against spiderpandas' stored in the
bundle. Two formulations, both with Kuzu's BFS-based ``SHORTEST`` recursive
joins (the best a database can do; the default trail semantics enumerate
every walk):

``kuzu forward``   from each candidate to any anchor within k hops
``kuzu backward``  from the anchors to the candidates

Usage::

    python3 -m venv /tmp/kuzuenv && /tmp/kuzuenv/bin/pip install kuzu numpy pandas
    /tmp/kuzuenv/bin/python benchmarks/bench_kuzu_memory.py DIR [--timeout-s 120]
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
import time
from pathlib import Path

import kuzu
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()

    tmp = Path(tempfile.mkdtemp())
    try:
        db = kuzu.Database(str(tmp / "db"), buffer_pool_size=8 * 1024**3)
        conn = kuzu.Connection(db, num_threads=1)
        conn.execute("CREATE NODE TABLE C(id INT64, anchor BOOL, PRIMARY KEY(id))")
        conn.execute("CREATE REL TABLE E(FROM C TO C)")
        start = time.perf_counter()
        conn.execute(f"COPY C FROM '{args.bundle / 'nodes.csv'}'")
        conn.execute(f"COPY E FROM '{args.bundle / 'edges.csv'}'")
        print(f"load {time.perf_counter() - start:.1f} s", flush=True)
        conn.set_query_timeout(int(args.timeout_s * 1000))

        for cands_file in sorted(args.bundle.glob("cands_*.npy")):
            label = cands_file.stem.removeprefix("cands_")
            cands = np.load(cands_file).tolist()
            for k in (2, 3, 4):
                truth = np.load(args.bundle / f"truth_{label}_k{k}.npy")
                expected = {c for c, t in zip(cands, truth, strict=True) if t}
                queries = {
                    "kuzu forward": (
                        "MATCH (a:C)-[:E* SHORTEST 1.." + str(k) + "]->(b:C) "
                        "WHERE a.id IN $c AND b.anchor RETURN DISTINCT a.id"
                    ),
                    "kuzu backward": (
                        "MATCH (b:C)<-[:E* SHORTEST 1.." + str(k) + "]-(a:C) "
                        "WHERE b.anchor AND a.id IN $c RETURN DISTINCT a.id"
                    ),
                }
                for route, query in queries.items():
                    best = float("inf")
                    answer: set[int] | None = None
                    try:
                        for _ in range(args.repeat):
                            start = time.perf_counter()
                            res = conn.execute(query, {"c": cands})
                            got = {row[0] for row in res}
                            best = min(best, time.perf_counter() - start)
                            answer = got
                            if best > 10:
                                break
                    except RuntimeError as e:
                        print(f"  {label} k={k} {route}: {e}", flush=True)
                        continue
                    # A candidate that is itself an anchor is within 0 hops; the path query
                    # excludes it, so add those before comparing.
                    self_hits = {
                        row[0]
                        for row in conn.execute(
                            "MATCH (a:C) WHERE a.id IN $c AND a.anchor RETURN a.id", {"c": cands}
                        )
                    }
                    ok = (answer | self_hits) == expected
                    print(
                        f"  {label} k={k} {route}: {best * 1e3:.1f} ms "
                        f"({'matches' if ok else 'DIFFERS from'} spiderpandas)",
                        flush=True,
                    )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
