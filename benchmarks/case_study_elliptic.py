"""Case study: do hop features help detect illicit Bitcoin transactions?

Uses the Elliptic dataset (Weber et al., 2019): 203,769 transactions in 49
time steps, 234,355 directed payment flows, 4,545 labeled illicit and 42,019
labeled licit. The dataset is not distributed with spiderpandas; download it
from Kaggle and pass its folder with ``--data-dir``.

No edge in Elliptic crosses time steps, so under the usual temporal split test
transactions cannot reach any training label and label-based graph features
would be empty. The protocol therefore models the situation a fraud team is
in: some labels are already known when the rest are scored.

1. In every time step, a random share ``--reveal`` of the labeled transactions
   is *revealed*; those labels become the anchors. The hidden labeled
   transactions are the rows to predict, and a hidden transaction's own label
   never enters any feature.
2. Hop features are computed from revealed labels only: distance, reach within
   1-3 hops and the number of anchors within 1-3 hops, to known illicit and to
   known licit transactions, following payments forward and backward.
3. A gradient-boosted classifier is trained on hidden transactions of time
   steps 1-34 and evaluated on hidden transactions of steps 35-49, with and
   without the hop features, on the local features (LF) and on all features
   (AF) of the original paper. The time step itself is not a feature.

Reported: illicit-class F1 at a 0.5 threshold and average precision (PR-AUC),
mean and standard deviation over ``--seeds`` random reveals.

Usage::

    uv sync --extra fast --group bench
    uv run python benchmarks/case_study_elliptic.py --data-dir PATH/elliptic_bitcoin_dataset
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, f1_score

import spiderpandas as spd

LAST_TRAIN_STEP = 34
N_LOCAL = 93  # local features follow the id and time-step columns


def load(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    path = data_dir / "elliptic_txs_features.csv"
    n_columns = len(pd.read_csv(path, header=None, nrows=1).columns)
    names = ["txId", "step", *[f"f{i}" for i in range(n_columns - 2)]]
    # Transaction ids exceed 2**24, so they must not pass through float32.
    dtypes = {name: np.float32 for name in names[2:]} | {"txId": np.int64, "step": np.int64}
    # copy() consolidates the per-column blocks read_csv produces.
    features = pd.read_csv(path, header=None, names=names, dtype=dtypes).copy()
    classes = pd.read_csv(data_dir / "elliptic_txs_classes.csv")
    label = classes.set_index("txId")["class"].map({"1": 1, "2": 0, "unknown": -1})
    nodes = features.assign(label=label.reindex(features["txId"]).to_numpy())
    edges = pd.read_csv(data_dir / "elliptic_txs_edgelist.csv")
    edges.columns = ["src", "dst"]
    return nodes, edges


def hop_features(g: spd.Graph, illicit: np.ndarray, licit: np.ndarray) -> pd.DataFrame:
    frames = []
    for direction in ("out", "in"):
        frame = g.features(
            {f"illicit_{direction}": illicit, f"licit_{direction}": licit},
            ks=[1, 2, 3],
            counts=True,
            direction=direction,
        )
        frames.append(frame)
    hops = pd.concat(frames, axis=1)
    # Distances are nullable; the classifier handles missing values natively.
    return hops.astype({c: "float32" for c in hops.columns if c.endswith("_distance")})


def evaluate(train: pd.DataFrame, test: pd.DataFrame, columns: list[str], seed: int) -> dict:
    model = HistGradientBoostingClassifier(random_state=seed)
    model.fit(train[columns], train["label"])
    score = model.predict_proba(test[columns])[:, 1]
    return {
        "f1": f1_score(test["label"], score >= 0.5),
        "pr_auc": average_precision_score(test["label"], score),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--reveal", type=float, nargs="+", default=[0.25, 0.5, 0.75])
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--csv", help="write per-seed results to this path")
    args = parser.parse_args()

    start = time.perf_counter()
    nodes, edges = load(args.data_dir)
    print(f"loaded in {time.perf_counter() - start:.1f}s: {len(nodes):,} transactions")
    start = time.perf_counter()
    g = spd.Graph.from_pandas(edges, nodes[["txId", "step", "label"]], id="txId")
    print(f"{g}; built in {time.perf_counter() - start:.2f}s")

    raw = nodes.set_index("txId").loc[g.ids]
    local = [f"f{i}" for i in range(N_LOCAL)]
    everything = [c for c in raw.columns if c.startswith("f")]
    labeled = raw["label"].to_numpy() >= 0

    rows = []
    for reveal in args.reveal:
        for seed in range(args.seeds):
            rng = np.random.default_rng(seed)
            revealed = labeled & (rng.random(len(raw)) < reveal)
            illicit = revealed & (raw["label"].to_numpy() == 1)
            licit = revealed & (raw["label"].to_numpy() == 0)

            start = time.perf_counter()
            hops = hop_features(g, illicit, licit)
            hop_seconds = time.perf_counter() - start

            table = pd.concat([raw, hops.set_axis(raw.index)], axis=1)
            hidden = table[labeled & ~revealed]
            train = hidden[hidden["step"] <= LAST_TRAIN_STEP]
            test = hidden[hidden["step"] > LAST_TRAIN_STEP]
            hop_columns = list(hops.columns)

            for name, base in (("LF", local), ("AF", everything)):
                for with_hops in (False, True):
                    columns = base + hop_columns if with_hops else base
                    metrics = evaluate(train, test, columns, seed)
                    rows.append(
                        {
                            "reveal": reveal,
                            "seed": seed,
                            "features": name + (" + hops" if with_hops else ""),
                            "train_rows": len(train),
                            "test_rows": len(test),
                            "test_illicit": int(test["label"].sum()),
                            "hop_seconds": hop_seconds,
                            **metrics,
                        }
                    )
            print(
                f"reveal {reveal:.0%} seed {seed}: hop features in {hop_seconds:.2f}s, "
                f"{len(train):,} train / {len(test):,} test rows",
                flush=True,
            )

    results = pd.DataFrame(rows)
    if args.csv:
        results.to_csv(args.csv, index=False)
    summary = results.groupby(["reveal", "features"])[["f1", "pr_auc"]].agg(["mean", "std"])
    with pd.option_context("display.width", 200):
        print("\nillicit F1 and PR-AUC on time steps 35-49 (mean, std over seeds)")
        print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
