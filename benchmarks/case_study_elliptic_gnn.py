"""Case study: spiderpandas hop features as inputs to graph neural networks.

Extends ``case_study_elliptic.py`` with graph neural networks, on the same
Elliptic data and the same partial-label protocol: in every time step a random
share ``--reveal`` of the labeled transactions is revealed and becomes the
anchors, models train on hidden transactions of time steps 1-34 and are tested
on hidden transactions of steps 35-49, and no hidden label enters any input.

Models, each on the 165 original features (AF) and with extra inputs:

- ``gbdt``: scikit-learn's ``HistGradientBoostingClassifier``, as in the
  original case study.
- ``gcn``: two-layer GCN on the undirected graph, the architecture of Weber et
  al. (2019).
- ``sage``: two-layer GraphSAGE with mean aggregation, undirected.
- ``dirsage``: two-layer GraphSAGE that aggregates in-neighbors and
  out-neighbors with separate weights (Rossi et al., 2023), so it can tell
  payers from payees as the hop features do.

Inputs:

- ``AF``: original features only.
- ``AF + labels``: the revealed labels as two indicator columns, known illicit
  and known licit, zero elsewhere ("label as input", Wang et al., 2021). This
  is the standard way to give a GNN the labels that are already known; the
  network has to learn from them by message passing. For ``gbdt`` the
  columns are always zero on hidden rows, so the input is skipped.
- ``AF + hops``: the 28 spiderpandas hop features of the original case study.

The training rows of time steps 1-34 are split once per seed into 85% for
fitting and 15% for validation. GNNs stop early on validation PR-AUC, and
every model's F1 threshold is the one that maximizes validation F1. GNNs are
regularized by weight decay; dropout is off by default (``--dropout``) because
on CPU drawing its masks costs a third of a training step.

Reported: illicit-class PR-AUC and F1 on time steps 35-49, mean and standard
deviation over ``--seeds`` random reveals, and the seconds spent computing hop
features and training each model.

Usage::

    uv sync --extra fast --group bench --group gnn
    uv run python benchmarks/case_study_elliptic_gnn.py --data-dir PATH/elliptic_bitcoin_dataset
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve
from torch import nn
from torch_geometric.nn import GCNConv, SAGEConv
from torch_geometric.utils import to_undirected

import spiderpandas as spd
from case_study_elliptic import LAST_TRAIN_STEP, hop_features, load

VALIDATION_SHARE = 0.15


class GCN(nn.Module):
    def __init__(self, n_in: int, hidden: int, layers: int, dropout: float) -> None:
        super().__init__()
        sizes = [n_in] + [hidden] * layers
        self.convs = nn.ModuleList(
            GCNConv(a, b, cached=True) for a, b in zip(sizes, sizes[1:], strict=False)
        )
        self.out = nn.Linear(hidden, 1)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edges: dict[str, torch.Tensor]) -> torch.Tensor:
        for conv in self.convs:
            x = conv(x, edges["undirected"]).relu()
            if self.dropout:
                x = nn.functional.dropout(x, self.dropout, self.training)
        return self.out(x).squeeze(-1)


class SAGE(nn.Module):
    def __init__(self, n_in: int, hidden: int, layers: int, dropout: float) -> None:
        super().__init__()
        sizes = [n_in] + [hidden] * layers
        self.convs = nn.ModuleList(SAGEConv(a, b) for a, b in zip(sizes, sizes[1:], strict=False))
        self.out = nn.Linear(hidden, 1)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edges: dict[str, torch.Tensor]) -> torch.Tensor:
        for conv in self.convs:
            x = conv(x, edges["undirected"]).relu()
            if self.dropout:
                x = nn.functional.dropout(x, self.dropout, self.training)
        return self.out(x).squeeze(-1)


class DirSAGE(nn.Module):
    """GraphSAGE with separate weights for in-neighbors and out-neighbors."""

    def __init__(self, n_in: int, hidden: int, layers: int, dropout: float) -> None:
        super().__init__()
        sizes = [n_in] + [hidden] * layers
        # A PyG edge (j, i) sends j's message to i: "in" aggregates over payers,
        # and the reversed edges aggregate over payees.
        self.ins = nn.ModuleList(SAGEConv(a, b) for a, b in zip(sizes, sizes[1:], strict=False))
        self.outs = nn.ModuleList(
            SAGEConv(a, b, root_weight=False) for a, b in zip(sizes, sizes[1:], strict=False)
        )
        self.out = nn.Linear(hidden, 1)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edges: dict[str, torch.Tensor]) -> torch.Tensor:
        for conv_in, conv_out in zip(self.ins, self.outs, strict=True):
            x = (conv_in(x, edges["forward"]) + conv_out(x, edges["reverse"])).relu()
            if self.dropout:
                x = nn.functional.dropout(x, self.dropout, self.training)
        return self.out(x).squeeze(-1)


ARCHITECTURES = {"gcn": GCN, "sage": SAGE, "dirsage": DirSAGE}


def best_threshold(y: np.ndarray, score: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y, score)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def metrics(y_val, val_score, y_test, test_score) -> dict:
    threshold = best_threshold(y_val, val_score)
    return {
        "pr_auc": average_precision_score(y_test, test_score),
        "f1": f1_score(y_test, test_score >= threshold),
        "val_pr_auc": average_precision_score(y_val, val_score),
    }


def gnn_inputs(raw: pd.DataFrame, hops: pd.DataFrame | None, labels: np.ndarray | None):
    """Standardized node inputs; every column is known for every node, labeled or not."""
    blocks = [raw.to_numpy(np.float32)]
    if labels is not None:
        blocks.append(labels.astype(np.float32))
    if hops is not None:
        distance = [c for c in hops.columns if c.endswith("_distance")]
        reached = hops[distance].notna().to_numpy(np.float32)
        # Unreached nodes sit one hop past the farthest reached node.
        far = np.nanmax(hops[distance].to_numpy(np.float32)) + 1
        hop_values = hops.astype("float32").fillna(far).to_numpy(np.float32)
        blocks += [np.log1p(hop_values), reached]
    x = np.concatenate(blocks, axis=1)
    x = (x - x.mean(0)) / np.maximum(x.std(0), 1e-6)
    return torch.from_numpy(x)


def train_gnn(arch, x, edges, y, fit, val, test, args, seed: int) -> tuple[dict, int]:
    torch.manual_seed(seed)
    model = ARCHITECTURES[arch](x.shape[1], args.hidden, args.layers, args.dropout)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    target = torch.from_numpy(y[fit].astype(np.float32))
    best, best_state, best_epoch = -1.0, None, 0
    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(x, edges)
        if args.dropout > 0:
            model.eval()
            with torch.no_grad():
                score = model(x, edges)[val].numpy()
        else:
            # Without dropout the training pass is the evaluation pass, for the
            # parameters before this step: score them and save them before stepping.
            score = logits[val].detach().numpy()
        ap = average_precision_score(y[val], score)
        if ap > best:
            best, best_epoch = ap, epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= args.patience:
            break
        loss = nn.functional.binary_cross_entropy_with_logits(logits[fit], target)
        loss.backward()
        optimizer.step()
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        score = torch.sigmoid(model(x, edges)).numpy()
    return metrics(y[val], score[val], y[test], score[test]), best_epoch


def train_gbdt(table: pd.DataFrame, columns, y, fit, val, test, seed: int) -> dict:
    model = HistGradientBoostingClassifier(random_state=seed)
    model.fit(table.iloc[fit][columns], y[fit])
    score = model.predict_proba(table[columns])[:, 1]
    return metrics(y[val], score[val], y[test], score[test])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--reveal", type=float, nargs="+", default=[0.25, 0.5, 0.75])
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument(
        "--models", nargs="+", default=["gbdt", *ARCHITECTURES], choices=["gbdt", *ARCHITECTURES]
    )
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--csv", help="write per-seed results to this path")
    args = parser.parse_args()

    nodes, edges = load(args.data_dir)
    g = spd.Graph.from_pandas(edges, nodes[["txId", "step", "label"]], id="txId")
    print(g)
    raw = nodes.set_index("txId").loc[g.ids]
    features = raw[[c for c in raw.columns if c.startswith("f")]]
    label = raw["label"].to_numpy()
    step = raw["step"].to_numpy()
    labeled = label >= 0

    # Edges in spiderpandas' positional order, which is the row order of raw.
    position = pd.Series(np.arange(len(raw)), index=raw.index)
    forward = torch.from_numpy(
        np.stack([position[edges["src"]].to_numpy(), position[edges["dst"]].to_numpy()])
    )
    edge_sets = {
        "forward": forward,
        "reverse": forward.flip(0),
        "undirected": to_undirected(forward, num_nodes=len(raw)),
    }

    rows = []
    for reveal in args.reveal:
        for seed in range(args.seeds):
            # The same reveal as case_study_elliptic.py for the same seed.
            rng = np.random.default_rng(seed)
            revealed = labeled & (rng.random(len(raw)) < reveal)
            illicit, licit = revealed & (label == 1), revealed & (label == 0)
            hidden = labeled & ~revealed
            train = np.flatnonzero(hidden & (step <= LAST_TRAIN_STEP))
            test = np.flatnonzero(hidden & (step > LAST_TRAIN_STEP))
            train = np.random.default_rng(seed + 1000).permutation(train)
            n_val = int(len(train) * VALIDATION_SHARE)
            val, fit = train[:n_val], train[n_val:]

            start = time.perf_counter()
            hops = hop_features(g, illicit, licit).set_axis(raw.index)
            hop_seconds = time.perf_counter() - start
            known = np.stack([illicit, licit], axis=1)

            inputs = {"AF": (None, None), "AF + labels": (None, known), "AF + hops": (hops, None)}
            for model_name in args.models:
                for input_name, (hop_block, label_block) in inputs.items():
                    start = time.perf_counter()
                    best_epoch = None
                    if model_name == "gbdt":
                        if label_block is not None:
                            continue
                        table = (
                            features
                            if hop_block is None
                            else pd.concat([features, hop_block], axis=1)
                        )
                        result = train_gbdt(table, list(table.columns), label, fit, val, test, seed)
                    else:
                        x = gnn_inputs(features, hop_block, label_block)
                        result, best_epoch = train_gnn(
                            model_name, x, edge_sets, label, fit, val, test, args, seed
                        )
                    rows.append(
                        {
                            "reveal": reveal,
                            "seed": seed,
                            "model": model_name,
                            "inputs": input_name,
                            "layers": None if model_name == "gbdt" else args.layers,
                            "fit_rows": len(fit),
                            "test_rows": len(test),
                            "hop_seconds": hop_seconds if hop_block is not None else 0.0,
                            "train_seconds": time.perf_counter() - start,
                            "best_epoch": best_epoch,
                            **result,
                        }
                    )
                    last = rows[-1]
                    print(
                        f"reveal {reveal:.0%} seed {seed} {model_name:8} {input_name:12} "
                        f"PR-AUC {last['pr_auc']:.3f} F1 {last['f1']:.3f} "
                        f"({last['train_seconds']:.1f}s)",
                        flush=True,
                    )

    results = pd.DataFrame(rows)
    if args.csv:
        results.to_csv(args.csv, index=False)
    summary = results.groupby(["reveal", "model", "inputs"], sort=False)[
        ["pr_auc", "f1", "train_seconds"]
    ].agg(["mean", "std"])
    with pd.option_context("display.width", 200):
        print("\nillicit PR-AUC and F1 on time steps 35-49 (mean, std over seeds)")
        print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
