"""HGT baseline for Twibot-20, Twibot-22, MGTAB."""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch_geometric.data import HeteroData
from torch_geometric.loader import NeighborLoader
from torch_geometric.nn import HGTConv


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_metrics(pred, y):
    return {
        "acc":       accuracy_score(y, pred),
        "macro_f1":  f1_score(y, pred, average="macro", zero_division=0),
        "f1_bot":    f1_score(y, pred, pos_label=1, zero_division=0),
        "precision": precision_score(y, pred, pos_label=1, zero_division=0),
        "recall":    recall_score(y, pred, pos_label=1, zero_division=0),
    }


def standardize(x: torch.Tensor, train_idx: torch.Tensor) -> torch.Tensor:
    mu  = x[train_idx.cpu()].mean(0, keepdim=True)
    std = x[train_idx.cpu()].std(0, keepdim=True).clamp(min=1e-7)
    return (x - mu) / std


def build_hetero_graph(edge_index: torch.Tensor, edge_type: torch.Tensor,
                       num_nodes: int, type_names: list[str], device: str) -> HeteroData:
    graph = HeteroData()
    graph["user"].num_nodes = num_nodes
    for t, name in enumerate(type_names):
        mask = edge_type == t
        graph["user", name, "user"].edge_index = edge_index[:, mask].contiguous().to(device)
    return graph


# ---------------------------------------------------------------------------
# Dataset loaders
# ---------------------------------------------------------------------------

def load_twibot(data_root: str, dataset_name: str, device: str):
    root = Path(data_root) / dataset_name / "processed_data"
    load = lambda name: torch.load(root / name, weights_only=False)

    des       = load("des_tensor.pt").float()
    tweet     = load("tweets_tensor.pt").float()
    num_prop  = load("num_properties_tensor.pt").float()
    cat_prop  = load("cat_properties_tensor.pt").float()
    labels    = load("label.pt").long()
    edge_index = load("edge_index.pt").long().contiguous()
    edge_type  = load("edge_type.pt").long()
    train_idx  = load("train_idx.pt").long()
    val_idx    = load("val_idx.pt").long()
    test_idx   = load("test_idx.pt").long()

    num_prop = standardize(num_prop, train_idx)
    cat_prop = standardize(cat_prop, train_idx)
    feat = torch.cat([des, tweet, num_prop, cat_prop], dim=-1)

    graph = build_hetero_graph(edge_index, edge_type, des.size(0),
                               ["follower", "following"], device)

    labels    = labels.to(device)
    train_idx = train_idx.to(device)
    val_idx   = val_idx.to(device)
    test_idx  = test_idx.to(device)

    print(f"[{dataset_name}] nodes={des.size(0)} feat_dim={feat.size(-1)} "
          f"train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}")
    return feat, labels, graph, train_idx, val_idx, test_idx


def load_mgtab(mgtab_root: str, seed: int, device: str):
    root = Path(mgtab_root) / "MGTAB"
    load = lambda name: torch.load(root / name, weights_only=False)

    feat      = load("features.pt").float()
    labels    = load("labels_bot.pt").long()
    edge_index = load("edge_index.pt").long()
    edge_type  = load("edge_type.pt").long()
    num_nodes  = feat.size(0)

    rng = np.random.RandomState(seed)
    shuffled = rng.permutation(num_nodes)
    train_idx = torch.from_numpy(shuffled[:int(0.7 * num_nodes)]).long()
    val_idx   = torch.from_numpy(shuffled[int(0.7 * num_nodes):int(0.9 * num_nodes)]).long()
    test_idx  = torch.from_numpy(shuffled[int(0.9 * num_nodes):]).long()

    feat = standardize(feat, train_idx)

    graph = build_hetero_graph(edge_index, edge_type, num_nodes,
                               ["followers", "friends"], device)

    labels    = labels.to(device)
    train_idx = train_idx.to(device)
    val_idx   = val_idx.to(device)
    test_idx  = test_idx.to(device)

    print(f"[MGTAB seed={seed}] nodes={num_nodes} feat_dim={feat.size(-1)} "
          f"train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}")
    return feat, labels, graph, train_idx, val_idx, test_idx


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class HGTBot(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, num_layers: int,
                 dropout: float, metadata: tuple, num_heads: int = 4):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.convs = nn.ModuleList([
            HGTConv(hidden_dim, hidden_dim, metadata=metadata, heads=num_heads)
            for _ in range(num_layers)
        ])
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 2),
        )

    def forward(self, x_dict: dict, edge_index_dict: dict) -> torch.Tensor:
        x_dict = {"user": self.input_proj(x_dict["user"])}
        for conv in self.convs:
            out = conv(x_dict, edge_index_dict)
            x_dict = {"user": F.gelu(out["user"])}
        return self.classifier(self.dropout(x_dict["user"]))


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def make_loaders(graph, train_idx, val_idx, test_idx, num_neighbors, batch_size):
    nn_dict = {et: [num_neighbors] for et in graph.edge_types}
    kwargs = dict(num_neighbors=nn_dict, batch_size=batch_size)
    train_loader = NeighborLoader(graph, input_nodes=("user", train_idx.cpu()),
                                  shuffle=True, **kwargs)
    val_loader   = NeighborLoader(graph, input_nodes=("user", val_idx.cpu()),
                                  shuffle=False, **kwargs)
    test_loader  = NeighborLoader(graph, input_nodes=("user", test_idx.cpu()),
                                  shuffle=False, **kwargs)
    return train_loader, val_loader, test_loader


def run_epoch(model, loader, feat, all_labels, optimizer, criterion, device, train: bool):
    model.train(train)
    all_logits, all_y = [], []
    ctx = torch.enable_grad() if train else torch.no_grad()

    with ctx:
        for batch in loader:
            n_id = batch["user"].n_id
            B    = batch["user"].batch_size

            x      = feat[n_id.cpu()].to(device)
            labels = all_labels[n_id[:B]]

            edge_index_dict = {
                et: batch[et].edge_index.to(device)
                for et in batch.edge_types
            }
            # fill missing edge types with empty
            for et in loader.data.edge_types:
                if et not in edge_index_dict:
                    edge_index_dict[et] = torch.zeros(2, 0, dtype=torch.long, device=device)

            if train:
                optimizer.zero_grad(set_to_none=True)

            logits = model({"user": x}, edge_index_dict)[:B]
            loss   = criterion(logits, labels)

            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            all_logits.append(logits.detach().cpu())
            all_y.append(labels.detach().cpu())

    pred = torch.cat(all_logits).argmax(-1).numpy()
    y    = torch.cat(all_y).numpy()
    return compute_metrics(pred, y)


# ---------------------------------------------------------------------------
# Per-seed run
# ---------------------------------------------------------------------------

def run_one_seed(args, seed: int) -> dict:
    set_seed(seed)

    if args.dataset == "MGTAB":
        feat, labels, graph, train_idx, val_idx, test_idx = \
            load_mgtab(args.mgtab_root, seed, args.device)
    else:
        feat, labels, graph, train_idx, val_idx, test_idx = \
            load_twibot(args.data_root, args.dataset, args.device)

    metadata = (["user"], list(graph.edge_types))
    model = HGTBot(
        in_dim=feat.size(-1),
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        metadata=metadata,
        num_heads=args.num_heads,
    ).to(args.device)
    print(f"  params={sum(p.numel() for p in model.parameters()):,}")

    train_loader, val_loader, test_loader = make_loaders(
        graph, train_idx, val_idx, test_idx, args.num_neighbors, args.batch_size)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)

    best_val_acc = -1.0
    best_state   = None
    best_epoch   = -1
    wait = 0

    for epoch in range(1, args.epochs + 1):
        train_m = run_epoch(model, train_loader, feat, labels, optimizer,
                            criterion, args.device, True)
        val_m   = run_epoch(model, val_loader,   feat, labels, optimizer,
                            criterion, args.device, False)
        test_m  = run_epoch(model, test_loader,  feat, labels, optimizer,
                            criterion, args.device, False)

        print(f"  Epoch {epoch:>4d}  train_acc={train_m['acc']:.4f} | "
              f"val_acc={val_m['acc']:.4f} val_f1={val_m['f1_bot']:.4f} | "
              f"test_acc={test_m['acc']:.4f} test_f1={test_m['f1_bot']:.4f} "
              f"P={test_m['precision']:.4f} R={test_m['recall']:.4f}")

        if val_m["acc"] > best_val_acc + 1e-12:
            best_val_acc = val_m["acc"]
            best_epoch   = epoch
            best_state   = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if args.patience > 0 and wait >= args.patience:
                print(f"  Early stop at epoch {epoch}, best_epoch={best_epoch}")
                break

    model.load_state_dict({k: v.to(args.device) for k, v in best_state.items()})
    test_m = run_epoch(model, test_loader, feat, labels, optimizer,
                       criterion, args.device, False)
    print(f"\n  [Seed {seed}] best_epoch={best_epoch}  "
          f"acc={test_m['acc']:.4f}  f1_bot={test_m['f1_bot']:.4f}  "
          f"macro_f1={test_m['macro_f1']:.4f}  "
          f"P={test_m['precision']:.4f}  R={test_m['recall']:.4f}")
    return test_m


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser("HGT bot detection baseline")
    p.add_argument("--dataset",      choices=["Twibot-20", "Twibot-22", "MGTAB"], required=True)
    p.add_argument("--data_root",    default="/root/DATA")
    p.add_argument("--mgtab_root",   default="/root/MGTAB")
    p.add_argument("--device",       default="cuda")
    p.add_argument("--seeds",        type=int, nargs="+", default=[89, 123, 1234, 3076, 8888])
    p.add_argument("--epochs",       type=int, default=200)
    p.add_argument("--patience",     type=int, default=20)
    p.add_argument("--batch_size",   type=int, default=1024)
    p.add_argument("--num_neighbors",type=int, default=50)
    p.add_argument("--hidden_dim",   type=int, default=256)
    p.add_argument("--num_layers",   type=int, default=2)
    p.add_argument("--num_heads",    type=int, default=4)
    p.add_argument("--dropout",      type=float, default=0.3)
    p.add_argument("--lr",           type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    return p.parse_args()


def main():
    args = parse_args()
    all_results = []

    for seed in args.seeds:
        print(f"\n{'='*60}\nSeed {seed}\n{'='*60}")
        m = run_one_seed(args, seed)
        all_results.append(m)

    print(f"\n{'='*60}")
    print(f"=== {args.dataset}  ({len(args.seeds)} seeds) ===")
    for key in ["acc", "f1_bot", "macro_f1", "precision", "recall"]:
        vals = [r[key] for r in all_results]
        print(f"  {key:<12}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")


if __name__ == "__main__":
    main()
```
