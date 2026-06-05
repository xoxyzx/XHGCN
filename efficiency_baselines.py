"""GCN / GAT / RGCN baselines for efficiency comparison on Twibot-20/22."""
from __future__ import annotations

import argparse
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader
from torch_geometric.nn import GCNConv, GATConv, FastRGCNConv

from dataset import BotDataset


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def metrics(logits, labels):
    pred = logits.argmax(-1).cpu().numpy()
    y = labels.cpu().numpy()
    return {
        "acc":       accuracy_score(y, pred),
        "f1_bot":    f1_score(y, pred, pos_label=1, zero_division=0),
        "macro_f1":  f1_score(y, pred, average="macro", zero_division=0),
        "precision": precision_score(y, pred, pos_label=1, zero_division=0),
        "recall":    recall_score(y, pred, pos_label=1, zero_division=0),
    }


# ---------------------------------------------------------------------------
# Shared feature fusion (same as XHGCN)
# ---------------------------------------------------------------------------

class FeatureFuse(nn.Module):
    def __init__(self, des_dim, tweet_dim, num_dim, cat_dim, part_dim, hidden_dim, dropout):
        super().__init__()
        self.des_proj   = nn.Sequential(nn.Linear(des_dim,   part_dim), nn.GELU())
        self.tweet_proj = nn.Sequential(nn.Linear(tweet_dim, part_dim), nn.GELU())
        self.num_proj   = nn.Sequential(nn.Linear(num_dim,   part_dim), nn.GELU())
        self.cat_proj   = nn.Sequential(nn.Linear(cat_dim,   part_dim), nn.GELU())
        self.fuse = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, des, tweet, num, cat):
        h = torch.cat([self.des_proj(des), self.tweet_proj(tweet),
                       self.num_proj(num), self.cat_proj(cat)], dim=-1)
        return self.fuse(h)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class GCNBot(nn.Module):
    def __init__(self, des_dim, tweet_dim, num_dim, cat_dim,
                 part_dim, hidden_dim, dropout):
        super().__init__()
        self.fuse = FeatureFuse(des_dim, tweet_dim, num_dim, cat_dim,
                                part_dim, hidden_dim, dropout)
        self.conv = GCNConv(hidden_dim, hidden_dim)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, 2),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, des, tweet, num, cat, edge_index, num_nodes, B):
        h0 = self.fuse(des, tweet, num, cat)
        h  = F.gelu(self.conv(h0, edge_index))
        return self.classifier(self.dropout(h[:B])), torch.tensor(0.0)


class GATBot(nn.Module):
    def __init__(self, des_dim, tweet_dim, num_dim, cat_dim,
                 part_dim, hidden_dim, dropout, heads=4):
        super().__init__()
        assert hidden_dim % heads == 0
        self.fuse = FeatureFuse(des_dim, tweet_dim, num_dim, cat_dim,
                                part_dim, hidden_dim, dropout)
        self.conv = GATConv(hidden_dim, hidden_dim // heads,
                            heads=heads, dropout=dropout, concat=True)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, 2),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, des, tweet, num, cat, edge_index, num_nodes, B):
        h0 = self.fuse(des, tweet, num, cat)
        h  = F.gelu(self.conv(h0, edge_index))
        return self.classifier(self.dropout(h[:B])), torch.tensor(0.0)


class RGCNBot(nn.Module):
    def __init__(self, des_dim, tweet_dim, num_dim, cat_dim,
                 part_dim, hidden_dim, dropout, num_relations=2):
        super().__init__()
        self.fuse = FeatureFuse(des_dim, tweet_dim, num_dim, cat_dim,
                                part_dim, hidden_dim, dropout)
        self.conv = FastRGCNConv(hidden_dim, hidden_dim,
                                 num_relations=num_relations)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, 2),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, des, tweet, num, cat, edge_index, edge_type, num_nodes, B):
        h0 = self.fuse(des, tweet, num, cat)
        h  = F.gelu(self.conv(h0, edge_index, edge_type))
        return self.classifier(self.dropout(h[:B])), torch.tensor(0.0)


# ---------------------------------------------------------------------------
# Data / loader helpers
# ---------------------------------------------------------------------------

def make_loaders(ds, args, with_edge_type=False):
    if with_edge_type:
        graph = Data(edge_index=ds.edge_index,
                     edge_type=ds.edge_type.to(args.device),
                     num_nodes=ds.num_nodes)
    else:
        graph = Data(edge_index=ds.edge_index, num_nodes=ds.num_nodes)

    kw = dict(num_neighbors=[args.train_neighbors],
              batch_size=args.batch_size, shuffle=True)
    train_loader = NeighborLoader(graph, input_nodes=ds.train_idx, **kw)
    val_loader   = NeighborLoader(graph, input_nodes=ds.val_idx,
                                  num_neighbors=[args.eval_neighbors],
                                  batch_size=args.batch_size, shuffle=False)
    test_loader  = NeighborLoader(graph, input_nodes=ds.test_idx,
                                  num_neighbors=[args.eval_neighbors],
                                  batch_size=args.batch_size, shuffle=False)
    return train_loader, val_loader, test_loader


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def run_epoch(model, loader, ds, criterion, optimizer, args,
              train: bool, is_rgcn: bool):
    model.train(train)
    all_logits, all_labels = [], []
    ctx = torch.enable_grad() if train else torch.no_grad()

    with ctx:
        for batch in loader:
            n_id = batch.n_id
            B    = batch.batch_size
            edge_index = batch.edge_index.to(args.device)

            des   = ds.des[n_id.cpu()].to(args.device)
            tweet = ds.tweet[n_id.cpu()].to(args.device)
            num   = ds.num_prop[n_id.cpu()].to(args.device)
            cat   = ds.cat_prop[n_id.cpu()].to(args.device)
            labels = ds.labels[n_id[:B]]

            if train:
                optimizer.zero_grad(set_to_none=True)

            if is_rgcn:
                edge_type = batch.edge_type.to(args.device)
                logits, _ = model(des, tweet, num, cat, edge_index,
                                  edge_type, batch.num_nodes, B)
            else:
                logits, _ = model(des, tweet, num, cat, edge_index,
                                  batch.num_nodes, B)

            loss = criterion(logits, labels)
            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            all_logits.append(logits.detach().cpu())
            all_labels.append(labels.detach().cpu())

    return metrics(torch.cat(all_logits), torch.cat(all_labels))


# ---------------------------------------------------------------------------
# Single model run
# ---------------------------------------------------------------------------

def run_model(model_name: str, ds, args):
    part_dim   = 32
    hidden_dim = part_dim * 4
    is_rgcn    = model_name == "RGCN"

    if model_name == "GCN":
        model = GCNBot(ds.des.size(-1), ds.tweet.size(-1),
                       ds.num_prop.size(-1), ds.cat_prop.size(-1),
                       part_dim, hidden_dim, args.dropout).to(args.device)
    elif model_name == "GAT":
        model = GATBot(ds.des.size(-1), ds.tweet.size(-1),
                       ds.num_prop.size(-1), ds.cat_prop.size(-1),
                       part_dim, hidden_dim, args.dropout).to(args.device)
    elif model_name == "RGCN":
        model = RGCNBot(ds.des.size(-1), ds.tweet.size(-1),
                        ds.num_prop.size(-1), ds.cat_prop.size(-1),
                        part_dim, hidden_dim, args.dropout).to(args.device)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    num_params = sum(p.numel() for p in model.parameters())
    print(f"[{model_name}] params={num_params:,} hidden={hidden_dim}")

    train_loader, val_loader, test_loader = make_loaders(ds, args, is_rgcn)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=args.lr, weight_decay=args.weight_decay)

    best_val  = (-1.0, -1.0)
    best_state = None
    best_epoch = -1
    wait = 0
    epoch_times = []
    torch.cuda.reset_peak_memory_stats(args.device)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_m = run_epoch(model, train_loader, ds, criterion, optimizer,
                            args, True,  is_rgcn)
        val_m   = run_epoch(model, val_loader,   ds, criterion, optimizer,
                            args, False, is_rgcn)
        test_m  = run_epoch(model, test_loader,  ds, criterion, optimizer,
                            args, False, is_rgcn)
        epoch_times.append(time.time() - t0)

        print(f"  Epoch {epoch:>4d}  "
              f"val_acc={val_m['acc']:.4f} val_f1={val_m['f1_bot']:.4f} | "
              f"test_acc={test_m['acc']:.4f} test_f1={test_m['f1_bot']:.4f} "
              f"P={test_m['precision']:.4f} R={test_m['recall']:.4f}")

        val_score = (val_m["acc"], val_m["f1_bot"])
        if val_score[0] > best_val[0] + 1e-12 or (
            abs(val_score[0] - best_val[0]) <= 1e-12
            and val_score[1] > best_val[1] + 1e-12
        ):
            best_val   = val_score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if args.patience > 0 and wait >= args.patience:
                print(f"  Early stop at epoch {epoch}, best_epoch={best_epoch}")
                break

    peak_mem = torch.cuda.max_memory_allocated(args.device) / 1024 ** 2
    model.load_state_dict({k: v.to(args.device) for k, v in best_state.items()})
    test_m = run_epoch(model, test_loader, ds, criterion, optimizer,
                       args, False, is_rgcn)

    print(f"\n  === [{model_name}] Efficiency ===")
    print(f"  Parameters     : {num_params:,}")
    print(f"  Avg epoch time : {np.mean(epoch_times):.2f}s")
    print(f"  Total time     : {sum(epoch_times):.1f}s  ({len(epoch_times)} epochs)")
    print(f"  Peak GPU mem   : {peak_mem:.1f} MB")
    print(f"\n  === [{model_name}] Test Results ===")
    print(f"  best_epoch  : {best_epoch}")
    print(f"  Accuracy    : {test_m['acc']:.4f}")
    print(f"  F1 bot      : {test_m['f1_bot']:.4f}")
    print(f"  F1 macro    : {test_m['macro_f1']:.4f}")
    print(f"  Precision   : {test_m['precision']:.4f}")
    print(f"  Recall      : {test_m['recall']:.4f}")
    return test_m, {"params": num_params,
                    "avg_epoch_s": np.mean(epoch_times),
                    "total_s": sum(epoch_times),
                    "peak_mem_mb": peak_mem}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser("Efficiency baselines")
    p.add_argument("--dataset_name", choices=["Twibot-20", "Twibot-22"],
                   default="Twibot-20")
    p.add_argument("--data_root",    default="/root/DATA")
    p.add_argument("--device",       default="cuda")
    p.add_argument("--seed",         type=int, default=89)
    p.add_argument("--epochs",       type=int, default=200)
    p.add_argument("--patience",     type=int, default=20)
    p.add_argument("--batch_size",   type=int, default=64)
    p.add_argument("--train_neighbors", type=int, default=500)
    p.add_argument("--eval_neighbors",  type=int, default=-1)
    p.add_argument("--dropout",      type=float, default=0.2)
    p.add_argument("--lr",           type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--models", nargs="+",
                   default=["GCN", "GAT", "RGCN"],
                   choices=["GCN", "GAT", "RGCN"])
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    # RGCN needs edge_type — load it onto ds
    ds = BotDataset(args.data_root, args.dataset_name, device=args.device)
    import torch as _t
    from pathlib import Path
    et_path = Path(args.data_root) / args.dataset_name / "processed_data" / "edge_type.pt"
    ds.edge_type = _t.load(et_path, weights_only=False).long()

    summary = {}
    for model_name in args.models:
        set_seed(args.seed)
        print(f"\n{'='*60}\n{model_name}\n{'='*60}")
        _, eff = run_model(model_name, ds, args)
        summary[model_name] = eff

    print(f"\n{'='*60}")
    print(f"{'Model':<8} {'Params':>10} {'Epoch(s)':>10} {'Total(s)':>10} {'GPU MB':>8}")
    print("-" * 52)
    for name, e in summary.items():
        print(f"{name:<8} {e['params']:>10,} {e['avg_epoch_s']:>10.2f} "
              f"{e['total_s']:>10.1f} {e['peak_mem_mb']:>8.1f}")


if __name__ == "__main__":
    main()
