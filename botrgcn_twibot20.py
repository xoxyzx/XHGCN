"""BotRGCN baseline for Twibot-20 (multi-seed)."""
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
from torch_geometric.nn import FastRGCNConv

from dataset import BotDataset


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_metrics(logits, labels):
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
# BotRGCN model (faithful to original paper)
# ---------------------------------------------------------------------------

class BotRGCN(nn.Module):
    """BotRGCN: Feng et al. 2021.
    4 separate feature projections (PReLU) → concat → 2-layer RGCN → classifier.
    """
    def __init__(self, des_dim, tweet_dim, num_dim, cat_dim,
                 linear_dim=128, dropout=0.3, num_relations=2):
        super().__init__()
        hidden_dim = linear_dim * 4

        self.des_proj   = nn.Sequential(nn.Linear(des_dim,   linear_dim), nn.PReLU())
        self.tweet_proj = nn.Sequential(nn.Linear(tweet_dim, linear_dim), nn.PReLU())
        self.num_proj   = nn.Sequential(nn.Linear(num_dim,   linear_dim), nn.PReLU())
        self.cat_proj   = nn.Sequential(nn.Linear(cat_dim,   linear_dim), nn.PReLU())

        self.conv1 = FastRGCNConv(hidden_dim, hidden_dim, num_relations=num_relations)
        self.conv2 = FastRGCNConv(hidden_dim, hidden_dim, num_relations=num_relations)

        self.classifier = nn.Linear(hidden_dim, 2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, des, tweet, num, cat, edge_index, edge_type, B):
        h = torch.cat([
            self.des_proj(des),
            self.tweet_proj(tweet),
            self.num_proj(num),
            self.cat_proj(cat),
        ], dim=-1)

        h = F.relu(self.conv1(h, edge_index, edge_type))
        h = self.dropout(h)
        h = F.relu(self.conv2(h, edge_index, edge_type))
        h = self.dropout(h)

        return self.classifier(h[:B])


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def make_loaders(ds, args):
    from pathlib import Path
    et_path = Path(args.data_root) / args.dataset_name / "processed_data" / "edge_type.pt"
    edge_type = torch.load(et_path, weights_only=False).long()

    graph = Data(
        edge_index=ds.edge_index,
        edge_type=edge_type.to(args.device),
        num_nodes=ds.num_nodes,
    )
    kw_train = dict(num_neighbors=[args.train_neighbors],
                    batch_size=args.batch_size, shuffle=True)
    kw_eval  = dict(num_neighbors=[args.eval_neighbors],
                    batch_size=args.batch_size, shuffle=False)
    return (
        NeighborLoader(graph, input_nodes=ds.train_idx, **kw_train),
        NeighborLoader(graph, input_nodes=ds.val_idx,   **kw_eval),
        NeighborLoader(graph, input_nodes=ds.test_idx,  **kw_eval),
    )


def run_epoch(model, loader, ds, criterion, optimizer, device, train: bool):
    model.train(train)
    all_logits, all_labels = [], []
    ctx = torch.enable_grad() if train else torch.no_grad()

    with ctx:
        for batch in loader:
            n_id = batch.n_id
            B    = batch.batch_size

            des   = ds.des[n_id.cpu()].to(device)
            tweet = ds.tweet[n_id.cpu()].to(device)
            num   = ds.num_prop[n_id.cpu()].to(device)
            cat   = ds.cat_prop[n_id.cpu()].to(device)
            edge_index = batch.edge_index.to(device)
            edge_type  = batch.edge_type.to(device)
            labels = ds.labels[n_id[:B]]

            if train:
                optimizer.zero_grad(set_to_none=True)

            logits = model(des, tweet, num, cat, edge_index, edge_type, B)
            loss = criterion(logits, labels)

            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            all_logits.append(logits.detach().cpu())
            all_labels.append(labels.detach().cpu())

    return compute_metrics(torch.cat(all_logits), torch.cat(all_labels))


def run_one_seed(args, seed: int) -> dict:
    set_seed(seed)
    ds = BotDataset(args.data_root, args.dataset_name, device=args.device)

    model = BotRGCN(
        des_dim=ds.des.size(-1),
        tweet_dim=ds.tweet.size(-1),
        num_dim=ds.num_prop.size(-1),
        cat_dim=ds.cat_prop.size(-1),
        linear_dim=args.linear_dim,
        dropout=args.dropout,
    ).to(args.device)
    print(f"  params={sum(p.numel() for p in model.parameters()):,}")

    train_loader, val_loader, test_loader = make_loaders(ds, args)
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
                            args.device, True)
        val_m   = run_epoch(model, val_loader,   ds, criterion, optimizer,
                            args.device, False)
        test_m  = run_epoch(model, test_loader,  ds, criterion, optimizer,
                            args.device, False)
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
                print(f"  Early stop epoch={epoch} best_epoch={best_epoch}")
                break

    peak_mem = torch.cuda.max_memory_allocated(args.device) / 1024 ** 2
    model.load_state_dict({k: v.to(args.device) for k, v in best_state.items()})
    test_m = run_epoch(model, test_loader, ds, criterion, optimizer,
                       args.device, False)

    print(f"\n  [Seed {seed}] best_epoch={best_epoch}  "
          f"acc={test_m['acc']:.4f}  f1_bot={test_m['f1_bot']:.4f}  "
          f"macro_f1={test_m['macro_f1']:.4f}  "
          f"P={test_m['precision']:.4f}  R={test_m['recall']:.4f}")
    print(f"  Efficiency: params={sum(p.numel() for p in model.parameters()):,}  "
          f"avg_epoch={np.mean(epoch_times):.2f}s  "
          f"peak_mem={peak_mem:.1f}MB")
    return test_m


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser("BotRGCN baseline")
    p.add_argument("--dataset_name", choices=["Twibot-20", "Twibot-22"],
                   default="Twibot-20")
    p.add_argument("--data_root",    default="/root/DATA")
    p.add_argument("--device",       default="cuda")
    p.add_argument("--seeds",        type=int, nargs="+",
                   default=[89, 123, 1234, 3076, 8888])
    p.add_argument("--epochs",       type=int, default=200)
    p.add_argument("--patience",     type=int, default=20)
    p.add_argument("--batch_size",   type=int, default=1024)
    p.add_argument("--train_neighbors", type=int, default=500)
    p.add_argument("--eval_neighbors",  type=int, default=-1)
    p.add_argument("--linear_dim",   type=int, default=128)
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
        all_results.append({"seed": seed, **m})

    print(f"\n{'='*60}")
    print(f"=== BotRGCN  {args.dataset_name}  ({len(args.seeds)} seeds) ===")
    print(f"{'seed':>6} | {'acc':>6} | {'f1_bot':>6} | {'macro_f1':>8} | {'P':>6} | {'R':>6}")
    print("-" * 52)
    for r in all_results:
        print(f"{r['seed']:>6} | {r['acc']:.4f} | {r['f1_bot']:.4f} | "
              f"{r['macro_f1']:.4f} | {r['precision']:.4f} | {r['recall']:.4f}")

    print()
    for key in ["acc", "f1_bot", "macro_f1", "precision", "recall"]:
        vals = [r[key] for r in all_results]
        print(f"  {key:<12}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")


if __name__ == "__main__":
    main()
