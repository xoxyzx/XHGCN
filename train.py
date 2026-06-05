from __future__ import annotations

import argparse
import random
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader

from dataset import BotDataset, MGTABDataset
from model import CleanXHGCN


def parse_args():
    p = argparse.ArgumentParser("Clean XHGCN")
    p.add_argument("--dataset_name", choices=["Twibot-20", "Twibot-22", "MGTAB"], default="Twibot-20")
    p.add_argument("--data_root", default="/root/DATA")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=2023)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--train_neighbors", type=int, default=500)
    p.add_argument("--eval_neighbors", type=int, default=-1)
    p.add_argument("--num_layers", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--fusion_mode", choices=["clean", "botsthcl"], default="clean")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--K_main", type=float, default=0.01)
    p.add_argument("--K_cl", type=float, default=1.0)
    p.add_argument("--input_scale", type=float, default=None)
    p.add_argument("--pre_hyp_norm", type=float, default=None)
    p.add_argument("--proj_dim", type=int, default=32)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--cl_weight", type=float, default=0.05)
    p.add_argument("--mgtab_split", choices=["paper_70_20_10", "stratified_70_10_20"], default="paper_70_20_10")
    p.add_argument("--class_weight", choices=["none", "balanced"], default="none")
    p.add_argument("--layer_type", choices=["origin", "hat"], default="origin")
    return p.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def metrics(logits: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    pred = logits.argmax(dim=-1).cpu().numpy()
    y = labels.cpu().numpy()
    return {
        "acc": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "f1_bot": f1_score(y, pred, pos_label=1, zero_division=0),
        "precision_bot": precision_score(y, pred, pos_label=1, zero_division=0),
        "recall_bot": recall_score(y, pred, pos_label=1, zero_division=0),
    }


def make_loaders(ds, args, num_layers: int):
    graph = Data(edge_index=ds.edge_index, num_nodes=ds.num_nodes)
    train_loader = NeighborLoader(
        graph,
        num_neighbors=[args.train_neighbors] * num_layers,
        input_nodes=ds.train_idx,
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = NeighborLoader(
        graph,
        num_neighbors=[args.eval_neighbors] * num_layers,
        input_nodes=ds.val_idx,
        batch_size=args.batch_size,
        shuffle=False,
    )
    test_loader = NeighborLoader(
        graph,
        num_neighbors=[args.eval_neighbors] * num_layers,
        input_nodes=ds.test_idx,
        batch_size=args.batch_size,
        shuffle=False,
    )
    return train_loader, val_loader, test_loader


def run_epoch(model, loader, ds, criterion, optimizer, args, train: bool):
    model.train(train)
    all_logits = []
    all_labels = []
    total_loss = 0.0
    n_batches = 0
    ctx = torch.enable_grad() if train else torch.no_grad()

    with ctx:
        for batch in loader:
            n_id = batch.n_id
            B = batch.batch_size
            edge_index = batch.edge_index.to(args.device)
            num_nodes = batch.num_nodes

            if hasattr(ds, "feat"):
                des = ds.feat[n_id.cpu()].to(args.device)
                tweet = num = cat = None
            else:
                des = ds.des[n_id.cpu()].to(args.device)
                tweet = ds.tweet[n_id.cpu()].to(args.device)
                num = ds.num_prop[n_id.cpu()].to(args.device)
                cat = ds.cat_prop[n_id.cpu()].to(args.device)
            labels = ds.labels[n_id[:B]].to(args.device)

            if train:
                optimizer.zero_grad(set_to_none=True)

            logits, cl_loss = model(des, tweet, num, cat, edge_index, num_nodes, B)
            ce_loss = criterion(logits, labels)
            loss = ce_loss + args.cl_weight * cl_loss

            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            all_logits.append(logits.detach().cpu())
            all_labels.append(labels.detach().cpu())
            total_loss += ce_loss.item()
            n_batches += 1

    out = metrics(torch.cat(all_logits), torch.cat(all_labels))
    out["loss"] = total_loss / max(n_batches, 1)
    return out


def main():
    args = parse_args()
    set_seed(args.seed)

    if args.dataset_name == "MGTAB":
        ds = MGTABDataset(args.data_root, device=args.device, split=args.mgtab_split, split_seed=args.seed)
        part_dim = 32
        hidden_dim = 128
        flat_feat_dim = ds.feat.size(-1)
    else:
        ds = BotDataset(args.data_root, args.dataset_name, device=args.device)
        part_dim = 32
        hidden_dim = part_dim * 4
        flat_feat_dim = None

    model = CleanXHGCN(
        des_dim=768 if flat_feat_dim is not None else ds.des.size(-1),
        tweet_dim=768 if flat_feat_dim is not None else ds.tweet.size(-1),
        num_dim=5 if flat_feat_dim is not None else ds.num_prop.size(-1),
        cat_dim=3 if flat_feat_dim is not None else ds.cat_prop.size(-1),
        part_dim=part_dim,
        hidden_dim=hidden_dim,
        num_layers=args.num_layers,
        K_main=args.K_main,
        K_cl=args.K_cl,
        input_scale=args.input_scale,
        pre_hyp_norm=args.pre_hyp_norm,
        proj_dim=args.proj_dim,
        temperature=args.temperature,
        dropout=args.dropout,
        fusion_mode=args.fusion_mode,
        flat_feat_dim=flat_feat_dim,
        layer_type=args.layer_type,
    ).to(args.device)
    print(f"[Model] CleanXHGCN params={sum(p.numel() for p in model.parameters()):,} hidden={hidden_dim}")
    print(f"[Config] {args}")

    train_loader, val_loader, test_loader = make_loaders(ds, args, args.num_layers)
    if args.class_weight == "balanced":
        y_train = ds.labels[ds.train_idx].detach().cpu()
        counts = torch.bincount(y_train, minlength=2).float()
        weights = counts.sum() / counts.clamp(min=1.0)
        weights = weights / weights.mean()
        criterion = nn.CrossEntropyLoss(weight=weights.to(args.device))
        print(f"[Loss] class_weight={weights.tolist()}")
    else:
        criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_state = None
    best_epoch = -1
    best_val = (-1.0, -1.0)  # (val_acc, val_f1_bot)
    wait = 0
    epoch_times = []
    torch.cuda.reset_peak_memory_stats(args.device)
    best_test_acc = (-1, -1.0, -1.0)
    best_test_f1 = (-1, -1.0, -1.0)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_m = run_epoch(model, train_loader, ds, criterion, optimizer, args, train=True)
        val_m = run_epoch(model, val_loader, ds, criterion, optimizer, args, train=False)
        test_m = run_epoch(model, test_loader, ds, criterion, optimizer, args, train=False)
        epoch_times.append(time.time() - t0)

        if test_m["acc"] > best_test_acc[1]:
            best_test_acc = (epoch, test_m["acc"], test_m["f1_bot"])
        if test_m["f1_bot"] > best_test_f1[2]:
            best_test_f1 = (epoch, test_m["acc"], test_m["f1_bot"])

        print(
            f"Epoch {epoch:>4d} loss={train_m['loss']:.4f} "
            f"train_acc={train_m['acc']:.4f} train_f1={train_m['f1_bot']:.4f} | "
            f"val_acc={val_m['acc']:.4f} val_f1={val_m['f1_bot']:.4f} val_macro={val_m['macro_f1']:.4f} | "
            f"test_acc={test_m['acc']:.4f} test_f1={test_m['f1_bot']:.4f} "
            f"P={test_m['precision_bot']:.4f} R={test_m['recall_bot']:.4f}"
        )

        val_score = (val_m["f1_bot"], val_m["acc"])
        if val_score[0] > best_val[0] + 1e-12 or (
            abs(val_score[0] - best_val[0]) <= 1e-12 and val_score[1] > best_val[1] + 1e-12
        ):
            best_val = val_score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if args.patience > 0 and wait >= args.patience:
                print(f"Early stop at epoch {epoch} best_epoch={best_epoch} best_val_acc={best_val[0]:.4f} best_val_f1={best_val[1]:.4f}")
                break

    if best_state is not None:
        model.load_state_dict({k: v.to(args.device) for k, v in best_state.items()})
    test_m = run_epoch(model, test_loader, ds, criterion, optimizer, args, train=False)

    peak_mem = torch.cuda.max_memory_allocated(args.device) / 1024 ** 2
    num_params = sum(p.numel() for p in model.parameters())
    print("\n=== Efficiency ===")
    print(f"  Parameters      : {num_params:,}")
    print(f"  Avg epoch time  : {np.mean(epoch_times):.2f}s")
    print(f"  Total time      : {sum(epoch_times):.1f}s  ({len(epoch_times)} epochs)")
    print(f"  Peak GPU mem    : {peak_mem:.1f} MB")

    print("\n=== Test Results ===")
    print(f"  best_epoch      : {best_epoch}")
    print(f"  Accuracy        : {test_m['acc']:.4f}")
    print(f"  F1 macro        : {test_m['macro_f1']:.4f}")
    print(f"  F1 bot          : {test_m['f1_bot']:.4f}")
    print(f"  Precision (bot) : {test_m['precision_bot']:.4f}")
    print(f"  Recall (bot)    : {test_m['recall_bot']:.4f}")
    print("\n=== Diagnostic best test seen during training ===")
    print(f"  Max test Acc    : epoch {best_test_acc[0]} acc={best_test_acc[1]:.4f} f1={best_test_acc[2]:.4f}")
    print(f"  Max test F1 bot : epoch {best_test_f1[0]} acc={best_test_f1[1]:.4f} f1={best_test_f1[2]:.4f}")


if __name__ == "__main__":
    main()
