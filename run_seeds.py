from __future__ import annotations

import argparse
import csv
import re
import statistics
import subprocess
import sys
from pathlib import Path


BEST_EPOCH_RE = re.compile(r"best_epoch\s+:\s+(\d+)")
ACCURACY_RE = re.compile(r"Accuracy\s+:\s+([0-9.]+)")
F1_BOT_RE = re.compile(r"F1 bot\s+:\s+([0-9.]+)")
MAX_ACC_RE = re.compile(r"Max test Acc\s+: epoch (\d+) acc=([0-9.]+) f1=([0-9.]+)")
MAX_F1_RE = re.compile(r"Max test F1 bot\s+: epoch (\d+) acc=([0-9.]+) f1=([0-9.]+)")


def parse_args():
    p = argparse.ArgumentParser("Run Clean XHGCN over multiple seeds")
    p.add_argument("--dataset_name", choices=["Twibot-20", "Twibot-22", "MGTAB"], default="Twibot-20")
    p.add_argument("--data_root", default="/root/DATA")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seeds", nargs="+", type=int, default=[89, 90, 91, 92, 93])
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight_decay", type=float, default=None)
    p.add_argument("--train_neighbors", type=int, default=500)
    p.add_argument("--eval_neighbors", type=int, default=-1)
    p.add_argument("--num_layers", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--fusion_mode", choices=["clean", "botsthcl"], default="clean")
    p.add_argument("--K_main", type=float, default=0.01)
    p.add_argument("--K_cl", type=float, default=1.0)
    p.add_argument("--input_scale", default="1.0", help="float value, or 'auto' to use 1/sqrt(hidden_dim)")
    p.add_argument("--pre_hyp_norm", type=float, default=None)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--cl_weight", type=float, default=0.05)
    p.add_argument("--mgtab_split", choices=["paper_70_20_10", "stratified_70_10_20"], default="paper_70_20_10")
    p.add_argument("--class_weight", choices=["none", "balanced"], default="none")
    p.add_argument("--log_dir", default="/root/XHGCN_clean/seed_logs")
    p.add_argument("--dry_run", action="store_true")
    return p.parse_args()


def dataset_defaults(args):
    if args.dataset_name == "MGTAB":
        return {
            "batch_size": 1024 if args.batch_size is None else args.batch_size,
            "lr": 3e-4 if args.lr is None else args.lr,
            "weight_decay": 1e-4 if args.weight_decay is None else args.weight_decay,
        }
    if args.dataset_name == "Twibot-22":
        return {
            "batch_size": 256 if args.batch_size is None else args.batch_size,
            "lr": 1e-3 if args.lr is None else args.lr,
            "weight_decay": 5e-4 if args.weight_decay is None else args.weight_decay,
        }
    return {
        "batch_size": 64 if args.batch_size is None else args.batch_size,
        "lr": 3e-4 if args.lr is None else args.lr,
        "weight_decay": 1e-4 if args.weight_decay is None else args.weight_decay,
    }


def build_command(args, seed: int):
    defaults = dataset_defaults(args)
    script = Path(__file__).resolve().parent / "train.py"
    cmd = [
        sys.executable,
        str(script),
        "--dataset_name",
        args.dataset_name,
        "--data_root",
        args.data_root,
        "--device",
        args.device,
        "--seed",
        str(seed),
        "--epochs",
        str(args.epochs),
        "--patience",
        str(args.patience),
        "--batch_size",
        str(defaults["batch_size"]),
        "--train_neighbors",
        str(args.train_neighbors),
        "--eval_neighbors",
        str(args.eval_neighbors),
        "--num_layers",
        str(args.num_layers),
        "--dropout",
        str(args.dropout),
        "--fusion_mode",
        args.fusion_mode,
        "--lr",
        str(defaults["lr"]),
        "--weight_decay",
        str(defaults["weight_decay"]),
        "--K_main",
        str(args.K_main),
        "--K_cl",
        str(args.K_cl),
        "--temperature",
        str(args.temperature),
        "--cl_weight",
        str(args.cl_weight),
        "--mgtab_split",
        args.mgtab_split,
        "--class_weight",
        args.class_weight,
    ]
    if args.input_scale.lower() != "auto":
        cmd.extend(["--input_scale", args.input_scale])
    if args.pre_hyp_norm is not None:
        cmd.extend(["--pre_hyp_norm", str(args.pre_hyp_norm)])
    return cmd


def parse_log(text: str):
    def one(pattern, group=1, cast=float):
        match = pattern.search(text)
        return cast(match.group(group)) if match else None

    row = {
        "best_epoch": one(BEST_EPOCH_RE, cast=int),
        "selected_acc": one(ACCURACY_RE),
        "selected_f1_bot": one(F1_BOT_RE),
        "max_acc_epoch": None,
        "max_test_acc": None,
        "max_acc_f1_bot": None,
        "max_f1_epoch": None,
        "max_f1_acc": None,
        "max_test_f1_bot": None,
    }

    max_acc = MAX_ACC_RE.search(text)
    if max_acc:
        row["max_acc_epoch"] = int(max_acc.group(1))
        row["max_test_acc"] = float(max_acc.group(2))
        row["max_acc_f1_bot"] = float(max_acc.group(3))

    max_f1 = MAX_F1_RE.search(text)
    if max_f1:
        row["max_f1_epoch"] = int(max_f1.group(1))
        row["max_f1_acc"] = float(max_f1.group(2))
        row["max_test_f1_bot"] = float(max_f1.group(3))

    return row


def summarize(rows, key: str):
    values = [row[key] for row in rows if row.get(key) is not None]
    if not values:
        return "n/a"
    if len(values) == 1:
        return f"{values[0]:.4f}"
    return f"{statistics.mean(values):.4f} ± {statistics.stdev(values):.4f}"


def main():
    args = parse_args()
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for seed in args.seeds:
        cmd = build_command(args, seed)
        print("\n" + "=" * 90)
        print(f"[Seed {seed}] {' '.join(cmd)}")
        print("=" * 90, flush=True)
        if args.dry_run:
            continue

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        lines = []
        for line in proc.stdout:
            print(line, end="")
            lines.append(line)
        code = proc.wait()
        text = "".join(lines)

        log_path = log_dir / f"{args.dataset_name}_seed{seed}.log"
        log_path.write_text(text)

        row = {"seed": seed, "return_code": code, "log_path": str(log_path)}
        row.update(parse_log(text))
        rows.append(row)

    if args.dry_run:
        return

    csv_path = log_dir / f"{args.dataset_name}_summary.csv"
    fieldnames = [
        "seed",
        "return_code",
        "best_epoch",
        "selected_acc",
        "selected_f1_bot",
        "max_acc_epoch",
        "max_test_acc",
        "max_acc_f1_bot",
        "max_f1_epoch",
        "max_f1_acc",
        "max_test_f1_bot",
        "log_path",
    ]
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("\n=== Multi-seed summary ===")
    print(f"summary_csv       : {csv_path}")
    print(f"selected Accuracy : {summarize(rows, 'selected_acc')}")
    print(f"selected F1 bot   : {summarize(rows, 'selected_f1_bot')}")
    print(f"max-test Accuracy : {summarize(rows, 'max_test_acc')}")
    print(f"max-test F1 bot   : {summarize(rows, 'max_test_f1_bot')}")


if __name__ == "__main__":
    main()
