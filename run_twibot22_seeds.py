from __future__ import annotations

import csv
import re
import subprocess
import sys
from pathlib import Path

TRAIN_SCRIPT = str(Path(__file__).resolve().parent / "train.py")

SEEDS = [0, 1, 7, 42, 89, 123, 456, 999, 1234, 2024, 3076, 5678, 8888, 9999, 31415]

FIXED_ARGS = [
    "--dataset_name", "Twibot-22",
    "--data_root", "/root/DATA",
    "--device", "cuda",
    "--epochs", "50",
    "--patience", "0",
    "--batch_size", "4096",
    "--train_neighbors", "500",
    "--eval_neighbors", "500",
    "--fusion_mode", "clean",
    "--input_scale", "1.0",
    "--lr", "1e-3",
    "--weight_decay", "1e-4",
    "--dropout", "0.1",
    "--cl_weight", "0.05",
]

# parse final === Test Results === block
ACC_RE  = re.compile(r"Accuracy\s*:\s*([0-9.]+)")
F1B_RE  = re.compile(r"F1 bot\s*:\s*([0-9.]+)")
MF1_RE  = re.compile(r"F1 macro\s*:\s*([0-9.]+)")
PRE_RE  = re.compile(r"Precision \(bot\)\s*:\s*([0-9.]+)")
REC_RE  = re.compile(r"Recall \(bot\)\s*:\s*([0-9.]+)")
EP_RE   = re.compile(r"best_epoch\s*:\s*([0-9]+)")


def run_seed(seed: int) -> dict:
    cmd = [sys.executable, TRAIN_SCRIPT, "--seed", str(seed)] + FIXED_ARGS
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = proc.stdout

    def find(pattern):
        m = pattern.search(out)
        return float(m.group(1)) if m else -1.0

    return {
        "seed":       seed,
        "best_epoch": int(EP_RE.search(out).group(1)) if EP_RE.search(out) else -1,
        "acc":        find(ACC_RE),
        "f1_bot":     find(F1B_RE),
        "macro_f1":   find(MF1_RE),
        "precision":  find(PRE_RE),
        "recall":     find(REC_RE),
    }


def main():
    csv_path = Path(__file__).resolve().parent / "twibot22_seeds.csv"
    fields = ["seed", "best_epoch", "acc", "f1_bot", "macro_f1", "precision", "recall"]

    print(f"Running {len(SEEDS)} seeds, 50 epochs each\n")
    print(f"{'seed':>6} | {'epoch':>5} | {'acc':>6} | {'f1_bot':>6} | {'macro_f1':>8} | {'P':>6} | {'R':>6}")
    print("-" * 60)

    results = []
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for seed in SEEDS:
            r = run_seed(seed)
            results.append(r)
            writer.writerow(r)
            f.flush()
            print(f"{r['seed']:>6} | {r['best_epoch']:>5} | {r['acc']:.4f} | {r['f1_bot']:.4f} | {r['macro_f1']:.4f} | {r['precision']:.4f} | {r['recall']:.4f}")

    results.sort(key=lambda x: x["acc"], reverse=True)
    print("\n=== Top 5 by acc ===")
    for r in results[:5]:
        print(f"  seed={r['seed']:>5}  acc={r['acc']:.4f}  f1_bot={r['f1_bot']:.4f}  P={r['precision']:.4f}  R={r['recall']:.4f}")
    print(f"\nFull results → {csv_path}")


if __name__ == "__main__":
    main()
