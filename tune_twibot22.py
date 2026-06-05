from __future__ import annotations

import itertools
import csv
import re
import subprocess
import sys
from pathlib import Path

TRAIN_SCRIPT = str(Path(__file__).resolve().parent / "train.py")
VAL_ACC_RE = re.compile(r"val_acc=([0-9.]+)")

GRID = {
    "lr":           [3e-4, 1e-3, 3e-3],
    "weight_decay": [1e-4, 5e-4],
    "dropout":      [0.1, 0.3],
    "cl_weight":    [0.0, 0.05],
}


def run_trial(params: dict, epochs: int = 30, seed: int = 89) -> float:
    cmd = [
        sys.executable, TRAIN_SCRIPT,
        "--dataset_name", "Twibot-22",
        "--data_root", "/root/DATA",
        "--device", "cuda",
        "--seed", str(seed),
        "--epochs", str(epochs),
        "--patience", "0",
        "--batch_size", "4096",
        "--train_neighbors", "500",
        "--eval_neighbors", "500",
        "--fusion_mode", "clean",
        "--input_scale", "1.0",
        "--lr",           str(params["lr"]),
        "--weight_decay", str(params["weight_decay"]),
        "--dropout",      str(params["dropout"]),
        "--cl_weight",    str(params["cl_weight"]),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    best_acc = 0.0
    for line in proc.stdout.splitlines():
        m = VAL_ACC_RE.search(line)
        if m:
            best_acc = max(best_acc, float(m.group(1)))
    return best_acc


def main():
    keys = list(GRID.keys())
    combos = list(itertools.product(*[GRID[k] for k in keys]))
    total = len(combos)
    print(f"Grid search: {total} combinations\n")
    print("  " + " | ".join(f"{k:>12}" for k in keys) + " | val_acc")
    print("  " + "-" * (15 * len(keys) + 10))

    results = []
    csv_path = Path(__file__).resolve().parent / "twibot22_grid.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys + ["val_acc"])
        writer.writeheader()

        for i, vals in enumerate(combos, 1):
            params = dict(zip(keys, vals))
            val_acc = run_trial(params)
            row = {**params, "val_acc": val_acc}
            results.append(row)
            writer.writerow(row)
            f.flush()
            print(f"  [{i:>3}/{total}] " +
                  " | ".join(f"{params[k]:>12}" for k in keys) +
                  f" | {val_acc:.4f}")

    results.sort(key=lambda r: r["val_acc"], reverse=True)
    print("\n=== Top 5 ===")
    for r in results[:5]:
        print("  " + " | ".join(f"{r[k]:>12}" for k in keys) + f" | {r['val_acc']:.4f}")
    print(f"\nFull results saved to {csv_path}")


if __name__ == "__main__":
    main()
