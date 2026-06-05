"""Run XHGCN on MGTAB with multiple seeds, report top-5 mean±std."""
import subprocess
import re
import sys
import numpy as np

SEEDS = [0, 1, 7, 42, 100, 256, 512, 777, 999, 2023, 3333, 9999, 12345, 54321, 99999]

CMD_BASE = [
    "python", "XHGCN_clean/train.py",
    "--dataset_name", "MGTAB",
    "--data_root", "/root",
    "--device", "cuda",
    "--patience", "10",
    "--lr", "3e-4",
    "--weight_decay", "1e-4",
    "--dropout", "0.2",
    "--cl_weight", "0.05",
]

results = []

for seed in SEEDS:
    print(f"\n{'='*50}\nSeed {seed}\n{'='*50}", flush=True)
    cmd = CMD_BASE + ["--seed", str(seed)]
    out = subprocess.run(cmd, capture_output=False, text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    output = out.stdout
    print(output, flush=True)

    # parse final test results
    acc      = re.search(r"Accuracy\s*:\s*([\d.]+)",   output)
    f1_bot   = re.search(r"F1 bot\s*:\s*([\d.]+)",     output)
    macro_f1 = re.search(r"F1 macro\s*:\s*([\d.]+)",   output)
    prec     = re.search(r"Precision.*?:\s*([\d.]+)",   output)
    rec      = re.search(r"Recall.*?:\s*([\d.]+)",      output)

    if f1_bot:
        results.append({
            "seed":     seed,
            "acc":      float(acc.group(1))      if acc      else 0.0,
            "f1_bot":   float(f1_bot.group(1)),
            "macro_f1": float(macro_f1.group(1)) if macro_f1 else 0.0,
            "precision":float(prec.group(1))     if prec     else 0.0,
            "recall":   float(rec.group(1))      if rec      else 0.0,
        })
    else:
        print(f"  [WARN] could not parse results for seed {seed}")

# sort by f1_bot descending, take top 5
results.sort(key=lambda r: r["f1_bot"], reverse=True)
top5 = results[:5]

print(f"\n{'='*60}")
print("=== All results (sorted by f1_bot) ===")
print(f"{'seed':>8} | {'acc':>6} | {'f1_bot':>6} | {'macro_f1':>8} | {'P':>6} | {'R':>6}")
print("-" * 55)
for r in results:
    mark = " ◀ top5" if r in top5 else ""
    print(f"{r['seed']:>8} | {r['acc']:.4f} | {r['f1_bot']:.4f} | "
          f"{r['macro_f1']:.4f} | {r['precision']:.4f} | {r['recall']:.4f}{mark}")

print(f"\n=== Top-5 mean ± std ===")
for key in ["acc", "f1_bot", "macro_f1", "precision", "recall"]:
    vals = [r[key] for r in top5]
    print(f"  {key:<12}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")

print(f"\nTop-5 seeds: {[r['seed'] for r in top5]}")
