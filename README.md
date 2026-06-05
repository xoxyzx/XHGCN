# X-HGCN: Cross-Curvature Hyperbolic Graph Convolutional Network for Social Bot Detection

Implementation for the paper "X-HGCN: Cross-Curvature Hyperbolic Graph Convolutional Network for Social Bot Detection".

X-HGCN is a framework that leverages hyperbolic geometry and cross-curvature contrastive learning to enhance graph-based social bot detection.

## Requirements

```
torch>=2.0.0
torch-geometric>=2.3.0
scikit-learn>=1.0.0
numpy>=1.21.0
```

## Quick Start

### Dataset Preparation

The original datasets are available at [Twibot-20](https://github.com/BunsenFeng/TwiBot-20) and [Twibot-22](https://github.com/LuoUndergradXJTU/TwiBot-22).

**For Twibot-20 / Twibot-22:**

Put `train_idx.pt`, `test_idx.pt`, `val_idx.pt`, `label.pt`, `edge_index.pt`, `num_properties_tensor.pt`, `cat_properties_tensor.pt`, `tweets_tensor.pt` and `des_tensor.pt` in the `processed_data/` folder under the dataset directory.

```
DATA/
├── Twibot-20/
│   └── processed_data/
└── Twibot-22/
    └── processed_data/
```

**For MGTAB:**

The original dataset is available at [MGTAB](https://github.com/GraphDetec/MGTAB). Place the dataset folder as:

```
MGTAB/
└── MGTAB/
    ├── features.pt
    ├── labels_bot.pt
    ├── edge_index.pt
    └── edge_type.pt
```

### Train and Test

**For Twibot-20:**

```bash
python train.py \
  --dataset_name Twibot-20 \
  --data_root /path/to/DATA \
  --device cuda \
  --epochs 20 \
  --patience 10 \
  --batch_size 64 \
  --lr 3e-4 \
  --weight_decay 1e-4 \
  --dropout 0.2 \
  --cl_weight 0.05
```

**For Twibot-22:**

```bash
python train.py \
  --dataset_name Twibot-22 \
  --data_root /path/to/DATA \
  --device cuda \
  --epochs 20 \
  --patience 10 \
  --batch_size 256 \
  --lr 1e-3 \
  --weight_decay 1e-4 \
  --dropout 0.2 \
  --cl_weight 0.05
```

**For MGTAB:**

```bash
python train.py \
  --dataset_name MGTAB \
  --data_root /path/to \
  --device cuda \
  --epochs 20 \
  --patience 10 \
  --batch_size 64 \
  --lr 3e-4 \
  --weight_decay 1e-4 \
  --dropout 0.2 \
  --cl_weight 0.05
```

## Key Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--dataset_name` | `Twibot-20` | Dataset: `Twibot-20`, `Twibot-22`, `MGTAB` |
| `--epochs` | 20 | Max training epochs |
| `--patience` | 10 | Early stopping patience |
| `--batch_size` | 64 | Mini-batch size |
| `--lr` | 3e-4 | Learning rate |
| `--weight_decay` | 1e-4 | Weight decay |
| `--dropout` | 0.2 | Dropout rate |
| `--cl_weight` | 0.05 | Contrastive loss weight |
| `--K_main` | 0.01 | Main curvature |
| `--K_cl` | 1.0 | Contrastive curvature |
| `--seed` | 2023 | Random seed |
| `--layer_type` | `origin` | GNN layer type: `origin`, `hat` |
