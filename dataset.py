from __future__ import annotations

from pathlib import Path

import torch


class BotDataset:
    """TwiBot-20/22 processed tensors for clean XHGCN."""

    def __init__(self, data_root: str, dataset_name: str, device: str = "cpu"):
        root = Path(data_root) / dataset_name / "processed_data"
        if not root.exists():
            raise FileNotFoundError(f"processed_data not found at {root}")

        def load(name: str):
            return torch.load(root / name, weights_only=False)

        self.dataset_name = dataset_name
        self.des = load("des_tensor.pt").float()
        self.tweet = load("tweets_tensor.pt").float()
        self.num_prop = load("num_properties_tensor.pt").float()
        self.cat_prop = load("cat_properties_tensor.pt").float()
        self.edge_index = load("edge_index.pt").long().contiguous()
        self.labels = load("label.pt").long()
        self.train_idx = load("train_idx.pt").long()
        self.val_idx = load("val_idx.pt").long()
        self.test_idx = load("test_idx.pt").long()
        self.num_nodes = self.des.size(0)

        self.num_prop = self._standardize(self.num_prop, self.train_idx)
        self.cat_prop = self._standardize(self.cat_prop, self.train_idx)

        if device != "cpu":
            # Keep large feature tensors on CPU for NeighborLoader-style mini-batch indexing.
            self.edge_index = self.edge_index.to(device)
            self.labels = self.labels.to(device)
            self.train_idx = self.train_idx.to(device)
            self.val_idx = self.val_idx.to(device)
            self.test_idx = self.test_idx.to(device)

        human = int((self.labels[self.train_idx] == 0).sum().item())
        bot = int((self.labels[self.train_idx] == 1).sum().item())
        print(
            f"[Dataset] {dataset_name} nodes={self.num_nodes} edges={self.edge_index.size(1)} "
            f"train={len(self.train_idx)} val={len(self.val_idx)} test={len(self.test_idx)} "
            f"human={human} bot={bot}"
        )

    @staticmethod
    def _standardize(x: torch.Tensor, train_idx: torch.Tensor) -> torch.Tensor:
        mu = x[train_idx.cpu()].mean(dim=0, keepdim=True)
        std = x[train_idx.cpu()].std(dim=0, keepdim=True).clamp(min=1e-7)
        return (x - mu) / std


class MGTABDataset:
    """MGTAB tensors for clean XHGCN."""

    def __init__(
        self,
        data_root: str,
        device: str = "cpu",
        keep_edge_types: list[int] | None = None,
        split: str = "paper_70_20_10",
        split_seed: int = 89,
    ):
        root = Path(data_root) / "MGTAB" / "MGTAB"
        if not root.exists():
            raise FileNotFoundError(f"MGTAB data not found at {root}")
        if keep_edge_types is None:
            keep_edge_types = [0, 1]

        def load(name: str):
            return torch.load(root / name, weights_only=False)

        self.dataset_name = "MGTAB"
        self.feat = load("features.pt").float()
        self.labels = load("labels_bot.pt").long()
        edge_index = load("edge_index.pt").long()
        edge_type = load("edge_type.pt").long()

        mask = torch.zeros(edge_type.size(0), dtype=torch.bool)
        for edge_t in keep_edge_types:
            mask |= edge_type == edge_t
        self.edge_index = edge_index[:, mask].contiguous()
        self.num_nodes = self.feat.size(0)

        self.train_idx, self.val_idx, self.test_idx = self._split_indices(
            self.labels,
            split=split,
            split_seed=split_seed,
        )
        self.feat = self._standardize(self.feat, self.train_idx)

        if device != "cpu":
            # Keep feature tensor on CPU for mini-batch indexing.
            self.edge_index = self.edge_index.to(device)
            self.labels = self.labels.to(device)
            self.train_idx = self.train_idx.to(device)
            self.val_idx = self.val_idx.to(device)
            self.test_idx = self.test_idx.to(device)

        human = int((self.labels[self.train_idx] == 0).sum().item())
        bot = int((self.labels[self.train_idx] == 1).sum().item())
        print(
            f"[Dataset] MGTAB nodes={self.num_nodes} edges={self.edge_index.size(1)} "
            f"types={keep_edge_types} split={split} "
            f"train={len(self.train_idx)} val={len(self.val_idx)} test={len(self.test_idx)} "
            f"human={human} bot={bot}"
        )

    @staticmethod
    def _split_indices(labels: torch.Tensor, split: str, split_seed: int):
        import numpy as np

        all_idx = np.arange(labels.size(0))
        if split == "paper_70_20_10":
            rng = np.random.RandomState(split_seed)
            shuffled = rng.permutation(all_idx)
            train_end = int(0.7 * labels.size(0))
            val_end = int(0.9 * labels.size(0))
            train_np = shuffled[:train_end]
            val_np = shuffled[train_end:val_end]
            test_np = shuffled[val_end:]
        elif split == "stratified_70_10_20":
            from sklearn.model_selection import train_test_split

            label_np = labels.cpu().numpy()
            train_np, temp_np = train_test_split(
                all_idx,
                test_size=0.30,
                stratify=label_np,
                random_state=42,
            )
            val_np, test_np = train_test_split(
                temp_np,
                test_size=2 / 3,
                stratify=label_np[temp_np],
                random_state=42,
            )
        else:
            raise ValueError(f"unknown MGTAB split: {split}")
        return (
            torch.from_numpy(train_np).long(),
            torch.from_numpy(val_np).long(),
            torch.from_numpy(test_np).long(),
        )

    @staticmethod
    def _standardize(x: torch.Tensor, train_idx: torch.Tensor) -> torch.Tensor:
        mu = x[train_idx.cpu()].mean(dim=0, keepdim=True)
        std = x[train_idx.cpu()].std(dim=0, keepdim=True).clamp(min=1e-7)
        return (x - mu) / std
