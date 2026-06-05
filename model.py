from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import softmax as pyg_softmax

from lorentz import expmap0, logmap0, projx

EPS = 1e-7


class FeatureFuse(nn.Module):
    """Four-way TwiBot feature fusion."""

    def __init__(
        self,
        des_dim: int,
        tweet_dim: int,
        num_dim: int,
        cat_dim: int,
        part_dim: int,
        hidden_dim: int,
        dropout: float,
        mode: str = "clean",
    ):
        super().__init__()
        if mode not in {"clean", "botsthcl"}:
            raise ValueError(f"Unknown fusion mode: {mode}")
        self.mode = mode

        if mode == "botsthcl":
            self.des_proj = nn.Sequential(nn.Linear(des_dim, part_dim), nn.PReLU())
            self.tweet_proj = nn.Sequential(nn.Linear(tweet_dim, part_dim), nn.PReLU())
            self.num_proj = nn.Sequential(nn.Linear(num_dim, part_dim), nn.PReLU())
            self.cat_proj = nn.Sequential(nn.Linear(cat_dim, part_dim), nn.PReLU())
            self.fuse = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.PReLU())
        else:
            self.des_proj = nn.Sequential(nn.Linear(des_dim, part_dim), nn.GELU())
            self.tweet_proj = nn.Sequential(nn.Linear(tweet_dim, part_dim), nn.GELU())
            self.num_proj = nn.Sequential(nn.Linear(num_dim, part_dim), nn.GELU())
            self.cat_proj = nn.Sequential(nn.Linear(cat_dim, part_dim), nn.GELU())
            self.fuse = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
            )

    def forward(
        self,
        des: torch.Tensor,
        tweet: torch.Tensor,
        num: torch.Tensor,
        cat: torch.Tensor,
    ) -> torch.Tensor:
        des_h = self.des_proj(des)
        tweet_h = self.tweet_proj(tweet)
        num_h = self.num_proj(num)
        cat_h = self.cat_proj(cat)
        if self.mode == "botsthcl":
            h = torch.cat([num_h, cat_h, des_h, tweet_h], dim=-1)
        else:
            h = torch.cat([des_h, tweet_h, num_h, cat_h], dim=-1)
        return self.fuse(h)


class FlatFeatureFuse(nn.Module):
    """Single-vector feature fusion for datasets such as MGTAB."""

    def __init__(self, feat_dim: int, hidden_dim: int, dropout: float, mode: str = "clean"):
        super().__init__()
        if mode == "botsthcl":
            self.fuse = nn.Sequential(
                nn.Linear(feat_dim, hidden_dim),
                nn.PReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.PReLU(),
            )
        else:
            self.fuse = nn.Sequential(
                nn.Linear(feat_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
            )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.fuse(feat)


class LorentzOriginLayer(nn.Module):
    """PPT-style Lorentz origin aggregation."""

    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.linear = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        K: torch.Tensor,
        num_nodes: int,
    ) -> torch.Tensor:
        src, dst = edge_index
        device = x.device
        loop = torch.arange(num_nodes, device=device)
        src = torch.cat([src, loop])
        dst = torch.cat([dst, loop])

        v = logmap0(x, K)
        gamma = x[:, 0:1]
        v_src = v[src]
        g_src = gamma[src]

        numer = x.new_zeros(num_nodes, v.size(-1))
        denom = x.new_zeros(num_nodes, 1)
        idx = dst.unsqueeze(-1)
        numer.scatter_add_(0, idx.expand_as(v_src), g_src * v_src)
        denom.scatter_add_(0, idx, g_src)
        c = numer / denom.clamp(min=EPS)

        h = self.norm(v + self.dropout(F.gelu(self.linear(c))))
        return projx(expmap0(h, K), K)


class HyperbolicAttentionLayer(nn.Module):
    """Tangent-space hyperbolic GAT layer.

    Maps neighbours to origin tangent space via logmap0, computes GAT-style
    attention weights, aggregates, then maps back with expmap0.
    """

    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.W   = nn.Linear(dim, dim)
        self.att = nn.Linear(2 * dim, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        K: torch.Tensor,
        num_nodes: int,
    ) -> torch.Tensor:
        src, dst = edge_index
        device = x.device
        loop = torch.arange(num_nodes, device=device)
        src = torch.cat([src, loop])
        dst = torch.cat([dst, loop])

        v  = logmap0(x, K)                    # [N, dim]  tangent vectors
        Wv = self.W(v)                         # [N, dim]

        Wv_src = Wv[src]                       # [E+N, dim]
        Wv_dst = Wv[dst]                       # [E+N, dim]

        # attention score: a^T [Wv_dst || Wv_src]
        e = F.leaky_relu(
            self.att(torch.cat([Wv_dst, Wv_src], dim=-1)).squeeze(-1),
            negative_slope=0.2,
        )                                      # [E+N]

        alpha = pyg_softmax(e, dst, num_nodes=num_nodes)  # [E+N]
        alpha = self.dropout(alpha)            # edge dropout

        D = Wv.size(-1)
        agg = x.new_zeros(num_nodes, D)
        agg.scatter_add_(0, dst.unsqueeze(-1).expand(-1, D),
                         alpha.unsqueeze(-1) * Wv_src)

        h = self.dropout(F.gelu(agg))
        return projx(expmap0(h, K), K)


class CleanXHGCN(nn.Module):
    def __init__(
        self,
        des_dim: int = 768,
        tweet_dim: int = 768,
        num_dim: int = 5,
        cat_dim: int = 3,
        part_dim: int = 32,
        hidden_dim: int = 128,
        num_layers: int = 1,
        K_main: float = 0.01,
        K_cl: float = 1.0,
        proj_dim: int = 32,
        temperature: float = 0.1,
        dropout: float = 0.2,
        input_scale: float | None = None,
        fusion_mode: str = "clean",
        pre_hyp_norm: float | None = None,
        flat_feat_dim: int | None = None,
        layer_type: str = "origin",
    ):
        super().__init__()
        assert hidden_dim == part_dim * 4
        self.hidden_dim = hidden_dim
        self.temperature = temperature
        self.input_scale = 1.0 / math.sqrt(hidden_dim) if input_scale is None else float(input_scale)
        self.pre_hyp_norm = None if pre_hyp_norm is None or pre_hyp_norm <= 0 else float(pre_hyp_norm)

        self.register_buffer("K_main", torch.tensor(float(K_main)))
        self.register_buffer("K_cl", torch.tensor(float(K_cl)))

        self.is_flat_input = flat_feat_dim is not None
        if self.is_flat_input:
            self.fuse = FlatFeatureFuse(int(flat_feat_dim), hidden_dim, dropout, fusion_mode)
        else:
            self.fuse = FeatureFuse(des_dim, tweet_dim, num_dim, cat_dim, part_dim, hidden_dim, dropout, fusion_mode)
        if layer_type == "hat":
            self.layers = nn.ModuleList([HyperbolicAttentionLayer(hidden_dim, dropout) for _ in range(num_layers)])
        else:
            self.layers = nn.ModuleList([LorentzOriginLayer(hidden_dim, dropout) for _ in range(num_layers)])
        self.projector = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, proj_dim),
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )
        self.reset_parameters()

    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def encode(
        self,
        h0: torch.Tensor,
        edge_index: torch.Tensor,
        num_nodes: int,
        K: torch.Tensor,
    ) -> torch.Tensor:
        h_hyp = h0
        if self.pre_hyp_norm is not None:
            norm = h_hyp.norm(dim=-1, keepdim=True).clamp(min=EPS)
            factor = (self.pre_hyp_norm / norm).clamp(max=1.0)
            h_hyp = h_hyp * factor
        x = projx(expmap0(h_hyp * self.input_scale, K), K)
        for layer in self.layers:
            x = layer(x, edge_index, K, num_nodes)
        return logmap0(x, K)

    def encode_with_residual(
        self,
        h0: torch.Tensor,
        edge_index: torch.Tensor,
        num_nodes: int,
        K: torch.Tensor,
    ) -> torch.Tensor:
        z = self.encode(h0, edge_index, num_nodes, K)
        return z + h0

    def cl_loss(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        if z1.size(0) < 2:
            return z1.new_zeros(())
        tau = max(float(self.temperature), EPS)
        q1 = F.normalize(self.projector(z1), dim=-1)
        q2 = F.normalize(self.projector(z2), dim=-1)
        logits = q1 @ q2.t() / tau
        target = torch.arange(z1.size(0), device=z1.device)
        return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.t(), target))

    def forward(
        self,
        des: torch.Tensor,
        tweet: torch.Tensor,
        num: torch.Tensor,
        cat: torch.Tensor,
        edge_index: torch.Tensor,
        num_nodes: int,
        batch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.is_flat_input:
            h0 = self.fuse(des)
        else:
            h0 = self.fuse(des, tweet, num, cat)
        z_main = self.encode_with_residual(h0, edge_index, num_nodes, self.K_main)
        z_cl = self.encode_with_residual(h0, edge_index, num_nodes, self.K_cl)

        z_target = z_main[:batch_size]
        logits = self.classifier(z_target)
        loss_cl = self.cl_loss(z_target, z_cl[:batch_size])
        return logits, loss_cl
