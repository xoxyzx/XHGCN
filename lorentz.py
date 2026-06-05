"""
Pure Lorentz (hyperboloid) math — no geoopt dependency.

Hyperboloid model H^n_K with curvature K > 0:
  H^n_K = { x ∈ R^{n+1} : <x,x>_L = -1/K,  x_0 > 0 }
  <x,y>_L  =  -x_0 y_0  +  Σ_{i=1}^n x_i y_i      (Lorentz inner product)

All functions accept K as a scalar Tensor (on the same device as inputs).
Spatial dimension d means points live in R^{d+1} (time + d space coords).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

EPS = 1e-7


# ---------------------------------------------------------------------------
# Core Lorentz operations
# ---------------------------------------------------------------------------

def lorentz_inner(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """<x,y>_L, returns shape [..., 1]."""
    return -x[..., :1] * y[..., :1] + (x[..., 1:] * y[..., 1:]).sum(dim=-1, keepdim=True)


def projx(x: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """
    Project x onto H^n_K by recomputing the time coordinate.
    Keeps the spatial part and sets x_0 = sqrt(||x_s||^2 + 1/K).
    """
    xs = x[..., 1:]
    x0 = (xs.pow(2).sum(dim=-1, keepdim=True) + 1.0 / K).clamp(min=EPS).sqrt()
    return torch.cat([x0, xs], dim=-1)


def expmap0(v: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """
    Exp map at the origin o = (1/√K, 0, …, 0).
    v : [..., d]  spatial tangent vector at origin  (time component = 0)
    returns : [..., d+1]  point on H^n_K
    """
    sqrtK = K.clamp(min=EPS).sqrt()
    vnorm = v.norm(dim=-1, keepdim=True).clamp(min=EPS)
    theta = sqrtK * vnorm                              # [..., 1]
    x0 = theta.cosh() / sqrtK                       # [..., 1]
    xs = (theta.sinh() / (sqrtK * vnorm)) * v       # [..., d]
    return torch.cat([x0, xs], dim=-1)


def logmap0(x: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """
    Log map at the origin back to tangent space (spatial part only).
    x : [..., d+1]  point on H^n_K
    returns : [..., d]  spatial tangent vector at origin
    """
    sqrtK = K.clamp(min=EPS).sqrt()
    x0 = x[..., :1]
    xs = x[..., 1:]
    # clamp with margin 1e-3 to keep acosh gradient bounded
    alpha = (sqrtK * x0).clamp(min=1.0 + 1e-3)
    theta = alpha.acosh()                            # [..., 1]
    scale = theta / theta.sinh().clamp(min=EPS)     # θ / sinh(θ)
    return scale * xs


def lorentz_dist(x: torch.Tensor, y: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """
    Lorentz distance d(x,y) = (1/√K) * acosh(-K * <x,y>_L).
    x, y : [..., d+1]
    returns : [...]
    """
    sqrtK = K.clamp(min=EPS).sqrt()
    inner = (K * lorentz_inner(x, y)).squeeze(-1)   # [...]
    # clamp margin 1e-3: acosh gradient = 1/sqrt((1+m)^2-1) ≈ 1/sqrt(2m)
    # m=1e-7 → grad≈2236 (explodes);  m=1e-3 → grad≈22 (safe)
    inner = inner.clamp(max=-(1.0 + 1e-3))
    return (-inner).acosh() / sqrtK


# ---------------------------------------------------------------------------
# Aggregation helper (Lorentz-factor weighted tangent-space mean)
# ---------------------------------------------------------------------------

def logmap(x: torch.Tensor, y: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """
    Log map at arbitrary base point x: maps y → tangent vector at x.
    x, y : [..., d+1]  points on H^n_K
    returns : [..., d+1]  tangent vector v s.t. <v, x>_L = 0
    When x ≈ y, result ≈ 0 (handled by d→0 dominating u_norm).
    """
    inner  = lorentz_inner(x, y)                          # [..., 1]
    d      = lorentz_dist(x, y, K).unsqueeze(-1)          # [..., 1]
    u      = y + inner / K * x                            # tangent direction
    u_norm = lorentz_inner(u, u).clamp(min=EPS).sqrt()    # Lorentz norm ≥ 0
    return d * u / u_norm                                  # 0 when d=0


def expmap(x: torch.Tensor, v: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """
    Exp map at arbitrary base point x.
    When v ≈ 0 (no neighbours), lim is x (handled via torch.where).
    """
    sqrtK  = K.clamp(min=EPS).sqrt()
    v_norm = lorentz_inner(v, v).clamp(min=EPS).sqrt()    # clamp(min=EPS) for stable grad
    theta  = (v_norm / sqrtK).clamp(max=8.0)              # clamp: cosh(8)≈1490, no overflow
    safe_vn = v_norm.clamp(min=EPS)
    coef    = sqrtK * theta.sinh() / safe_vn
    coef    = torch.where(v_norm > EPS, coef, torch.ones_like(coef))
    return theta.cosh() * x + coef * v


def lorentz_einstein_midpoint(
    x:         torch.Tensor,   # [N, d+1]  on H^n_K
    src:       torch.Tensor,   # [E]
    dst:       torch.Tensor,   # [E]
    num_nodes: int,
    K:         torch.Tensor,
) -> torch.Tensor:
    """
    Einstein midpoint aggregation on the Lorentz hyperboloid.

    Lorentz factor:  γ_j = √K · x_j^{(0)}
    Weighted sum:    S_i  = Σ_{j∈N(i)} γ_j x_j
    Projection:      x̄_i  = projx(S_i / Σ γ_j)

    Cheaper than per-node logmap/expmap and directly operates on
    manifold points (no tangent-space roundtrip in the aggregation step).
    """
    sqrtK = K.clamp(min=EPS).sqrt()
    gamma  = sqrtK * x[:, 0:1]          # [N, 1]  Lorentz factors

    gamma_src = gamma[src]               # [E, 1]
    x_src     = x[src]                   # [E, d+1]

    D = x.size(-1)
    numer = x.new_zeros(num_nodes, D)
    denom = x.new_zeros(num_nodes, 1)

    idx = dst.unsqueeze(-1)
    numer.scatter_add_(0, idx.expand_as(x_src), gamma_src * x_src)
    denom.scatter_add_(0, idx,                  gamma_src)

    x_mean = numer / denom.clamp(min=EPS)   # [N, d+1]  not yet on manifold
    return projx(x_mean, K)


def lorentz_agg(
    h_tan,           # unused (kept for API compat), pass None
    x_hyp: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    num_nodes: int,
    K: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,   # [E+N] attention weights (softmaxed)
    src_aug: torch.Tensor | None = None,   # pre-computed augmented src (with self-loops)
    dst_aug: torch.Tensor | None = None,   # pre-computed augmented dst
) -> torch.Tensor:
    """
    Per-node tangent space aggregation (HGCN Chami 2019 style).

    For each node i, maps neighbours j into i's local tangent space via
    logmap_{x_i}(x_j), takes a uniform mean, then maps back with expmap_{x_i}.
    logmap_{x_i}(x_i) = 0, so self-loops contribute nothing to the mean
    but we include them in the denominator so isolated nodes stay put.

    x_hyp : [N, d+1]  current hyperboloid embeddings
    src, dst : [E]
    K : curvature tensor (required for per-node logmap/expmap)
    Returns aggregated [N, d+1] on the hyperboloid.
    """
    if K is None:
        raise ValueError("K required for per-node lorentz_agg")

    D   = x_hyp.size(-1)
    dev = x_hyp.device

    # build augmented indices (with self-loops) if not provided
    if src_aug is None or dst_aug is None:
        self_idx = torch.arange(num_nodes, device=dev)
        src_aug  = torch.cat([src, self_idx])
        dst_aug  = torch.cat([dst, self_idx])

    # per-edge logmap_{x_i}(x_j)
    v_edge = logmap(x_hyp[dst_aug], x_hyp[src_aug], K)   # [E+N, d+1]

    # weighted or uniform aggregation
    agg = torch.zeros(num_nodes, D, device=dev, dtype=x_hyp.dtype)
    if weights is not None:
        # attention: weighted sum (weights sum to 1 per node via softmax)
        agg.scatter_add_(0, dst_aug.unsqueeze(-1).expand(-1, D),
                         v_edge * weights.unsqueeze(-1))
        v_mean = agg
    else:
        # uniform mean
        count = torch.zeros(num_nodes, device=dev, dtype=x_hyp.dtype)
        agg.scatter_add_(0, dst_aug.unsqueeze(-1).expand(-1, D), v_edge)
        count.scatter_add_(0, dst_aug, torch.ones(dst_aug.size(0), device=dev, dtype=x_hyp.dtype))
        v_mean = agg / count.unsqueeze(-1).clamp(min=EPS)

    # clamp Lorentz norm to avoid cosh/sinh overflow
    v_norm   = lorentz_inner(v_mean, v_mean).clamp(min=EPS).sqrt()
    max_norm = 6.0 * K.clamp(min=EPS).sqrt()
    v_mean   = torch.where(v_norm > max_norm,
                           v_mean * max_norm / v_norm.clamp(min=EPS), v_mean)

    return projx(expmap(x_hyp, v_mean, K), K)
