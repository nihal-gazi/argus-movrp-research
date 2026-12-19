"""
External ML/DL Baseline Edge Classifiers for MD-VRP (`ARGUS-Global` Benchmarks).

Provides two architecture-distinct external neural baselines sharing the identical
26-D directed edge point cloud representation, weighted cross-entropy supervision,
and downstream `ARGUS-BB2` causal physical decoder:
  1. `EdgeMLPClassifier`: Purely pointwise Pre-LN residual MLP (no graph attention or
     neighborhood message passing), isolating the raw utility of the 26-D features.
  2. `EdgeGATNet`: Multi-head Edge-Augmented Graph Attention Network (`GATv2`-style)
     performing O(N^2) node-level neighborhood message passing with coupled edge updates.
"""

import math
from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.edge_cloud_dataset import build_directed_edge_pairs


class _ResidualMLPBlock(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(self.norm(x))


class EdgeMLPClassifier(nn.Module):
    """
    Pointwise Edge-MLP Baseline (No Attention / No Message Passing).
    Classifies each directed edge independently from its 26-D feature vector.
    """

    def __init__(
        self,
        in_dim: int = 26,
        d_model: int = 208,
        num_layers: int = 4,
        mlp_ratio: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.blocks = nn.ModuleList([
            _ResidualMLPBlock(d_model=d_model, hidden_dim=d_model * mlp_ratio, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.norm_out = nn.LayerNorm(d_model)
        self.cls_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 3),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(features)
        for blk in self.blocks:
            h = blk(h)
        return self.cls_head(self.norm_out(h))


class _EdgeGATv2Layer(nn.Module):
    """
    Edge-Augmented Multi-Head GATv2 Message-Passing Layer over N nodes and N x N directed edges.
    Uses O(N^2) node-neighborhood attention conditioned on evolving edge states e_{uv}.
    """

    def __init__(self, d_model: int = 128, nhead: int = 4, dropout: float = 0.1):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model={d_model} must be divisible by nhead={nhead}")
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout = float(dropout)

        self.norm_n = nn.LayerNorm(d_model)
        self.norm_e = nn.LayerNorm(d_model)

        self.w_src = nn.Linear(d_model, d_model)
        self.w_dst = nn.Linear(d_model, d_model)
        self.w_edge_k = nn.Linear(d_model, d_model)
        self.attn_vec = nn.Parameter(torch.empty(nhead, self.head_dim))
        nn.init.xavier_uniform_(self.attn_vec)

        self.w_val = nn.Linear(d_model, d_model)
        self.w_edge_v = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.norm_n2 = nn.LayerNorm(d_model)
        self.node_ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
            nn.Dropout(dropout),
        )

        self.norm_e2 = nn.LayerNorm(3 * d_model)
        self.edge_mlp = nn.Sequential(
            nn.Linear(3 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, h: torch.Tensor, e_mat: torch.Tensor, self_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N, D = h.shape
        H, Hd = self.nhead, self.head_dim

        hn = self.norm_n(h)
        en = self.norm_e(e_mat)

        q = self.w_src(hn).view(B, N, H, Hd).unsqueeze(2)      # (B, N, 1, H, Hd)
        k = self.w_dst(hn).view(B, N, H, Hd).unsqueeze(1)      # (B, 1, N, H, Hd)
        ek = self.w_edge_k(en).view(B, N, N, H, Hd)            # (B, N, N, H, Hd)

        z = F.leaky_relu(q + k + ek, negative_slope=0.2)
        logits = (z * self.attn_vec.view(1, 1, 1, H, Hd)).sum(dim=-1) / math.sqrt(Hd)  # (B, N, N, H)
        logits = logits.float().masked_fill(self_mask, float("-inf"))
        alpha = F.softmax(logits, dim=2).to(hn.dtype)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)

        v = self.w_val(hn).view(B, 1, N, H, Hd) + self.w_edge_v(en).view(B, N, N, H, Hd)
        msg = (alpha.unsqueeze(-1) * v).sum(dim=2).reshape(B, N, D)
        h = h + F.dropout(self.out_proj(msg), p=self.dropout, training=self.training)
        h = h + self.node_ffn(self.norm_n2(h))

        # Coupled edge representation update combining updated endpoint states and previous edge state
        hu = h.unsqueeze(2).expand(B, N, N, D)
        hv = h.unsqueeze(1).expand(B, N, N, D)
        e_in = torch.cat([hu, hv, e_mat], dim=-1)
        e_mat = e_mat + self.edge_mlp(self.norm_e2(e_in))
        return h, e_mat


class EdgeGATNet(nn.Module):
    """
    Standard Graph Attention Network (GATv2 + Edge Updates) Baseline.
    Operates via O(N^2) node-level neighborhood message passing rather than O(M^2)
    unmasked global edge-to-edge self-attention.
    """

    def __init__(
        self,
        in_dim: int = 26,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.edge_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.node_init = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.layers = nn.ModuleList([
            _EdgeGATv2Layer(d_model=d_model, nhead=nhead, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.norm_out = nn.LayerNorm(d_model)
        self.cls_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 3),
        )
        self._pair_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_pairs(self, N: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        if N not in self._pair_cache:
            u_np, v_np, _ = build_directed_edge_pairs(N)
            self._pair_cache[N] = (
                torch.from_numpy(u_np).long(),
                torch.from_numpy(v_np).long(),
            )
        u_t, v_t = self._pair_cache[N]
        if u_t.device != device:
            u_t, v_t = u_t.to(device), v_t.to(device)
            self._pair_cache[N] = (u_t, v_t)
        return u_t, v_t

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        B, M, _ = features.shape
        N = int(round(0.5 * (1.0 + math.sqrt(1 + 4 * M))))
        if N * (N - 1) != M:
            raise ValueError(f"Expected complete directed edge count M=N*(N-1), got M={M}")

        u_idx, v_idx = self._get_pairs(N, features.device)
        e_vec = self.edge_proj(features)  # (B, M, D)
        e_mat = torch.zeros((B, N, N, self.d_model), device=features.device, dtype=e_vec.dtype)
        e_mat[:, u_idx, v_idx, :] = e_vec

        denom = float(max(1, N - 1))
        h_out = e_mat.sum(dim=2) / denom
        h_in = e_mat.sum(dim=1) / denom
        h = self.node_init(torch.cat([h_out, h_in], dim=-1))

        self_mask = torch.eye(N, device=features.device, dtype=torch.bool).view(1, N, N, 1)
        for layer in self.layers:
            h, e_mat = layer(h, e_mat, self_mask)

        e_out = e_mat[:, u_idx, v_idx, :]  # (B, M, D)
        return self.cls_head(self.norm_out(e_out))
