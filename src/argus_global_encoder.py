"""
ARGUS Global-Attention & Sparse-Attention Point-Cloud Encoders for MOVRP (Exp 29).

- `attention_mode="global"`: Full dense O(M^2) global self-attention over all M = N*(N-1)
  directed candidate edges (no sparse mask), allowing long-range tour & multi-hop drone reasoning.
- `attention_mode="sparse"`: Controlled CERN-ARGUS baseline restricting self-attention via
  the binary Euclidean neighborhood mask M_{ij} = 1{||mid_i - mid_j||_2 <= R} (Eq. 1 & 2).

Both output diagonal 8D Gaussian parameters `(mu, log_sigma)` in R^8 for KL-divergence training
and unsupervised DBSCAN solution clustering.
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttentionBlock(nn.Module):
    """Pre-LN Transformer block using PyTorch SDPA for global or sparse-masked self-attention."""

    def __init__(self, d_model: int = 128, nhead: int = 4, dim_feedforward: int = 512, dropout: float = 0.1):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model={d_model} must be divisible by nhead={nhead}")
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout = float(dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, M, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, M, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, H, M, Hd)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, M, D)
        x = x + F.dropout(self.out_proj(attn_out), p=self.dropout, training=self.training)
        x = x + self.ffn(self.norm2(x))
        return x


class ARGUSPointCloudEncoder(nn.Module):
    """
    Encodes an unordered candidate-edge point cloud (B, M, in_dim) into probabilistic 8D Gaussians
    `(mu, log_sigma)` in R^(B, M, latent_dim).
    """

    def __init__(
        self,
        in_dim: int = 26,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 4,
        dim_feedforward: int = 512,
        latent_dim: int = 8,
        dropout: float = 0.1,
        attention_mode: str = "global",
        sparse_radius: float = 0.20,
    ):
        super().__init__()
        if attention_mode not in ("global", "sparse"):
            raise ValueError(f"attention_mode must be 'global' or 'sparse', got {attention_mode!r}")

        self.attention_mode = attention_mode
        self.sparse_radius = float(sparse_radius)
        self.latent_dim = int(latent_dim)

        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.blocks = nn.ModuleList(
            [SelfAttentionBlock(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout)
             for _ in range(num_layers)]
        )
        self.norm_out = nn.LayerNorm(d_model)

        self.mu_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Linear(64, latent_dim),
        )
        self.log_sigma_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Linear(64, latent_dim),
        )

    def build_sparse_mask(self, midpoints: torch.Tensor) -> torch.Tensor:
        """
        Builds CERN-ARGUS Eq. (1) binary neighborhood mask from edge 2D midpoints:
        M_{ij} = True iff ||mid_i - mid_j||_2 <= R (always preserving self-attention M_{ii} = True).
        Returns bool tensor of shape (B, 1, M, M).
        """
        dists = torch.cdist(midpoints, midpoints, p=2)  # (B, M, M)
        mask = dists <= self.sparse_radius
        eye = torch.eye(midpoints.shape[1], device=midpoints.device, dtype=torch.bool).unsqueeze(0)
        return (mask | eye).unsqueeze(1)

    def forward(
        self,
        features: torch.Tensor,
        midpoints: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            features: (B, M, 17) normalized directed-edge features
            midpoints: (B, M, 2) spatial midpoints, used only when attention_mode == 'sparse'
        Returns:
            mu: (B, M, 8) Gaussian means in latent space
            log_sigma: (B, M, 8) Gaussian log standard deviations bounded in [-4.0, 2.0]
        """
        attn_mask: Optional[torch.Tensor] = None
        if self.attention_mode == "sparse":
            if midpoints is None:
                raise ValueError("midpoints must be provided when attention_mode == 'sparse'")
            attn_mask = self.build_sparse_mask(midpoints)

        h = self.input_proj(features)
        for blk in self.blocks:
            h = blk(h, attn_mask=attn_mask)
        h = self.norm_out(h)

        mu = self.mu_head(h)
        # Smoothly bound log_sigma in [-4.0, +2.0] -> sigma in [0.0183, 7.39]
        log_sigma = -1.0 + 3.0 * torch.tanh(self.log_sigma_head(h))
        return mu, log_sigma
