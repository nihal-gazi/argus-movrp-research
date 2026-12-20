"""
Fast Vectorized Probabilistic KL-Divergence Latent Clustering Loss for ARGUS-MOVRP (Exp 29).

Maps each edge point e to an 8D Gaussian q(z_e) = N(mu_e, sigma_e^2 I) evaluated against
orthogonal valid solution cluster Gaussians P_truck and P_drone (with calibrated KL margin
thresholds so Incorrect edges are pushed away in KL divergence without collapsing to 0):
  1. Class-balanced KL-threshold Cross-Entropy on logits [-C, -KL(q||P_truck)/tau, -KL(q||P_drone)/tau]
     (smooth optimization avoiding origin saddle points).
  2. Within-cluster log(1 + KL) tightening pulling Truck & Drone edges into sharp high-density
     balls ready for unsupervised DBSCAN.
  3. Wide noise uncertainty calibration (sigma_noise ~ 1.4) + exact GPU k-NN dispersion on
     Incorrect edges so DBSCAN rejects >= 90-98% of Incorrect edges as noise (-1).
"""

from typing import Dict
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.edge_cloud_dataset import LABEL_INCORRECT, LABEL_TRUCK, LABEL_DRONE


def kl_diag_gaussian(
    mu_p: torch.Tensor,
    log_sig_p: torch.Tensor,
    mu_q: torch.Tensor,
    log_sig_q: torch.Tensor,
) -> torch.Tensor:
    """Closed-form KL divergence D_KL(N(mu_p, sig_p^2) || N(mu_q, sig_q^2)) summed over last dim."""
    var_p = torch.exp(2.0 * log_sig_p).clamp(min=1e-6)
    var_q = torch.exp(2.0 * log_sig_q).clamp(min=1e-6)
    diff2 = (mu_q - mu_p).pow(2)
    kl_dim = 0.5 * ((var_p + diff2) / var_q - 1.0 + 2.0 * (log_sig_q - log_sig_p))
    return kl_dim.sum(dim=-1).clamp(min=0.0)


def sym_jeffreys_kl(
    mu_a: torch.Tensor,
    log_sig_a: torch.Tensor,
    mu_b: torch.Tensor,
    log_sig_b: torch.Tensor,
) -> torch.Tensor:
    """Symmetric Jeffreys KL: 0.5 * (KL(A || B) + KL(B || A)) >= 0."""
    var_a = torch.exp(2.0 * log_sig_a).clamp(min=1e-6)
    var_b = torch.exp(2.0 * log_sig_b).clamp(min=1e-6)
    diff2 = (mu_a - mu_b).pow(2)
    term = 0.25 * ((var_a + diff2) / var_b + (var_b + diff2) / var_a - 2.0)
    return term.sum(dim=-1).clamp(min=0.0)


class ProbabilisticKLClusterLoss(nn.Module):
    """Vectorized Gaussian KL separation & DBSCAN density-shaping loss."""

    def __init__(
        self,
        sigma_sol: float = 0.40,
        sigma_noise: float = 1.40,
        tau: float = 4.0,
        bg_threshold_logit: float = -3.0,
        knn_k: int = 6,
        disp_radius: float = 0.90,
        w_ce: float = 2.0,
        w_tight: float = 0.30,
        w_sig_n: float = 0.15,
        w_disp: float = 0.45,
        w_box: float = 0.05,
    ):
        super().__init__()
        self.log_sigma_sol = math.log(sigma_sol)
        self.var_sol = float(sigma_sol ** 2)
        self.log_sigma_noise = math.log(sigma_noise)
        self.tau = float(tau)
        self.bg_logit = float(bg_threshold_logit)
        self.knn_k = int(knn_k)
        self.disp_radius = float(disp_radius)
        self.w_ce = float(w_ce)
        self.w_tight = float(w_tight)
        self.w_sig_n = float(w_sig_n)
        self.w_disp = float(w_disp)
        self.w_box = float(w_box)

        a_t = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
        a_d = torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32)
        self.register_buffer("anchor_truck", a_t)
        self.register_buffer("anchor_drone", a_d)
        self.register_buffer("ce_weights", torch.tensor([1.0, 15.0, 14.0], dtype=torch.float32))

    def forward(
        self,
        mu: torch.Tensor,
        log_sigma: torch.Tensor,
        labels: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        B, M, D = mu.shape
        device = mu.device
        a_t = self.anchor_truck.view(1, 1, D)
        a_d = self.anchor_drone.view(1, 1, D)
        var_q = torch.exp(2.0 * log_sigma).clamp(min=1e-6)

        # Exact D_KL(q_e || P_truck) and D_KL(q_e || P_drone) across (B, M)
        kl_t = 0.5 * ((var_q + (a_t - mu).pow(2)) / self.var_sol - 1.0 + 2.0 * (self.log_sigma_sol - log_sigma)).sum(-1)
        kl_d = 0.5 * ((var_q + (a_d - mu).pow(2)) / self.var_sol - 1.0 + 2.0 * (self.log_sigma_sol - log_sigma)).sum(-1)

        # Thresholded KL classification logits (Noise wins when far in KL from BOTH clusters)
        bg = torch.full_like(kl_t, self.bg_logit)
        logits = torch.stack([bg, -kl_t / self.tau, -kl_d / self.tau], dim=-1)
        l_ce = F.cross_entropy(logits.reshape(-1, 3), labels.reshape(-1), weight=self.ce_weights)

        mt = (labels == LABEL_TRUCK).float()
        md = (labels == LABEL_DRONE).float()
        mn = (labels == LABEL_INCORRECT).float()

        # Tighten true Truck and Drone clusters in R^8
        l_tight_t = (torch.log1p(kl_t.clamp(min=0.0)) * mt).sum() / mt.sum().clamp(min=1.0)
        l_tight_d = (torch.log1p(kl_d.clamp(min=0.0)) * md).sum() / md.sum().clamp(min=1.0)
        l_tight = l_tight_t + l_tight_d

        # Encourage wide noise variance (sigma ~ 1.4) + local k-NN dispersion to defeat spurious DBSCAN blobs
        l_sig_n = ((log_sigma - self.log_sigma_noise).pow(2).mean(dim=-1) * mn).sum() / mn.sum().clamp(min=1.0)

        k_eff = min(self.knn_k, max(1, M - 1))
        # Find exact k-NN indices without materializing (B, M, M) on the autograd tape (saves ~3-6 GB at N=75..100)
        with torch.no_grad():
            mu_det = mu.detach()
            nbr_idx = torch.empty((B, M, k_eff), device=device, dtype=torch.long)
            row_chunk = 1024
            for b in range(B):
                mb = mu_det[b]
                for s in range(0, M, row_chunk):
                    e = min(M, s + row_chunk)
                    d_chunk = torch.cdist(mb[s:e], mb, p=2)
                    cols = torch.arange(s, e, device=device)
                    d_chunk[torch.arange(e - s, device=device), cols] = 1e4
                    _, top_i = torch.topk(-d_chunk, k=k_eff, dim=-1)
                    nbr_idx[b, s:e] = top_i
        b_idx = torch.arange(B, device=device).view(B, 1, 1)
        mu_nbr = mu[b_idx, nbr_idx]  # (B, M, k_eff, D)
        nn_dists = torch.cdist(
            mu.reshape(B * M, 1, D),
            mu_nbr.reshape(B * M, k_eff, D),
            p=2,
        ).reshape(B, M, k_eff)
        l_disp = (F.relu(self.disp_radius - nn_dists).mean(dim=-1) * mn).sum() / mn.sum().clamp(min=1.0)
        l_box = (F.relu(torch.norm(mu, dim=-1) - 5.0).pow(2) * mn).sum() / mn.sum().clamp(min=1.0)

        total = (
            self.w_ce * l_ce
            + self.w_tight * l_tight
            + self.w_sig_n * l_sig_n
            + self.w_disp * l_disp
            + self.w_box * l_box
        )

        # Track mean KL separation between Incorrect edges and nearest active cluster anchor
        min_kl_c2i = torch.minimum(kl_t, kl_d)
        mean_kl_c2i = (min_kl_c2i * mn).sum() / mn.sum().clamp(min=1.0)

        return {
            "loss": total,
            "l_ce": l_ce.detach(),
            "l_tight": l_tight.detach(),
            "l_disp": l_disp.detach(),
            "l_sig_n": l_sig_n.detach(),
            "mean_kl_c2i": mean_kl_c2i.detach(),
        }
