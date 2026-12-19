"""
Controlled Ablations (ARGUS-Global vs. ARGUS-Sparse vs. BCE-Transformer)
and External ML/DL Baselines (Edge-GAT GNN, Pointwise Edge-MLP) +
Statistical Significance Evaluation (Paired Wilcoxon + 95% Bootstrap CIs)
on Unified Causal MD-VRP (`elsevier_v3`).
"""

import os
import sys
import json
import time
import math
import argparse
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, Any, List, Tuple, Sequence

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score, average_precision_score

EXP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

from src.edge_cloud_dataset import EdgeCloudMOVRPDataset, build_directed_edge_pairs, LABEL_INCORRECT, LABEL_TRUCK, LABEL_DRONE
from src.argus_global_encoder import ARGUSPointCloudEncoder, SelfAttentionBlock
from src.external_baselines import EdgeMLPClassifier, EdgeGATNet
from src.kl_loss import ProbabilisticKLClusterLoss
from src.dbscan_eval import compute_anchor_kl_ranking_metrics, evaluate_suite_dbscan, tune_dbscan_on_val
from src.elsevier_dataset_gen import AirtightMultiDroneScheduler
from src.elsevier_argus_pipeline import (
    ALL_TRAIN_SCALES,
    ALL_OOD_SCALES,
    DEFAULT_TRAIN_BATCH_SIZES,
    resolve_elsevier_root,
    compute_pooled_feature_stats,
    load_multiscale_tensors,
    reconstruct_elsevier_instance,
    decode_kl_guided_elsevier,
    _build_tour_and_promote,
    run_warmstart_alns_trajectory,
    run_argus_guided_alns,
)


class BCEEdgeTransformer(nn.Module):
    """
    Controlled Deterministic Baseline: exact same 4-layer Global Pre-LN Transformer backbone
    as `ARGUSPointCloudEncoder`, replacing 8D Gaussian KL clustering + k-NN dispersion with a
    standard 3-class linear edge classifier trained via weighted Cross-Entropy.
    """

    def __init__(
        self,
        in_dim: int = 26,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.attention_mode = "global"
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([
            SelfAttentionBlock(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout)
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
            h = blk(h, attn_mask=None)
        return self.cls_head(self.norm_out(h))


def _load_ablation_splits(root: str, scales: Sequence[int], max_tr=None, max_ev=None):
    """Loads identical N=32 & N=50 train/val/test/ood splits with pooled normalization."""
    fmean, fstd = compute_pooled_feature_stats(root, scales, max_per_scale=max_tr)
    data = {}
    for split, cap in [("train", max_tr), ("val", max_ev), ("test_unseen", max_ev), ("test_ood_clustered", max_ev)]:
        keep_meta = split in ("test_unseen", "test_ood_clustered")
        d = load_multiscale_tensors(root, split, scales, fmean, fstd, keep_routing_metadata=keep_meta, max_per_scale=cap)
        # Preserve midpoints explicitly for ARGUS-Sparse spatial Euclidean masks
        for sc in scales:
            pt_path = os.path.join(root, split, f"scale_n{sc}_{split}.pt")
            raw = torch.load(pt_path, map_location="cpu", weights_only=False)
            g_lim = d[sc]["num_graphs"]
            nf = raw["node_f"][:g_lim].float()
            u_np, v_np, _ = build_directed_edge_pairs(int(sc))
            u_t = torch.from_numpy(u_np)
            v_t = torch.from_numpy(v_np)
            d[sc]["midpoints"] = 0.5 * (nf[:, u_t, :2] + nf[:, v_t, :2])
            d[sc]["edge_u_arr"] = u_np
            d[sc]["edge_v_arr"] = v_np
            del raw
        data[split] = d
    return fmean, fstd, data


def _eval_bce_probs(logits_all: np.ndarray, labels_all: np.ndarray) -> Dict[str, float]:
    """Computes AUROC / PR-AUC identically to `compute_anchor_kl_ranking_metrics` for BCE logits."""
    au_t, ap_t, au_d, ap_d, au_s, ap_s = [], [], [], [], [], []
    for g in range(logits_all.shape[0]):
        lg = logits_all[g].astype(np.float64)
        lg = lg - lg.max(axis=-1, keepdims=True)
        pr = np.exp(lg)
        pr /= pr.sum(axis=-1, keepdims=True)
        sc_t, sc_d, sc_s = pr[:, 1], pr[:, 2], pr[:, 1] + pr[:, 2]
        lbl = labels_all[g]
        yt = (lbl == LABEL_TRUCK).astype(np.int64)
        yd = (lbl == LABEL_DRONE).astype(np.int64)
        ys = (lbl > 0).astype(np.int64)
        if 0 < yt.sum() < len(yt):
            au_t.append(float(roc_auc_score(yt, sc_t))); ap_t.append(float(average_precision_score(yt, sc_t)))
        if 0 < yd.sum() < len(yd):
            au_d.append(float(roc_auc_score(yd, sc_d))); ap_d.append(float(average_precision_score(yd, sc_d)))
        if 0 < ys.sum() < len(ys):
            au_s.append(float(roc_auc_score(ys, sc_s))); ap_s.append(float(average_precision_score(ys, sc_s)))
    return {
        "anchor_kl_truck_auroc": float(np.mean(au_t)),
        "anchor_kl_truck_prauc": float(np.mean(ap_t)),
        "anchor_kl_drone_auroc": float(np.mean(au_d)),
        "anchor_kl_drone_prauc": float(np.mean(ap_d)),
        "anchor_kl_signal_auroc": float(np.mean(au_s)),
        "anchor_kl_signal_prauc": float(np.mean(ap_s)),
    }


def train_and_eval_ablation_variant(
    variant_name: str,
    kind: str,
    train_data: Dict[int, Dict[str, Any]],
    val_data: Dict[int, Dict[str, Any]],
    test_unseen: Dict[int, Dict[str, Any]],
    test_ood: Dict[int, Dict[str, Any]],
    ckpt_path: str,
    device: torch.device,
    epochs: int = 25,
    lr: float = 1e-3,
    seed: int = 42,
) -> Dict[str, Any]:
    """Trains or resumes one controlled ablation variant on identical N=32 & N=50 splits."""
    ab_batch = {32: 16, 50: 8}
    torch.manual_seed(seed); np.random.seed(seed)
    is_point_ce = kind in ("bce", "gat", "mlp")

    if kind == "bce":
        model: nn.Module = BCEEdgeTransformer(in_dim=26, d_model=128, nhead=4, num_layers=4, dim_feedforward=512, dropout=0.1).to(device)
        ce_w = torch.tensor([1.0, 15.0, 14.0], dtype=torch.float32, device=device)
    elif kind == "gat":
        model = EdgeGATNet(in_dim=26, d_model=128, nhead=4, num_layers=4, dropout=0.1).to(device)
        ce_w = torch.tensor([1.0, 15.0, 14.0], dtype=torch.float32, device=device)
    elif kind == "mlp":
        model = EdgeMLPClassifier(in_dim=26, d_model=208, num_layers=4, mlp_ratio=2, dropout=0.1).to(device)
        ce_w = torch.tensor([1.0, 15.0, 14.0], dtype=torch.float32, device=device)
    else:
        attn_mode = "sparse" if kind == "sparse" else "global"
        model = ARGUSPointCloudEncoder(in_dim=26, d_model=128, nhead=4, num_layers=4, dim_feedforward=512, latent_dim=8, dropout=0.1, attention_mode=attn_mode, sparse_radius=0.20).to(device)
        kl_loss_fn = ProbabilisticKLClusterLoss().to(device)

    n_params = sum(p.numel() for p in model.parameters())
    use_amp = device.type == "cuda"

    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        train_sec = float(ckpt.get("train_sec", 0.0))
        print(f"[+] Loaded cached ablation `{variant_name}` ({n_params:,} params, train_sec={train_sec:.1f}s)")
    else:
        print(f"\n[*] Training Ablation `{variant_name}` (kind={kind}, params={n_params:,}, epochs={epochs})...")
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        def _lr_lam(ep_i: int) -> float:
            if ep_i < 1:
                return 0.5 + 0.5 * float(ep_i + 1)
            prog = float(ep_i) / float(max(1, epochs - 1))
            return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lam)
        rng = np.random.default_rng(seed)

        best_score, best_state = -1e9, None
        t0 = time.perf_counter()
        for ep in range(1, epochs + 1):
            t_ep0 = time.perf_counter()
            model.train()
            batches = []
            for sc, ent in train_data.items():
                perm = rng.permutation(ent["num_graphs"])
                bs = ab_batch[sc]
                for i in range(0, ent["num_graphs"], bs):
                    batches.append((sc, perm[i : i + bs]))
            rng.shuffle(batches)

            tr_losses = []
            for sc, idx in batches:
                ent = train_data[sc]
                it = torch.as_tensor(idx, dtype=torch.long)
                xb = ent["features"][it].to(device, non_blocking=True)
                yb = ent["labels"][it].long().to(device, non_blocking=True)
                mb = ent["midpoints"][it].to(device, non_blocking=True) if kind == "sparse" else None

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    if is_point_ce:
                        logits = model(xb)
                    else:
                        mu, lv = model(xb, midpoints=mb)
                if is_point_ce:
                    loss = F.cross_entropy(logits.float().reshape(-1, 3), yb.reshape(-1), weight=ce_w)
                else:
                    loss = kl_loss_fn(mu.float(), lv.float(), yb)["loss"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                tr_losses.append(float(loss.detach()))
            sched.step()

            if ep == 1 or ep % 5 == 0 or ep == epochs:
                model.eval()
                tr_aus, dr_aus = [], []
                with torch.no_grad():
                    for sc, ent in val_data.items():
                        bs = ab_batch[sc]
                        outs_a, outs_b = [], []
                        for i in range(0, ent["num_graphs"], bs):
                            xb = ent["features"][i : i + bs].to(device)
                            mb = ent["midpoints"][i : i + bs].to(device) if kind == "sparse" else None
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                                if is_point_ce:
                                    outs_a.append(model(xb).float().cpu().numpy())
                                else:
                                    m, l = model(xb, midpoints=mb)
                                    outs_a.append(m.float().cpu().numpy()); outs_b.append(l.float().cpu().numpy())
                        lbl_v = ent["labels"].numpy().astype(np.int64)
                        rk = _eval_bce_probs(np.concatenate(outs_a, 0), lbl_v) if is_point_ce else compute_anchor_kl_ranking_metrics(np.concatenate(outs_a, 0), np.concatenate(outs_b, 0), lbl_v)
                        tr_aus.append(rk["anchor_kl_truck_auroc"]); dr_aus.append(rk["anchor_kl_drone_auroc"])
                vsc = 0.55 * float(np.mean(tr_aus)) + 0.45 * float(np.mean(dr_aus))
                if vsc > best_score:
                    best_score = vsc
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                print(f"  [{variant_name}] Ep {ep:2d}/{epochs} ({time.perf_counter()-t_ep0:.1f}s) | tr={np.mean(tr_losses):.3f} | Val TrAU={np.mean(tr_aus):.4f} DrAU={np.mean(dr_aus):.4f}")

        train_sec = time.perf_counter() - t0
        if best_state is not None:
            model.load_state_dict(best_state)
        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
        torch.save({"model_state_dict": model.state_dict(), "train_sec": train_sec}, ckpt_path)

    # Evaluate cleanly on test_unseen & test_ood_clustered (N=32, 50)
    model.eval()
    sched_phys = AirtightMultiDroneScheduler(num_drones=3)
    val_db_params: Dict[int, Tuple[float, int]] = {}
    if not is_point_ce:
        for sc, ent in sorted(val_data.items()):
            bs = ab_batch[sc]
            mv, lv = [], []
            with torch.no_grad():
                for i in range(0, ent["num_graphs"], bs):
                    xb = ent["features"][i : i + bs].to(device)
                    mb = ent["midpoints"][i : i + bs].to(device) if kind == "sparse" else None
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        m, l = model(xb, midpoints=mb)
                    mv.append(m.float().cpu().numpy()); lv.append(l.float().cpu().numpy())
            ge, gm, _ = tune_dbscan_on_val(
                np.concatenate(mv, 0), np.concatenate(lv, 0), ent["labels"].numpy().astype(np.int64),
                eps_grid=(0.15, 0.22, 0.30, 0.45), min_samples_grid=(3, 4, 6),
            )
            val_db_params[sc] = (ge, gm)

    out: Dict[str, Any] = {"variant": variant_name, "kind": kind, "params": n_params, "train_sec": train_sec, "splits": {}}
    for sp_name, sp_dict in [("test_unseen", test_unseen), ("test_ood_clustered", test_ood)]:
        out["splits"][sp_name] = {}
        for sc, ent in sorted(sp_dict.items()):
            bs = ab_batch[sc]
            outs_a, outs_b = [], []
            with torch.no_grad():
                for i in range(0, ent["num_graphs"], bs):
                    xb = ent["features"][i : i + bs].to(device)
                    mb = ent["midpoints"][i : i + bs].to(device) if kind == "sparse" else None
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        if is_point_ce:
                            outs_a.append(model(xb).float().cpu().numpy())
                        else:
                            m, l = model(xb, midpoints=mb)
                            outs_a.append(m.float().cpu().numpy()); outs_b.append(l.float().cpu().numpy())
            lbl_np = ent["labels"].numpy().astype(np.int64)
            eu, ev = ent["edge_u_arr"], ent["edge_v_arr"]
            alns_gt = ent["makespans"]

            db_metrics: Dict[str, Any] = {}
            if is_point_ce:
                logits_np = np.concatenate(outs_a, 0)
                rk = _eval_bce_probs(logits_np, lbl_np)
                ms_list = []
                for g in range(ent["num_graphs"]):
                    inst = reconstruct_elsevier_instance(ent["node_f"][g], ent["pair_f"][g], g)
                    lg = logits_np[g].astype(np.float64); lg -= lg.max(axis=-1, keepdims=True)
                    pr = np.exp(lg); pr /= pr.sum(axis=-1, keepdims=True)
                    cands = [
                        _build_tour_and_promote(inst, eu, ev, pr[:, 1], pr[:, 2], sched_phys, 0.45, True, f"{variant_name}-2Opt", backbone_2opt=False),
                        _build_tour_and_promote(inst, eu, ev, pr[:, 1], pr[:, 2], sched_phys, 0.40, True, f"{variant_name}-BB2", backbone_2opt=True),
                    ]
                    best_s = min(cands, key=lambda s: float(s["makespan_sec"]))
                    ms_list.append(float(best_s["makespan_min"]))
            else:
                mu_np, ls_np = np.concatenate(outs_a, 0), np.concatenate(outs_b, 0)
                rk = compute_anchor_kl_ranking_metrics(mu_np, ls_np, lbl_np)
                ge, gm = val_db_params[sc]
                db_res = evaluate_suite_dbscan(mu_np, ls_np, lbl_np, eps=ge, min_samples=gm, compute_latent=True)
                db_metrics = {
                    "dbscan_eps": ge, "dbscan_ms": gm,
                    "truck_f1_mean": float(db_res["truck_f1_mean"]),
                    "drone_f1_mean": float(db_res["drone_f1_mean"]),
                    "signal_f1_mean": float(db_res["signal_f1_mean"]),
                    "ari_mean": float(db_res["ari_mean"]),
                    "mean_kl_c2i_mean": float(db_res["mean_kl_c2i_mean"]),
                }
                ms_list = []
                for g in range(ent["num_graphs"]):
                    inst = reconstruct_elsevier_instance(ent["node_f"][g], ent["pair_f"][g], g)
                    best_s = decode_kl_guided_elsevier(inst, eu, ev, mu_np[g], ls_np[g], sched_phys, apply_2opt=True)
                    ms_list.append(float(best_s["makespan_min"]))

            ms_arr = np.asarray(ms_list, dtype=np.float64)
            gaps = 100.0 * (ms_arr - alns_gt) / np.maximum(1e-6, alns_gt)
            out["splits"][sp_name][str(sc)] = {
                **rk,
                **db_metrics,
                "makespan_mean_min": float(ms_arr.mean()),
                "gap_vs_alns_pct": float(gaps.mean()),
                "per_graph_makespans": ms_arr.tolist(),
            }
            db_str = f" | ARI={db_metrics['ari_mean']:+.3f} SigF1={db_metrics['signal_f1_mean']:.3f}" if db_metrics else ""
            print(f"  [{variant_name} | {sp_name} N={sc}] TrAU={rk['anchor_kl_truck_auroc']:.4f} DrAU={rk['anchor_kl_drone_auroc']:.4f} | TrPR={rk['anchor_kl_truck_prauc']:.4f} DrPR={rk['anchor_kl_drone_prauc']:.4f}{db_str} | 1Shot={ms_arr.mean():.2f}m ({gaps.mean():+.2f}%)")
    return out


def _flagship_alns_worker(task: Tuple[Any, ...]) -> Dict[str, Any]:
    """Runs BOTH Plain Warm-Start ALNS and ARGUS-Guided ALNS from identical BB2 init & seed."""
    g, nf, pf, eu, ev, mu_g, ls_g, seed, iters = task
    inst = reconstruct_elsevier_instance(nf, pf, g, name_prefix="sig")
    sched = AirtightMultiDroneScheduler(num_drones=3)
    t0 = time.perf_counter()
    init_sol = decode_kl_guided_elsevier(inst, eu, ev, mu_g, ls_g, sched, apply_2opt=True)
    ov_ms = (time.perf_counter() - t0) * 1000.0

    sn_plain = run_warmstart_alns_trajectory(inst, init_sol, checkpoint_iterations=iters, seed=seed, init_overhead_ms=ov_ms)
    sn_guided = run_argus_guided_alns(inst, init_sol, eu, ev, mu_g, ls_g, checkpoint_iterations=iters, seed=seed, init_overhead_ms=ov_ms)
    return {
        "g": g,
        "init_ms": float(init_sol["makespan_min"]),
        "init_lat": ov_ms,
        "plain": {int(k): (float(v["makespan_min"]), float(v["total_latency_ms"])) for k, v in sn_plain.items()},
        "guided": {int(k): (float(v["makespan_min"]), float(v["total_latency_ms"])) for k, v in sn_guided.items()},
    }


def _paired_stats(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 42) -> Dict[str, Any]:
    """Paired statistical comparison (a - b: negative means `a` achieves lower makespan than `b`)."""
    diff = a - b
    mean_d = float(diff.mean())
    med_d = float(np.median(diff))
    win_pct = float(100.0 * np.mean(diff < -1e-6))
    tie_pct = float(100.0 * np.mean(np.abs(diff) <= 1e-6))
    loss_pct = float(100.0 * np.mean(diff > 1e-6))
    nz = diff[np.abs(diff) > 1e-9]
    if len(nz) >= 3:
        _, p_val = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
        p_val = float(p_val)
    else:
        p_val = 1.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))
    return {
        "n": int(len(diff)),
        "mean_diff_min": mean_d,
        "median_diff_min": med_d,
        "ci95_low_min": ci_lo,
        "ci95_high_min": ci_hi,
        "win_pct": win_pct,
        "tie_pct": tie_pct,
        "loss_pct": loss_pct,
        "wilcoxon_p": p_val,
    }


def main():
    parser = argparse.ArgumentParser(description="Controlled ablations + Flagship Guided-ALNS & Wilcoxon suite")
    parser.add_argument("--data_dir", type=str, default=os.path.join(EXP_DIR, "data", "elsevier_v3"))
    parser.add_argument("--ablation_epochs", type=int, default=25)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--skip_ablations", action="store_true")
    parser.add_argument("--skip_flagship", action="store_true")
    args = parser.parse_args()

    t_wall0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = resolve_elsevier_root(args.data_dir)
    res_dir = os.path.join(EXP_DIR, "results")
    ckpt_dir = os.path.join(EXP_DIR, "checkpoints")
    suffix = "_smoke" if args.smoke else ""
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    max_tr = 20 if args.smoke else None
    max_ev = 6 if args.smoke else None
    ab_ep = 2 if args.smoke else args.ablation_epochs

    ablation_results: Dict[str, Any] = {}
    if not args.skip_ablations:
        print("\n================ PART 1: CONTROLLED 5-WAY ABLATION & EXTERNAL BASELINES (N=32 & N=50) ================")
        _, _, ab_splits = _load_ablation_splits(root, (32, 50), max_tr=max_tr, max_ev=max_ev)
        variants = [
            ("ARGUS_Global_Matched", "global"),
            ("ARGUS_Sparse_CERN", "sparse"),
            ("BCE_Transformer_Global", "bce"),
            ("Edge_GAT_GNN", "gat"),
            ("Edge_MLP_NoAttn", "mlp"),
        ]
        for vname, kind in variants:
            cp = os.path.join(ckpt_dir, f"ablation_{vname.lower()}{suffix}.pt")
            ablation_results[vname] = train_and_eval_ablation_variant(
                vname, kind, ab_splits["train"], ab_splits["val"],
                ab_splits["test_unseen"], ab_splits["test_ood_clustered"],
                cp, device, epochs=ab_ep, lr=1e-3, seed=42,
            )

        # Paired tests comparing ARGUS-Global against internal ablations & external baselines on 1-shot routing
        ab_stats = {}
        for sp_name in ("test_unseen", "test_ood_clustered"):
            ab_stats[sp_name] = {}
            for sc in ("32", "50"):
                ms_g = np.asarray(ablation_results["ARGUS_Global_Matched"]["splits"][sp_name][sc]["per_graph_makespans"])
                ms_s = np.asarray(ablation_results["ARGUS_Sparse_CERN"]["splits"][sp_name][sc]["per_graph_makespans"])
                ms_b = np.asarray(ablation_results["BCE_Transformer_Global"]["splits"][sp_name][sc]["per_graph_makespans"])
                ms_gat = np.asarray(ablation_results["Edge_GAT_GNN"]["splits"][sp_name][sc]["per_graph_makespans"])
                ms_mlp = np.asarray(ablation_results["Edge_MLP_NoAttn"]["splits"][sp_name][sc]["per_graph_makespans"])
                ab_stats[sp_name][sc] = {
                    "global_vs_sparse": _paired_stats(ms_g, ms_s),
                    "global_vs_bce": _paired_stats(ms_g, ms_b),
                    "global_vs_gat": _paired_stats(ms_g, ms_gat),
                    "global_vs_mlp": _paired_stats(ms_g, ms_mlp),
                }
        ablation_results["paired_stats"] = ab_stats
        del ab_splits

    # Part 2: Flagship 50-Epoch ARGUS-Global + BB2 + Uncertainty Destroy + Wilcoxon across ALL 1,050 Test Graphs
    out_path = os.path.join(res_dir, f"elsevier_ablations_and_significance{suffix}.json")
    existing_out: Dict[str, Any] = {}
    if os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            existing_out = json.load(f)

    if args.skip_flagship:
        flagship_out = existing_out.get("flagship_guided_and_significance", {})
    else:
        print("\n================ PART 2: FLAGSHIP ARGUS-GUIDED ALNS & WILCOXON SIGNIFICANCE ================")
        best_ckpt_path = os.path.join(ckpt_dir, "argus_global_elsevier_best_smoke.pt" if args.smoke else "argus_global_elsevier_best.pt")
        ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
        fmean, fstd = ckpt["feat_mean"], ckpt["feat_std"]
        model = ARGUSPointCloudEncoder(in_dim=26, d_model=128, nhead=4, num_layers=4, dim_feedforward=512, latent_dim=8, dropout=0.1, attention_mode="global").to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        iters = (0, 50, 100, 150, 200)
        flagship_out = {}
        for split_name, scales in [("test_unseen", ALL_TRAIN_SCALES), ("test_ood_clustered", ALL_OOD_SCALES)]:
            print(f"\n--- Evaluating Flagship on {split_name} ---")
            sp_data = load_multiscale_tensors(root, split_name, scales, fmean, fstd, keep_routing_metadata=True, max_per_scale=max_ev)
            flagship_out[split_name] = {}
            for sc, ent in sorted(sp_data.items()):
                G = ent["num_graphs"]
                bs = DEFAULT_TRAIN_BATCH_SIZES.get(sc, 4)
                mus, lss = [], []
                with torch.no_grad():
                    for i in range(0, G, bs):
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                            m, l = model(ent["features"][i : i + bs].to(device))
                        mus.append(m.float().cpu().numpy()); lss.append(l.float().cpu().numpy())
                mu_np, ls_np = np.concatenate(mus, 0), np.concatenate(lss, 0)

                tasks = [
                    (g, ent["node_f"][g], ent["pair_f"][g], ent["edge_u"], ent["edge_v"], mu_np[g], ls_np[g], 42 + g, iters)
                    for g in range(G)
                ]
                n_wrk = min(args.workers, G)
                if n_wrk > 1 and G >= 4:
                    with ProcessPoolExecutor(max_workers=n_wrk) as ex:
                        res = list(ex.map(_flagship_alns_worker, tasks))
                else:
                    res = [_flagship_alns_worker(t) for t in tasks]

                alns_gt = ent["makespans"]
                cp_curves = ent.get("checkpoint_curves", {})
                sc0 = cp_curves[0]["makespans"] if 0 in cp_curves else np.full(G, np.nan)
                sc50 = cp_curves[50]["makespans"] if 50 in cp_curves else np.full(G, np.nan)
                sc200 = cp_curves[200]["makespans"] if 200 in cp_curves else np.full(G, np.nan)
                sc300 = cp_curves[300]["makespans"] if 300 in cp_curves else np.full(G, np.nan)

                plain_by_it = {it: np.asarray([r["plain"][it][0] for r in res], dtype=np.float64) for it in iters}
                guided_by_it = {it: np.asarray([r["guided"][it][0] for r in res], dtype=np.float64) for it in iters}
                plain_lat_it = {it: float(np.mean([r["plain"][it][1] for r in res])) for it in iters}
                guided_lat_it = {it: float(np.mean([r["guided"][it][1] for r in res])) for it in iters}

                stats = {
                    "bb2_init_vs_scratch0": _paired_stats(guided_by_it[0], sc0),
                    "plain50_vs_scratch50": _paired_stats(plain_by_it[50], sc50),
                    "guided50_vs_scratch50": _paired_stats(guided_by_it[50], sc50),
                    "plain200_vs_scratch200": _paired_stats(plain_by_it[200], sc200),
                    "guided200_vs_scratch200": _paired_stats(guided_by_it[200], sc200),
                    "guided200_vs_scratch300": _paired_stats(guided_by_it[200], sc300),
                    "guided200_vs_plain200": _paired_stats(guided_by_it[200], plain_by_it[200]),
                    "guided200_vs_gt500": _paired_stats(guided_by_it[200], alns_gt),
                }

                flagship_out[split_name][str(sc)] = {
                    "num_graphs": G,
                    "scratch_means": {
                        "0": float(sc0.mean()), "50": float(sc50.mean()), "200": float(sc200.mean()),
                        "300": float(sc300.mean()), "gt_final": float(alns_gt.mean()),
                    },
                    "plain_warm_means": {str(it): float(plain_by_it[it].mean()) for it in iters},
                    "plain_warm_gaps_pct": {str(it): float(np.mean(100.0 * (plain_by_it[it] - alns_gt) / alns_gt)) for it in iters},
                    "plain_warm_lat_ms": {str(it): plain_lat_it[it] for it in iters},
                    "guided_means": {str(it): float(guided_by_it[it].mean()) for it in iters},
                    "guided_gaps_pct": {str(it): float(np.mean(100.0 * (guided_by_it[it] - alns_gt) / alns_gt)) for it in iters},
                    "guided_lat_ms": {str(it): guided_lat_it[it] for it in iters},
                    "paired_significance": stats,
                }
                s_200 = stats["guided200_vs_scratch200"]
                s_300 = stats["guided200_vs_scratch300"]
                s_op = stats["guided200_vs_plain200"]
                print(
                    f"  N={sc:3d} ({G:3d}g): Init={guided_by_it[0].mean():.2f}m(vs S0={sc0.mean():.2f}m) | "
                    f"@50: G={guided_by_it[50].mean():.2f}m P={plain_by_it[50].mean():.2f}m S={sc50.mean():.2f}m | "
                    f"@200: G={guided_by_it[200].mean():.2f}m P={plain_by_it[200].mean():.2f}m S={sc200.mean():.2f}m S300={sc300.mean():.2f}m GT={alns_gt.mean():.2f}m "
                    f"| p(G vs S200)={s_200['wilcoxon_p']:.2e}, p(G vs S300)={s_300['wilcoxon_p']:.2e}, p(G vs P)={s_op['wilcoxon_p']:.2e}"
                )
            del sp_data

    # Strip heavy per_graph arrays before JSON save (keep summary crisp & compact)
    for vn in ablation_results:
        if vn == "paired_stats":
            continue
        for sp in ablation_results[vn]["splits"].values():
            for sc_d in sp.values():
                sc_d.pop("per_graph_makespans", None)

    payload = {
        "config": {**vars(args), "wall_sec": float(time.perf_counter() - t_wall0)},
        "ablations": existing_out.get("ablations", {}) if args.skip_ablations else ablation_results,
        "flagship_guided_and_significance": flagship_out,
    }
    if "matched_runtime_benchmark" in existing_out:
        payload["matched_runtime_benchmark"] = existing_out["matched_runtime_benchmark"]

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[+] Saved ablations & Wilcoxon results in {(time.perf_counter()-t_wall0)/60:.2f} min -> {out_path}")


if __name__ == "__main__":
    main()
