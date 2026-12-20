"""
Multi-Scale ARGUS-Global Training, Validation Tuning & Full MD-VRP v3 Benchmark Suite.

Trains one unified ARGUS-Global encoder (831K params, unmasked O(M^2) FlashAttention,
Gaussian KL divergence separation in R^8 + k-NN noise dispersion) across all 15,000
`MDVRP_15K` training instances (N = 12, 20, 32, 50, 75, 100), then runs:
  1. Strict validation DBSCAN hyperparameter tuning (both global & per-scale) on 850 val graphs.
  2. Full clustering, KL separation, and gain-over-random analysis on 850 `test_unseen`
     uniform graphs + 200 `test_ood_clustered` out-of-distribution graphs.
  3. Unified `mdvrp_simulator` causal-physics routing & warm-start ALNS anytime curves
     vs Pure Truck 2-Opt, NN+Savings (Iter=0), and Scratch TrueALNSSolver (50..500 iters).
"""

import gc
import os
import sys
import json
import time
import math
import argparse
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, Any, List, Tuple, Sequence

# Guard BLAS threads so spawned ALNS evaluation workers remain lightweight
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

from src.argus_global_encoder import ARGUSPointCloudEncoder
from src.kl_loss import ProbabilisticKLClusterLoss
from src.dbscan_eval import (
    evaluate_suite_dbscan,
    evaluate_graph_clustering,
    run_dbscan_single,
    compute_anchor_kl_ranking_metrics,
)
from src.mdvrp_simulator import AirtightMultiDroneScheduler, TrueALNSSolver
from src.bb2_pipeline import (
    ALL_TRAIN_SCALES,
    ALL_OOD_SCALES,
    DEFAULT_TRAIN_BATCH_SIZES,
    resolve_data_root,
    compute_pooled_feature_stats,
    load_multiscale_tensors,
    encode_scale_embeddings,
    reconstruct_instance,
    decode_dbscan,
    decode_kl_guided,
    extract_launch_ordered_sorties,
    run_warmstart_alns_trajectory,
)


def _warmstart_worker(task: Tuple[Any, ...]) -> Dict[str, Any]:
    """Torch-free process worker for parallel warm-start ALNS trajectory evaluation."""
    g_idx, nf, pf, tour, sorties_raw, seed, warm_iters, overhead_ms = task
    inst = reconstruct_instance(nf, pf, idx=g_idx, name_prefix="eval")
    init_sol = {"truck_tour": tour, "drone_sorties": sorties_raw}
    snaps = run_warmstart_alns_trajectory(
        inst,
        init_sol,
        checkpoint_iterations=warm_iters,
        seed=seed,
        init_overhead_ms=overhead_ms,
    )
    out: Dict[str, Any] = {"g": g_idx, "curves": {}}
    for it, sol in snaps.items():
        out["curves"][int(it)] = {
            "makespan_min": float(sol["makespan_min"]),
            "latency_ms": float(sol["total_latency_ms"]),
            "num_sorties": int(sol.get("num_sorties", len(sol.get("drone_sorties", [])))),
            "is_feasible": bool(sol["is_feasible"]),
        }
    return out


def _scratch_alns_worker(task: Tuple[Any, ...]) -> Dict[str, Any]:
    """Matched-CPU baseline worker running Scratch TrueALNSSolver at identical hardware load."""
    g_idx, nf, pf, seed, cps = task
    inst = reconstruct_instance(nf, pf, idx=g_idx, name_prefix="scratch")
    solver = TrueALNSSolver(num_drones=3, iterations=max(cps))
    snaps, _ = solver.solve_trajectory(inst, checkpoint_iterations=list(cps), seed=seed)
    return {
        int(it): {
            "makespan_min": float(sol["makespan_min"]),
            "latency_ms": float(sol["total_latency_ms"]),
        }
        for it, sol in snaps.items()
    }


def compute_fast_val_metrics(
    model: ARGUSPointCloudEncoder,
    loss_fn: ProbabilisticKLClusterLoss,
    val_data: Dict[int, Dict[str, Any]],
    device: torch.device,
    batch_sizes: Dict[int, int],
) -> Tuple[Dict[int, Dict[str, Any]], Dict[str, float]]:
    """Runs fast GPU forward pass across all validation scales (~3-4s total for 850 graphs)."""
    model.eval()
    per_scale: Dict[int, Dict[str, Any]] = {}
    use_amp = device.type == "cuda"

    tr_au, dr_au, sig_au, losses = [], [], [], []
    with torch.no_grad():
        for scale_n, entry in val_data.items():
            feats = entry["features"]
            labels = entry["labels"].long()
            bs = max(1, batch_sizes.get(scale_n, 4))
            mus, lvs, sc_losses = [], [], []
            for i in range(0, len(feats), bs):
                xb = feats[i : i + bs].to(device, non_blocking=True)
                yb = labels[i : i + bs].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    mu, lv = model(xb)
                ld = loss_fn(mu.float(), lv.float(), yb)
                sc_losses.append(float(ld["loss"].detach()))
                mus.append(mu.float().cpu().numpy())
                lvs.append(lv.float().cpu().numpy())

            mu_arr = np.concatenate(mus, axis=0)
            lv_arr = np.concatenate(lvs, axis=0)
            lbl_arr = labels.numpy()
            rk = compute_anchor_kl_ranking_metrics(mu_arr, lv_arr, lbl_arr)

            # Fast closed-form KL gap (mean_kl_c2i) on GPU batch average approx via anchor distances
            per_scale[scale_n] = {
                "mu": mu_arr,
                "ls": lv_arr,
                "lbl": lbl_arr,
                "loss": float(np.mean(sc_losses)),
                **rk,
            }
            tr_au.append(rk["anchor_kl_truck_auroc"])
            dr_au.append(rk["anchor_kl_drone_auroc"])
            sig_au.append(rk["anchor_kl_signal_auroc"])
            losses.append(float(np.mean(sc_losses)))

    agg = {
        "val_loss": float(np.mean(losses)),
        "val_truck_auroc": float(np.mean(tr_au)),
        "val_drone_auroc": float(np.mean(dr_au)),
        "val_signal_auroc": float(np.mean(sig_au)),
    }
    return per_scale, agg


def run_stratified_dbscan_probe(
    val_outputs: Dict[int, Dict[str, Any]],
    eps_grid: Sequence[float] = (0.20, 0.30, 0.45, 0.60),
) -> Dict[str, float]:
    """Quick stratified DBSCAN sanity check on val embeddings during training (zero O(M^2) memory)."""
    f1s, dms, aris = [], [], []
    for scale_n, d in val_outputs.items():
        cap = 40 if scale_n <= 50 else 20
        mu_s = d["mu"][:cap]
        ls_s = d["ls"][:cap]
        lb_s = d["lbl"][:cap]
        best_dm, best_f1, best_ari = -1.0, -1.0, -1.0
        for eps in eps_grid:
            res = evaluate_suite_dbscan(
                mu_s, ls_s, lb_s, eps=eps, min_samples=3, compute_latent=False, precomputed_dists=None
            )
            mf1 = 0.5 * (res["truck_f1_mean"] + res["drone_f1_mean"])
            if (res["double_majority_mean"], mf1, res["ari_mean"]) > (best_dm, best_f1, best_ari):
                best_dm, best_f1, best_ari = res["double_majority_mean"], mf1, res["ari_mean"]
        f1s.append(best_f1)
        dms.append(best_dm)
        aris.append(best_ari)
    return {
        "probe_dm": float(np.mean(dms)),
        "probe_f1": float(np.mean(f1s)),
        "probe_ari": float(np.mean(aris)),
    }


def train_multiscale_argus(
    train_data: Dict[int, Dict[str, Any]],
    val_data: Dict[int, Dict[str, Any]],
    feat_mean: torch.Tensor,
    feat_std: torch.Tensor,
    device: torch.device,
    epochs: int,
    lr: float,
    seed: int,
    batch_sizes: Dict[int, int],
    latest_ckpt_path: str,
    best_ckpt_path: str,
    resume: bool = True,
) -> Tuple[ARGUSPointCloudEncoder, List[Dict[str, Any]]]:
    """Trains unified ARGUS-Global model across all scales with mixed-scale shuffled batches & resume."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = ARGUSPointCloudEncoder(
        in_dim=26,
        d_model=128,
        nhead=4,
        num_layers=4,
        dim_feedforward=512,
        latent_dim=8,
        dropout=0.1,
        attention_mode="global",
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[*] ARGUS-Global initialized on {device} (params={n_params:,})")

    loss_fn = ProbabilisticKLClusterLoss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    # 1-epoch linear warmup + cosine decay down to 3% of peak LR
    warmup_ep = 1
    def _lr_lambda(ep_idx: int) -> float:
        # ep_idx is 0-indexed step at start of epoch -> scheduler.step() at end
        if ep_idx < warmup_ep:
            return 0.25 + 0.75 * float(ep_idx + 1) / float(warmup_ep)
        rem = max(1, epochs - warmup_ep)
        prog = float(ep_idx + 1 - warmup_ep) / float(rem)
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    use_amp = device.type == "cuda"

    history: List[Dict[str, Any]] = []
    start_epoch = 1
    best_score = -1e9
    best_state = None
    prior_elapsed = 0.0

    if resume and os.path.exists(latest_ckpt_path):
        ckpt = torch.load(latest_ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        history = list(ckpt.get("history", []))
        start_epoch = int(ckpt["epoch"]) + 1
        best_score = float(ckpt.get("best_score", -1e9))
        prior_elapsed = float(ckpt.get("elapsed_sec", 0.0))
        if os.path.exists(best_ckpt_path):
            bckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
            best_state = bckpt["model_state_dict"]
        print(f"[+] Resumed checkpoint at epoch {start_epoch - 1}/{epochs} (best_score={best_score:.4f})")

    if start_epoch > epochs:
        if best_state is not None:
            model.load_state_dict(best_state)
        return model, history

    t_session0 = time.perf_counter()
    rng = np.random.default_rng(seed + start_epoch * 997)
    eval_every = 1 if epochs <= 5 else 2
    probe_every = 1 if epochs <= 5 else 10

    for ep in range(start_epoch, epochs + 1):
        t_ep0 = time.perf_counter()
        model.train()

        # Build shuffled cross-scale mini-batches so every epoch mixes N=12..100 cleanly
        batches: List[Tuple[int, np.ndarray]] = []
        for scale_n, entry in train_data.items():
            g_cnt = entry["num_graphs"]
            bs = max(1, batch_sizes.get(scale_n, 4))
            perm = rng.permutation(g_cnt)
            for s_i in range(0, g_cnt, bs):
                batches.append((scale_n, perm[s_i : s_i + bs]))
        rng.shuffle(batches)

        # Per-step metrics stay on the device; one host sync per epoch instead of five per step
        ep_sums = torch.zeros(5, device=device)
        n_steps = 0
        for scale_n, idx in batches:
            entry = train_data[scale_n]
            idx_t = torch.as_tensor(idx, dtype=torch.long, device=entry["features"].device)
            xb = entry["features"][idx_t].to(device, non_blocking=True)
            yb = entry["labels"][idx_t].long().to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                mu, lv = model(xb)
            ld = loss_fn(mu.float(), lv.float(), yb)
            ld["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            ep_sums += torch.stack([
                ld["loss"].detach(), ld["l_ce"], ld["l_tight"], ld["l_disp"], ld["mean_kl_c2i"]
            ]).float()
            n_steps += 1

        ep_loss, ep_ce, ep_tight, ep_disp, ep_kl = (ep_sums / max(1, n_steps)).tolist()

        scheduler.step()
        ep_sec = time.perf_counter() - t_ep0
        tot_sec = prior_elapsed + (time.perf_counter() - t_session0)
        epochs_done = ep - start_epoch + 1
        avg_ep_sec = (time.perf_counter() - t_session0) / max(1, epochs_done)
        eta_min = avg_ep_sec * (epochs - ep) / 60.0

        row: Dict[str, Any] = {
            "epoch": int(ep),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "ep_sec": float(ep_sec),
            "elapsed_sec": float(tot_sec),
            "train_loss": float(ep_loss),
            "train_ce": float(ep_ce),
            "train_tight": float(ep_tight),
            "train_disp": float(ep_disp),
            "train_kl_c2i": float(ep_kl),
        }

        if ep == 1 or ep % eval_every == 0 or ep == epochs:
            val_per_scale, val_agg = compute_fast_val_metrics(model, loss_fn, val_data, device, batch_sizes)
            row.update(val_agg)
            row["val_per_scale_auroc"] = {
                str(s): {
                    "tr": float(d["anchor_kl_truck_auroc"]),
                    "dr": float(d["anchor_kl_drone_auroc"]),
                    "sig": float(d["anchor_kl_signal_auroc"]),
                    "loss": float(d["loss"]),
                }
                for s, d in val_per_scale.items()
            }

            if ep == 1 or ep % probe_every == 0 or ep == epochs:
                probe = run_stratified_dbscan_probe(val_per_scale)
                row.update(probe)

            comp_score = (
                0.55 * val_agg["val_truck_auroc"]
                + 0.45 * val_agg["val_drone_auroc"]
                - 0.03 * val_agg["val_loss"]
            )
            row["val_comp_score"] = float(comp_score)
            is_best = comp_score > best_score
            if is_best:
                best_score = comp_score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                os.makedirs(os.path.dirname(best_ckpt_path), exist_ok=True)
                torch.save(
                    {
                        "epoch": ep,
                        "best_score": best_score,
                        "model_state_dict": best_state,
                        "feat_mean": feat_mean.cpu(),
                        "feat_std": feat_std.cpu(),
                        "history": history + [row],
                    },
                    best_ckpt_path,
                )

            probe_str = (
                f" | Probe(F1={row['probe_f1']:.3f} DM={row['probe_dm']:.3f})"
                if "probe_f1" in row else ""
            )
            print(
                f"  [Ep {ep:2d}/{epochs} | {ep_sec:5.1f}s | ETA {eta_min:5.1f}m] "
                f"tr={row['train_loss']:.3f} kl={row['train_kl_c2i']:.1f} | "
                f"valLoss={val_agg['val_loss']:.3f} TrAU={val_agg['val_truck_auroc']:.4f} "
                f"DrAU={val_agg['val_drone_auroc']:.4f}{probe_str}{' *BEST*' if is_best else ''}"
            )
        else:
            print(
                f"  [Ep {ep:2d}/{epochs} | {ep_sec:5.1f}s | ETA {eta_min:5.1f}m] "
                f"tr={row['train_loss']:.3f} (ce={row['train_ce']:.3f}, t={row['train_tight']:.3f}, d={row['train_disp']:.3f}) "
                f"kl={row['train_kl_c2i']:.1f}"
            )

        history.append(row)
        os.makedirs(os.path.dirname(latest_ckpt_path), exist_ok=True)
        torch.save(
            {
                "epoch": ep,
                "best_score": best_score,
                "elapsed_sec": tot_sec,
                "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "feat_mean": feat_mean.cpu(),
                "feat_std": feat_std.cpu(),
                "history": history,
            },
            latest_ckpt_path,
        )

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def _dbscan_chunk_worker(task: Tuple[np.ndarray, np.ndarray, Tuple[float, ...], Tuple[int, ...]]) -> Dict[Tuple[float, int], Tuple[float, float, float, int]]:
    """Evaluates a chunk of graphs over all (eps, min_samples) combinations using Euclidean KD-tree DBSCAN."""
    mu_chunk, lbl_chunk, eps_grid, ms_grid = task
    totals: Dict[Tuple[float, int], List[float]] = {(float(e), int(m)): [0.0, 0.0, 0.0] for e in eps_grid for m in ms_grid}
    n_g = int(mu_chunk.shape[0])
    for g in range(n_g):
        mu_g = mu_chunk[g]
        lbl_g = lbl_chunk[g]
        for eps in eps_grid:
            for ms in ms_grid:
                preds = run_dbscan_single(mu_g, eps=float(eps), min_samples=int(ms))
                res = evaluate_graph_clustering(preds, lbl_g)
                acc = totals[(float(eps), int(ms))]
                acc[0] += float(res["double_majority"])
                acc[1] += 0.5 * float(res["truck_f1"] + res["drone_f1"])
                acc[2] += float(res["ari"])
    return {k: (v[0], v[1], v[2], n_g) for k, v in totals.items()}


def tune_dbscan_all_scales(
    val_mus: Dict[int, np.ndarray],
    val_lbls: Dict[int, np.ndarray],
    eps_grid: Sequence[float],
    ms_grid: Sequence[int],
    workers: int = 8,
) -> Tuple[Dict[int, Tuple[float, int]], Tuple[float, int]]:
    """
    Parallelized validation DBSCAN tuner: runs one pass over `(scale, eps, ms)` combinations and returns
    both per-scale optimal pairs AND the universal shared `(eps, ms)` across all scales.
    """
    eps_t = tuple(float(e) for e in eps_grid)
    ms_t = tuple(int(m) for m in ms_grid)
    tasks: List[Tuple[int, np.ndarray, np.ndarray]] = []
    for s in sorted(val_mus.keys()):
        mu_s, lbl_s = val_mus[s], val_lbls[s]
        G = int(mu_s.shape[0])
        n_chunks = min(max(1, workers), G)
        chunk_sz = max(1, math.ceil(G / n_chunks))
        for st in range(0, G, chunk_sz):
            tasks.append((int(s), mu_s[st : st + chunk_sz], lbl_s[st : st + chunk_sz]))

    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
            chunk_outs = list(ex.map(_dbscan_chunk_worker, [(t[1], t[2], eps_t, ms_t) for t in tasks]))
    else:
        chunk_outs = [_dbscan_chunk_worker((t[1], t[2], eps_t, ms_t)) for t in tasks]

    per_scale_sums: Dict[int, Dict[Tuple[float, int], List[float]]] = {
        s: {(e, m): [0.0, 0.0, 0.0, 0.0] for e in eps_t for m in ms_t} for s in val_mus
    }
    for (s, _, _), out in zip(tasks, chunk_outs):
        for pair, (dm, f1, ari, ng) in out.items():
            row = per_scale_sums[s][pair]
            row[0] += dm
            row[1] += f1
            row[2] += ari
            row[3] += float(ng)

    per_scale_best: Dict[int, Tuple[float, int]] = {}
    for s, grid_d in per_scale_sums.items():
        best_pair = max(
            grid_d.keys(),
            key=lambda p: (
                round(grid_d[p][0] / max(1.0, grid_d[p][3]), 6),
                round(grid_d[p][1] / max(1.0, grid_d[p][3]), 6),
                round(grid_d[p][2] / max(1.0, grid_d[p][3]), 6),
            ),
        )
        per_scale_best[s] = best_pair

    all_pairs = [(e, m) for e in eps_t for m in ms_t]
    best_shared = max(
        all_pairs,
        key=lambda p: (
            round(float(np.mean([per_scale_sums[s][p][0] / max(1.0, per_scale_sums[s][p][3]) for s in val_mus])), 6),
            round(float(np.mean([per_scale_sums[s][p][1] / max(1.0, per_scale_sums[s][p][3]) for s in val_mus])), 6),
            round(float(np.mean([per_scale_sums[s][p][2] / max(1.0, per_scale_sums[s][p][3]) for s in val_mus])), 6),
        ),
    )
    return per_scale_best, best_shared


def _strip_preds(res: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in res.items() if k != "per_graph_pred_clusters"}


def _evaluate_split_comprehensive(
    split_label: str,
    split_data: Dict[int, Dict[str, Any]],
    model_global: ARGUSPointCloudEncoder,
    model_random: ARGUSPointCloudEncoder,
    val_per_scale_db: Dict[int, Tuple[float, int]],
    val_shared_db: Tuple[float, int],
    val_rand_db: Dict[int, Tuple[float, int]],
    device: torch.device,
    batch_sizes: Dict[int, int],
    warm_iters: Sequence[int] = (0, 50, 100, 200),
    workers: int = 8,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluates Random vs ARGUS-Global clustering, KL AUROC, causal routing, and Warm-Start ALNS across scales."""
    scheduler = AirtightMultiDroneScheduler(num_drones=3)
    results_by_scale: Dict[str, Any] = {}
    print(f"\n================ EVALUATING SPLIT: {split_label} ================")

    for scale_n, entry in sorted(split_data.items()):
        G = entry["num_graphs"]
        bs = max(1, batch_sizes.get(scale_n, 4))
        feats = entry["features"]
        lbl_np = entry["labels"].numpy().astype(np.int64)
        nf_all, pf_all = entry["node_f"], entry["pair_f"]
        edge_u, edge_v = entry["edge_u"], entry["edge_v"]
        alns_gt = entry["makespans"]
        truck2_gt = entry["truck_2opt_min"]
        alns_lat_ms = entry["alns_latency_ms"]

        # 1. Neural GPU inference timing (after warmup batch)
        with torch.no_grad():
            _ = model_global(feats[:1].to(device))
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_inf0 = time.perf_counter()
        mu_g, ls_g = encode_scale_embeddings(model_global, feats, device, bs)
        gpu_ms_per_g = (time.perf_counter() - t_inf0) * 1000.0 / max(1, G)

        mu_r, ls_r = encode_scale_embeddings(model_random, feats, device, bs)

        # 2. Clustering & Latent KL Evaluation (Random Tuned, ARGUS Shared DBSCAN, ARGUS Per-Scale DBSCAN)
        r_eps, r_ms = val_rand_db[scale_n]
        res_rand = evaluate_suite_dbscan(mu_r, ls_r, lbl_np, eps=r_eps, min_samples=r_ms, compute_latent=True)
        res_rand.update(compute_anchor_kl_ranking_metrics(mu_r, ls_r, lbl_np))

        s_eps, s_ms = val_shared_db
        res_glob_shared = evaluate_suite_dbscan(mu_g, ls_g, lbl_np, eps=s_eps, min_samples=s_ms, compute_latent=True)
        res_glob_shared.update(compute_anchor_kl_ranking_metrics(mu_g, ls_g, lbl_np))

        p_eps, p_ms = val_per_scale_db[scale_n]
        if (p_eps, p_ms) == (s_eps, s_ms):
            res_glob_scale = res_glob_shared
        else:
            res_glob_scale = evaluate_suite_dbscan(mu_g, ls_g, lbl_np, eps=p_eps, min_samples=p_ms, compute_latent=False)
            for k in (
                "auroc_knn_density_mean", "auroc_knn_density_std",
                "auroc_neg_sigma_mean", "auroc_neg_sigma_std",
                "mean_kl_c2i_mean", "mean_kl_c2i_std",
                "intra_cluster_radius_mean", "intra_cluster_radius_std",
                "inter_cluster_dist_mean", "inter_cluster_dist_std",
                "anchor_kl_truck_auroc", "anchor_kl_truck_prauc",
                "anchor_kl_drone_auroc", "anchor_kl_drone_prauc",
                "anchor_kl_signal_auroc", "anchor_kl_signal_prauc",
            ):
                if k in res_glob_shared:
                    res_glob_scale[k] = res_glob_shared[k]

        # 3. Causal Physics Routing Decoders (AirtightMultiDroneScheduler)
        #    (a) Random DBSCAN, (b) ARGUS-Global DBSCAN (Per-Scale & Shared), (c) ARGUS-Global KL+2Opt
        ms_rand_db, ms_argus_db, ms_argus_db_shared, ms_argus_kl2 = [], [], [], []
        lat_db_ms, lat_kl2_ms = [], []
        feasible_kl2 = 0
        warm_tasks = []

        preds_rand = res_rand["per_graph_pred_clusters"]
        preds_glob = res_glob_scale["per_graph_pred_clusters"]
        preds_glob_shared = res_glob_shared["per_graph_pred_clusters"]

        for g in range(G):
            inst = reconstruct_instance(nf_all[g], pf_all[g], idx=g, name_prefix=split_label)

            sol_r = decode_dbscan(inst, edge_u, edge_v, preds_rand[g], scheduler, apply_2opt=False)
            ms_rand_db.append(float(sol_r["makespan_min"]))

            t_db0 = time.perf_counter()
            sol_gdb = decode_dbscan(inst, edge_u, edge_v, preds_glob[g], scheduler, apply_2opt=False)
            lat_db_ms.append(gpu_ms_per_g + (time.perf_counter() - t_db0) * 1000.0)
            ms_argus_db.append(float(sol_gdb["makespan_min"]))

            if (p_eps, p_ms) == (s_eps, s_ms):
                ms_argus_db_shared.append(float(sol_gdb["makespan_min"]))
            else:
                sol_gdb_s = decode_dbscan(inst, edge_u, edge_v, preds_glob_shared[g], scheduler, apply_2opt=False)
                ms_argus_db_shared.append(float(sol_gdb_s["makespan_min"]))

            t_k20 = time.perf_counter()
            sol_kl2 = decode_kl_guided(inst, edge_u, edge_v, mu_g[g], ls_g[g], scheduler, apply_2opt=True)
            k2_lat = gpu_ms_per_g + (time.perf_counter() - t_k20) * 1000.0
            lat_kl2_ms.append(k2_lat)
            ms_argus_kl2.append(float(sol_kl2["makespan_min"]))
            if sol_kl2["is_feasible"]:
                feasible_kl2 += 1

            sortie_dicts = extract_launch_ordered_sorties(sol_kl2["drone_sorties"])
            warm_tasks.append((g, nf_all[g], pf_all[g], sol_kl2["truck_tour"], sortie_dicts, seed + g, tuple(warm_iters), k2_lat))

        # 4. Warm-Started TrueALNSSolver Anytime Trajectories (parallel workers)
        warm_curves: Dict[int, Dict[str, Any]] = {}
        if warm_iters:
            n_wrk = min(workers, G)
            if n_wrk > 1 and G >= 8:
                with ProcessPoolExecutor(max_workers=n_wrk) as ex:
                    w_res = list(ex.map(_warmstart_worker, warm_tasks))
            else:
                w_res = [_warmstart_worker(t) for t in warm_tasks]

            for it in warm_iters:
                it_i = int(it)
                arr_ms = np.asarray([r["curves"][it_i]["makespan_min"] for r in w_res], dtype=np.float64)
                arr_lt = np.asarray([r["curves"][it_i]["latency_ms"] for r in w_res], dtype=np.float64)
                gaps = 100.0 * (arr_ms - alns_gt) / np.maximum(1e-6, alns_gt)
                wins = 100.0 * np.mean(arr_ms <= alns_gt + 1e-6)
                warm_curves[it_i] = {
                    "makespan_mean_min": float(arr_ms.mean()),
                    "makespan_std_min": float(arr_ms.std()),
                    "gap_vs_alns_pct": float(gaps.mean()),
                    "win_or_tie_rate_pct": float(wins),
                    "latency_mean_ms": float(arr_lt.mean()),
                }

        # Extract scratch ALNS anytime checkpoints saved inside `.pt`
        scratch_curves: Dict[int, Dict[str, float]] = {}
        if "checkpoint_curves" in entry:
            for it_i, cv in sorted(entry["checkpoint_curves"].items()):
                ms_c = cv["makespans"]
                lt_c = cv["latency_ms"]
                gaps_c = 100.0 * (ms_c - alns_gt) / np.maximum(1e-6, alns_gt)
                scratch_curves[int(it_i)] = {
                    "makespan_mean_min": float(ms_c.mean()),
                    "gap_vs_alns_pct": float(gaps_c.mean()),
                    "latency_mean_ms": float(lt_c.mean()),
                }

        # Matched-CPU Scratch TrueALNSSolver latency calibration on up to 24 instances under identical load
        scratch_matched_curves: Dict[int, Dict[str, float]] = {}
        cps_matched = tuple(sorted(scratch_curves.keys())) if scratch_curves else (0, 50, 200, 300, 500)
        n_cal = min(24, G)
        if n_cal > 0:
            cal_tasks = [(g, nf_all[g], pf_all[g], seed + 50000 + g, cps_matched) for g in range(n_cal)]
            n_wrk_cal = min(workers, n_cal)
            if n_wrk_cal > 1 and n_cal >= 8:
                with ProcessPoolExecutor(max_workers=n_wrk_cal) as ex:
                    c_res = list(ex.map(_scratch_alns_worker, cal_tasks))
            else:
                c_res = [_scratch_alns_worker(t) for t in cal_tasks]
            gt_cal = alns_gt[:n_cal]
            for it_i in cps_matched:
                arr_cm = np.asarray([r[it_i]["makespan_min"] for r in c_res], dtype=np.float64)
                arr_cl = np.asarray([r[it_i]["latency_ms"] for r in c_res], dtype=np.float64)
                scratch_matched_curves[int(it_i)] = {
                    "num_cal_graphs": int(n_cal),
                    "makespan_mean_min": float(arr_cm.mean()),
                    "gap_vs_alns_pct": float(np.mean(100.0 * (arr_cm - gt_cal) / np.maximum(1e-6, gt_cal))),
                    "latency_mean_ms": float(arr_cl.mean()),
                }

        ms_rand_arr = np.asarray(ms_rand_db, dtype=np.float64)
        ms_gdb_arr = np.asarray(ms_argus_db, dtype=np.float64)
        ms_gdb_sh_arr = np.asarray(ms_argus_db_shared, dtype=np.float64)
        ms_kl2_arr = np.asarray(ms_argus_kl2, dtype=np.float64)

        scale_out = {
            "num_nodes": int(scale_n),
            "num_edges": int(entry["num_edges"]),
            "num_graphs": int(G),
            "gpu_infer_ms_per_graph": float(gpu_ms_per_g),
            "dbscan_tuned_shared": {"eps": float(s_eps), "min_samples": int(s_ms)},
            "dbscan_tuned_per_scale": {"eps": float(p_eps), "min_samples": int(p_ms)},
            "dbscan_random_per_scale": {"eps": float(r_eps), "min_samples": int(r_ms)},
            "clustering_random": _strip_preds(res_rand),
            "clustering_argus_shared_eps": _strip_preds(res_glob_shared),
            "clustering_argus_per_scale_eps": _strip_preds(res_glob_scale),
            "routing": {
                "truck_2opt_mean_min": float(truck2_gt.mean()),
                "alns_gt_mean_min": float(alns_gt.mean()),
                "alns_gt_latency_mean_ms": float(alns_lat_ms.mean()),
                "random_dbscan_mean_min": float(ms_rand_arr.mean()),
                "random_dbscan_gap_pct": float(np.mean(100.0 * (ms_rand_arr - alns_gt) / np.maximum(1e-6, alns_gt))),
                "argus_dbscan_mean_min": float(ms_gdb_arr.mean()),
                "argus_dbscan_gap_pct": float(np.mean(100.0 * (ms_gdb_arr - alns_gt) / np.maximum(1e-6, alns_gt))),
                "argus_dbscan_shared_mean_min": float(ms_gdb_sh_arr.mean()),
                "argus_dbscan_shared_gap_pct": float(np.mean(100.0 * (ms_gdb_sh_arr - alns_gt) / np.maximum(1e-6, alns_gt))),
                "argus_dbscan_latency_mean_ms": float(np.mean(lat_db_ms)),
                "argus_kl2opt_mean_min": float(ms_kl2_arr.mean()),
                "argus_kl2opt_gap_pct": float(np.mean(100.0 * (ms_kl2_arr - alns_gt) / np.maximum(1e-6, alns_gt))),
                "argus_kl2opt_latency_mean_ms": float(np.mean(lat_kl2_ms)),
                "argus_kl2opt_feasible_pct": 100.0 * float(feasible_kl2) / max(1, G),
            },
            "scratch_alns_curves": {str(k): v for k, v in scratch_curves.items()},
            "scratch_alns_curves_matched_cpu": {str(k): v for k, v in scratch_matched_curves.items()},
            "argus_warmstart_alns_curves": {str(k): v for k, v in warm_curves.items()},
        }
        results_by_scale[str(scale_n)] = scale_out

        w50 = warm_curves.get(50, {})
        w200 = warm_curves.get(200, {})
        sc0 = scratch_curves.get(0, {})
        print(
            f"  N={scale_n:3d} ({G:3d}g) | "
            f"TrAU: {res_rand['anchor_kl_truck_auroc']:.3f}->{res_glob_scale['anchor_kl_truck_auroc']:.4f} | "
            f"DrAU: {res_rand['anchor_kl_drone_auroc']:.3f}->{res_glob_scale['anchor_kl_drone_auroc']:.4f} | "
            f"DB-F1(Tr/Dr): {res_glob_scale['truck_f1_mean']:.3f}/{res_glob_scale['drone_f1_mean']:.3f} "
            f"DM={res_glob_scale['double_majority_mean']:.3f} ARI={res_glob_scale['ari_mean']:+.3f} | "
            f"Ms: Rand={ms_rand_arr.mean():.1f}m DB={ms_gdb_arr.mean():.1f}m KL2={ms_kl2_arr.mean():.1f}m "
            f"Iter0={sc0.get('makespan_mean_min', 0):.1f}m W50={w50.get('makespan_mean_min', 0):.1f}m "
            f"W200={w200.get('makespan_mean_min', 0):.1f}m GT={alns_gt.mean():.1f}m"
        )

    return results_by_scale


def save_publication_plots(
    history: List[Dict[str, Any]],
    unseen_res: Dict[str, Any],
    ood_res: Dict[str, Any],
    plot_path: str,
):
    """Generates clean 2x2 publication figure covering convergence, AUROC gain, routing gap, and anytime ALNS."""
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.5))
    ax_conv, ax_au, ax_ms, ax_any = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # Panel A: Training & Validation Learning Curve
    ep_va = [r["epoch"] for r in history if "val_truck_auroc" in r]
    ax_conv.plot(ep_va, [r["val_truck_auroc"] for r in history if "val_truck_auroc" in r], "-o", lw=2.0, ms=4, color="#1f77b4", label="Val Truck KL-AUROC")
    ax_conv.plot(ep_va, [r["val_drone_auroc"] for r in history if "val_drone_auroc" in r], "-^", lw=2.0, ms=4, color="#2ca02c", label="Val Drone KL-AUROC")
    ax_conv.plot(ep_va, [r["val_signal_auroc"] for r in history if "val_signal_auroc" in r], "-s", lw=1.8, ms=3.5, color="#9467bd", label="Val Overall Signal AUROC")
    ax_conv.axhline(0.50, color="#d62728", ls="--", lw=1.2, label="Random Chance (0.50)")
    ax_conv.set_xlabel("Epoch (15,000 Multi-Scale Graphs / Epoch)")
    ax_conv.set_ylabel("Latent KL AUROC")
    ax_conv.set_ylim(0.45, 1.02)
    ax_conv.set_title("Multi-Scale ARGUS-Global Learning Curve (Zero Test Leakage)")
    ax_conv.grid(alpha=0.25)
    ax_conv.legend(loc="lower right", fontsize=8.5)

    # Panel B: KL AUROC vs Untrained Random Across Unseen Scales
    scales_s = sorted(unseen_res.keys(), key=int)
    x = np.arange(len(scales_s))
    w = 0.20
    r_tr = [unseen_res[s]["clustering_random"]["anchor_kl_truck_auroc"] for s in scales_s]
    g_tr = [unseen_res[s]["clustering_argus_per_scale_eps"]["anchor_kl_truck_auroc"] for s in scales_s]
    r_dr = [unseen_res[s]["clustering_random"]["anchor_kl_drone_auroc"] for s in scales_s]
    g_dr = [unseen_res[s]["clustering_argus_per_scale_eps"]["anchor_kl_drone_auroc"] for s in scales_s]
    ax_au.bar(x - 1.5 * w, r_tr, width=w, color="#ff9896", label="Random Truck AUROC")
    ax_au.bar(x - 0.5 * w, g_tr, width=w, color="#1f77b4", label="ARGUS-Global Truck AUROC")
    ax_au.bar(x + 0.5 * w, r_dr, width=w, color="#c5b0d5", label="Random Drone AUROC")
    ax_au.bar(x + 1.5 * w, g_dr, width=w, color="#2ca02c", label="ARGUS-Global Drone AUROC")
    for idx_i, (vt, vd) in enumerate(zip(g_tr, g_dr)):
        ax_au.text(idx_i - 0.5 * w, vt + 0.01, f"{vt:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax_au.text(idx_i + 1.5 * w, vd + 0.01, f"{vd:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax_au.set_xticks(x)
    ax_au.set_xticklabels([f"N={s}" for s in scales_s])
    ax_au.set_ylim(0.0, 1.09)
    ax_au.set_title("Unseen Test KL-AUROC: Trained ARGUS-Global vs Random")
    ax_au.set_ylabel("AUROC")
    ax_au.legend(fontsize=7.8, loc="lower right")
    ax_au.grid(axis="y", alpha=0.25)

    # Panel C: Downstream Makespan Gap vs Ground-Truth ALNS (%) Across Scales
    gap_rand = [unseen_res[s]["routing"]["random_dbscan_gap_pct"] for s in scales_s]
    gap_db = [unseen_res[s]["routing"]["argus_dbscan_gap_pct"] for s in scales_s]
    gap_kl2 = [unseen_res[s]["routing"]["argus_kl2opt_gap_pct"] for s in scales_s]
    ax_ms.plot(x, gap_rand, "-o", color="#d62728", lw=1.8, label="Random DBSCAN")
    ax_ms.plot(x, gap_db, "-s", color="#ff7f0e", lw=2.0, label="ARGUS-Global DBSCAN")
    ax_ms.plot(x, gap_kl2, "-^", color="#1f77b4", lw=2.2, label="ARGUS-Global KL+2Opt (1-Shot)")
    if all("50" in unseen_res[s]["argus_warmstart_alns_curves"] for s in scales_s):
        gap_w50 = [unseen_res[s]["argus_warmstart_alns_curves"]["50"]["gap_vs_alns_pct"] for s in scales_s]
        ax_ms.plot(x, gap_w50, "-D", color="#9467bd", lw=2.0, label="ARGUS + ALNS (50 iters)")
    if all("200" in unseen_res[s]["argus_warmstart_alns_curves"] for s in scales_s):
        gap_w200 = [unseen_res[s]["argus_warmstart_alns_curves"]["200"]["gap_vs_alns_pct"] for s in scales_s]
        ax_ms.plot(x, gap_w200, "-*", color="#2ca02c", lw=2.2, ms=9, label="ARGUS + ALNS (200 iters)")
    ax_ms.axhline(0.0, color="black", ls=":", lw=1.3, label="Scratch ALNS GT (300-500 iters)")
    ax_ms.set_xticks(x)
    ax_ms.set_xticklabels([f"N={s}" for s in scales_s])
    ax_ms.set_ylabel("Mean Makespan Gap vs Full Scratch ALNS (%)")
    ax_ms.set_title("Routing Optimality Gap Across Scales (Causal Physics)")
    ax_ms.legend(fontsize=7.8)
    ax_ms.grid(alpha=0.25)

    # Panel D: Anytime Tradeoff on Largest Scale (N=100) using Matched-CPU latencies
    s100 = unseen_res[scales_s[-1]]
    matched_dict = s100.get("scratch_alns_curves_matched_cpu") or s100["scratch_alns_curves"]
    sc_pts = [(v["latency_mean_ms"], v["gap_vs_alns_pct"], int(k)) for k, v in sorted(matched_dict.items(), key=lambda kv: int(kv[0]))]
    wm_pts = [(v["latency_mean_ms"], v["gap_vs_alns_pct"], int(k)) for k, v in sorted(s100["argus_warmstart_alns_curves"].items(), key=lambda kv: int(kv[0]))]
    if sc_pts and wm_pts:
        ax_any.plot([p[0] for p in sc_pts], [p[1] for p in sc_pts], "--o", color="#555555", lw=2.0, label="Scratch TrueALNS (Matched CPU)")
        for lx, gy, itk in sc_pts:
            ax_any.annotate(f"S{itk}", (lx, gy), textcoords="offset points", xytext=(4, 4), fontsize=7.5, color="#444444")
        ax_any.plot([p[0] for p in wm_pts], [p[1] for p in wm_pts], "-s", color="#1f77b4", lw=2.4, label="ARGUS-Global + Warm ALNS")
        for lx, gy, itk in wm_pts:
            ax_any.annotate(f"W{itk}", (lx, gy), textcoords="offset points", xytext=(4, -9), fontsize=7.5, color="#1f77b4", fontweight="bold")
        ax_any.set_xscale("log")
        ax_any.axhline(0.0, color="black", ls=":", lw=1.2)
        ax_any.set_xlabel("Matched-CPU Wall-Clock Latency per Instance (ms, Log)")
        ax_any.set_ylabel("Gap vs Scratch ALNS Final GT (%)")
        ax_any.set_title(f"Anytime Pareto Frontier on N={scales_s[-1]} Unseen")
        ax_any.legend(fontsize=8.2)
        ax_any.grid(alpha=0.25)

    fig.tight_layout()
    os.makedirs(os.path.dirname(plot_path), exist_ok=True)
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Multi-scale ARGUS-Global trainer & evaluator on MD-VRP v3")
    parser.add_argument("--data_dir", type=str, default=os.path.join(EXP_DIR, "data", "mdvrp_v3"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--warm_iters", type=str, default="0,50,100,200")
    parser.add_argument("--smoke", action="store_true", help="Run tiny fast end-to-end smoke check (2 epochs)")
    parser.add_argument("--tag", type=str, default="", help="Suffix for checkpoint and result files, e.g. hq -> argus_global_best_hq.pt; keeps the published checkpoint untouched")
    parser.add_argument("--fresh", action="store_true", help="Ignore existing latest checkpoint and train from scratch")
    parser.add_argument("--gpu_data", action="store_true", help="Keep training tensors in VRAM (needs ~4 GB extra; use on 12 GB+ GPUs)")
    parser.add_argument("--eval_only", action="store_true", help="Skip training and evaluate best saved checkpoint")
    args = parser.parse_args()

    t_wall0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = resolve_data_root(args.data_dir)
    warm_iters = tuple(int(x) for x in args.warm_iters.split(",") if x.strip())

    ckpt_dir = os.path.join(EXP_DIR, "checkpoints")
    res_dir = os.path.join(EXP_DIR, "results")
    suffix = ("_smoke" if args.smoke else "") + (f"_{args.tag}" if args.tag else "")
    best_ckpt = os.path.join(ckpt_dir, f"argus_global_best{suffix}.pt")
    latest_ckpt = os.path.join(ckpt_dir, f"argus_global_latest{suffix}.pt")

    max_tr = 24 if args.smoke else None
    max_ev = 6 if args.smoke else None
    epochs = 2 if args.smoke else args.epochs

    print(f"[+] Device: {device} | Dataset root: {root} | Smoke={args.smoke} | Epochs={epochs}")
    t_load0 = time.perf_counter()
    if args.eval_only:
        # Normalization statistics come from the checkpoint, so the training set is never read
        ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=False)
        feat_mean, feat_std = ckpt["feat_mean"], ckpt["feat_std"]
    else:
        feat_mean, feat_std = compute_pooled_feature_stats(root, ALL_TRAIN_SCALES, max_per_scale=max_tr)
    val_data = load_multiscale_tensors(
        root, "val", ALL_TRAIN_SCALES, feat_mean, feat_std, keep_routing_metadata=False, max_per_scale=max_ev
    )

    if not args.eval_only:
        if args.gpu_data and device.type == "cuda":
            # Stream one scale at a time into VRAM to keep host RAM low on 16 GB machines
            train_data = {}
            for sc_n in ALL_TRAIN_SCALES:
                part = load_multiscale_tensors(
                    root, "train", (sc_n,), feat_mean, feat_std, keep_routing_metadata=False, max_per_scale=max_tr
                )
                entry = part[sc_n]
                entry["features"] = entry["features"].to(device)
                entry["labels"] = entry["labels"].to(device)
                train_data[sc_n] = entry
                del part
            print(f"[+] Training tensors moved to GPU ({torch.cuda.memory_allocated() / 2**30:.2f} GiB resident)")
        else:
            train_data = load_multiscale_tensors(
                root, "train", ALL_TRAIN_SCALES, feat_mean, feat_std, keep_routing_metadata=False, max_per_scale=max_tr
            )
        tot_tr = sum(d["num_graphs"] for d in train_data.values())
        tot_va = sum(d["num_graphs"] for d in val_data.values())
        print(f"[+] Loaded & pooled-normalized Train={tot_tr:,} graphs, Val={tot_va:,} graphs in {time.perf_counter()-t_load0:.1f}s")

        model_global, history = train_multiscale_argus(
            train_data=train_data,
            val_data=val_data,
            feat_mean=feat_mean,
            feat_std=feat_std,
            device=device,
            epochs=epochs,
            lr=args.lr,
            seed=args.seed,
            batch_sizes=DEFAULT_TRAIN_BATCH_SIZES,
            latest_ckpt_path=latest_ckpt,
            best_ckpt_path=best_ckpt,
            resume=not args.fresh,
        )
        del train_data
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    else:
        history = list(ckpt.get("history", []))
        if os.path.exists(latest_ckpt):
            lckpt = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
            if len(lckpt.get("history", [])) > len(history):
                history = list(lckpt["history"])
            del lckpt
        model_global = ARGUSPointCloudEncoder(
            in_dim=26, d_model=128, nhead=4, num_layers=4, dim_feedforward=512, latent_dim=8, dropout=0.1, attention_mode="global"
        ).to(device)
        model_global.load_state_dict(ckpt["model_state_dict"])

    # Untrained Random Baseline Network (for Gain-over-Random comparison)
    torch.manual_seed(args.seed)
    model_random = ARGUSPointCloudEncoder(
        in_dim=26, d_model=128, nhead=4, num_layers=4, dim_feedforward=512, latent_dim=8, dropout=0.1, attention_mode="global"
    ).to(device)
    model_random.eval()

    # Tune DBSCAN strictly on Validation Set (zero test leakage)
    print("\n[+] Tuning DBSCAN hyperparameters on full validation set (zero test leakage)...")
    t_tune0 = time.perf_counter()
    val_mus_g, val_lbls = {}, {}
    val_mus_r: Dict[int, np.ndarray] = {}

    for scale_n, entry in sorted(val_data.items()):
        bs = DEFAULT_TRAIN_BATCH_SIZES.get(scale_n, 4)
        mu_v, _ = encode_scale_embeddings(model_global, entry["features"], device, bs)
        mu_rv, _ = encode_scale_embeddings(model_random, entry["features"], device, bs)
        val_mus_g[scale_n] = mu_v
        val_mus_r[scale_n] = mu_rv
        val_lbls[scale_n] = entry["labels"].numpy().astype(np.int64)

    argus_eps_grid = (0.15, 0.22, 0.30, 0.40, 0.55, 0.70)
    argus_ms_grid = (3, 4, 6)
    val_per_scale_db, (shared_eps, shared_ms) = tune_dbscan_all_scales(
        val_mus_g, val_lbls, eps_grid=argus_eps_grid, ms_grid=argus_ms_grid, workers=args.workers
    )

    rand_eps_grid = (0.04, 0.06, 0.08, 0.12)
    val_rand_db, _ = tune_dbscan_all_scales(
        val_mus_r, val_lbls, eps_grid=rand_eps_grid, ms_grid=(3, 4, 5), workers=args.workers
    )

    for scale_n in sorted(val_data.keys()):
        g_eps, g_ms = val_per_scale_db[scale_n]
        r_eps, r_ms = val_rand_db[scale_n]
        print(f"  Val N={scale_n:3d} -> ARGUS (eps={g_eps:.2f}, ms={g_ms}) | Random (eps={r_eps:.2f}, ms={r_ms})")
    print(f"  Universal Shared Val-Tuned ARGUS DBSCAN -> (eps={shared_eps:.2f}, ms={shared_ms}) [{time.perf_counter()-t_tune0:.1f}s]")
    del val_data, val_mus_g, val_mus_r, val_lbls

    # Load Test Splits with Full Routing Metadata
    test_unseen = load_multiscale_tensors(
        root, "test_unseen", ALL_TRAIN_SCALES, feat_mean, feat_std, keep_routing_metadata=True, max_per_scale=max_ev
    )
    test_ood = load_multiscale_tensors(
        root, "test_ood_clustered", ALL_OOD_SCALES, feat_mean, feat_std, keep_routing_metadata=True, max_per_scale=max_ev
    )

    unseen_res = _evaluate_split_comprehensive(
        "test_unseen", test_unseen, model_global, model_random,
        val_per_scale_db, (shared_eps, shared_ms), val_rand_db,
        device, DEFAULT_TRAIN_BATCH_SIZES, warm_iters=warm_iters, workers=args.workers, seed=args.seed,
    )
    ood_res = _evaluate_split_comprehensive(
        "test_ood_clustered", test_ood, model_global, model_random,
        val_per_scale_db, (shared_eps, shared_ms), val_rand_db,
        device, DEFAULT_TRAIN_BATCH_SIZES, warm_iters=warm_iters, workers=args.workers, seed=args.seed + 10000,
    )

    out_summary = {
        "config": {
            **vars(args),
            "resolved_root": root,
            "epochs_run": epochs,
            "model_params": int(sum(p.numel() for p in model_global.parameters())),
            "device": str(device),
            "precision": "bfloat16_amp_encoder_fp32_kl",
            "scheduler_physics": "mdvrp_simulator.AirtightMultiDroneScheduler",
            "total_wall_sec": float(time.perf_counter() - t_wall0),
        },
        "val_tuned_dbscan": {
            "universal_shared": {"eps": shared_eps, "min_samples": shared_ms},
            "per_scale_argus": {str(k): {"eps": v[0], "min_samples": v[1]} for k, v in val_per_scale_db.items()},
            "per_scale_random": {str(k): {"eps": v[0], "min_samples": v[1]} for k, v in val_rand_db.items()},
        },
        "test_unseen_by_scale": unseen_res,
        "test_ood_clustered_by_scale": ood_res,
        "history": history,
    }

    summary_path = os.path.join(res_dir, f"argus_global_summary{suffix}.json")
    plot_path = os.path.join(res_dir, f"argus_global_results{suffix}.png")
    os.makedirs(res_dir, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(out_summary, f, indent=2)
    save_publication_plots(history, unseen_res, ood_res, plot_path)

    print(f"\n[+] ALL DONE in {(time.perf_counter() - t_wall0)/60.0:.2f} min!")
    print(f"    Summary JSON -> {summary_path}")
    print(f"    Summary Plot -> {plot_path}")


if __name__ == "__main__":
    main()
