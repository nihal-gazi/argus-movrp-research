"""
Quickstart Reviewer & Reproducibility Demo for ARGUS-Global + BB2-ALNS.

Loads the pretrained flagship 50-epoch checkpoint (`checkpoints/argus_global_elsevier_best.pt`)
and evaluates 1-shot feasible `ARGUS-BB2` construction + warm-started `TrueALNSSolver`
against cold-start `TrueALNSSolver` on freshly generated causal MOVRP graphs (no large
pre-downloaded dataset required).

Usage:
    python scripts/evaluate_quickstart.py --scales 12,20,32,50 --num_graphs 3 --alns_iters 100
"""

import os
import sys
import argparse
import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.argus_global_encoder import ARGUSPointCloudEncoder
from src.dbscan_eval import compute_anchor_kl_ranking_metrics
from src.edge_cloud_dataset import build_directed_edge_pairs, build_edge_point_cloud
from src.elsevier_dataset_gen import (
    AirtightMultiDroneScheduler,
    TrueALNSSolver,
    solve_instance_worker,
)
from src.elsevier_argus_pipeline import (
    reconstruct_elsevier_instance,
    decode_kl_guided_elsevier,
    extract_launch_ordered_sorties,
    run_warmstart_alns_trajectory,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="ARGUS-Global Pretrained Quickstart Evaluator")
    parser.add_argument("--scales", type=str, default="12,20,32", help="Comma-separated node counts N")
    parser.add_argument("--num_graphs", type=int, default=2, help="Instances per scale")
    parser.add_argument("--alns_iters", type=int, default=100, help="ALNS comparison budget")
    parser.add_argument("--distribution", type=str, default="uniform", choices=["uniform", "clustered"])
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    ckpt_path = os.path.join(REPO_ROOT, "checkpoints", "argus_global_elsevier_best.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Pretrained checkpoint not found: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = ARGUSPointCloudEncoder(
        in_dim=26, d_model=128, nhead=4, num_layers=4,
        dim_feedforward=512, latent_dim=8, dropout=0.1, attention_mode="global",
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    fmean = ckpt["feat_mean"].float()
    fstd = ckpt["feat_std"].float()

    scheduler = AirtightMultiDroneScheduler(num_drones=3)
    scales = [int(s.strip()) for s in args.scales.split(",") if s.strip()]

    s_hdr = f"Scr@{args.alns_iters}(m)"
    w_hdr = f"Warm@{args.alns_iters}(m)"
    print(f"[*] Loaded pretrained ARGUS-Global ({sum(p.numel() for p in model.parameters()):,} params) on {device}")
    print(f"[*] Running quickstart benchmark: scales={scales}, graphs/scale={args.num_graphs}, alns_iters={args.alns_iters}\n")
    print(f"{'Scale':>5} | {'TrAU':>6} | {'DrAU':>6} | {'T2O(m)':>7} | {'BB2@0(m)':>8} | {s_hdr:>11} | {w_hdr:>12} | {'Feasible':>8}")
    print("-" * 82)

    for scale_n in scales:
        u_arr, v_arr, p2i = build_directed_edge_pairs(scale_n)
        tr_aus, dr_aus, t2os, bb2s, scrs, warms = [], [], [], [], [], []
        all_feas = True

        for g in range(args.num_graphs):
            seed_g = args.seed + scale_n * 1000 + g
            rec = solve_instance_worker((g, scale_n, seed_g, args.distribution, 3, (args.alns_iters,)))
            inst = reconstruct_elsevier_instance(rec["node_f"], rec["pair_f"], idx=g, name_prefix="quick")

            raw_feats, _, lbl = build_edge_point_cloud(rec["node_f"], rec["pair_f"], rec["y_0"], u_arr, v_arr, p2i)
            xb = ((torch.from_numpy(raw_feats).float() - fmean) / fstd).unsqueeze(0).to(device)
            with torch.no_grad():
                mu, ls = model(xb)
            mu_np = mu[0].cpu().numpy()
            ls_np = ls[0].cpu().numpy()

            rk = compute_anchor_kl_ranking_metrics(mu_np[None, :], ls_np[None, :], lbl[None, :])
            bb2 = decode_kl_guided_elsevier(inst, u_arr, v_arr, mu_np, ls_np, scheduler, apply_2opt=True)
            sortie_dicts = extract_launch_ordered_sorties(bb2["drone_sorties"])
            snaps = run_warmstart_alns_trajectory(
                inst,
                {"truck_tour": bb2["truck_tour"], "drone_sorties": sortie_dicts},
                checkpoint_iterations=(0, args.alns_iters),
                seed=seed_g,
            )

            all_feas = all_feas and bool(bb2["is_feasible"]) and bool(snaps[args.alns_iters]["is_feasible"])
            tr_aus.append(rk["anchor_kl_truck_auroc"])
            dr_aus.append(rk["anchor_kl_drone_auroc"])
            t2os.append(rec["truck_2opt_min"])
            bb2s.append(bb2["makespan_min"])
            scrs.append(rec["makespan_min"])
            warms.append(snaps[args.alns_iters]["makespan_min"])

        print(
            f"N={scale_n:<3d} | {np.mean(tr_aus):>6.4f} | {np.mean(dr_aus):>6.4f} | "
            f"{np.mean(t2os):>7.2f} | {np.mean(bb2s):>8.2f} | {np.mean(scrs):>10.2f} | "
            f"{np.mean(warms):>11.2f} | {'100.0%' if all_feas else 'FAIL':>8}"
        )


if __name__ == "__main__":
    main()
