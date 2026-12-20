"""
Head-to-Head Warm-Started ALNS@200 Comparison: ARGUS-Global vs. BCE-Transformer, Edge-GAT, Edge-MLP.

Evaluates 0, 50, 100, 150, and 200 iterations of `TrueALNSSolver` warm-started from each model's
ARGUS-BB2 1-shot construction across all 550 held-out N={32, 50} Uniform and OOD Clustered graphs,
using identical 3-candidate BB2 thresholds, launch-ordered sortie extraction, and ALNS RNG seeds.
Saves incremental checkpoints per `(model, split, scale)` to `results/ablation_alns200_comparison.json`.
"""

import os
import sys
import json
import time
import argparse
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, Any, Tuple

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
import torch
from scipy.stats import wilcoxon

EXP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

from src.argus_global_encoder import ARGUSPointCloudEncoder
from src.external_baselines import EdgeGATNet, EdgeMLPClassifier
from src.mdvrp_simulator import AirtightMultiDroneScheduler
from src.bb2_pipeline import (
    DEFAULT_TRAIN_BATCH_SIZES,
    resolve_data_root,
    compute_pooled_feature_stats,
    load_multiscale_tensors,
    reconstruct_instance,
    decode_kl_guided,
    _build_tour_and_promote,
    run_warmstart_alns_trajectory,
)
from scripts.run_ablations_and_significance import BCEEdgeTransformer


ITERS = (0, 50, 100, 150, 200)


def _decode_probs_bb2_fair(inst, eu, ev, p_truck, p_drone, sched, tag: str) -> Dict[str, Any]:
    """Identical 3-threshold BB2 construction as `decode_kl_guided` for 100% fair initialization."""
    cands = [
        _build_tour_and_promote(inst, eu, ev, p_truck, p_drone, sched, 0.45, True, tag, backbone_2opt=False),
        _build_tour_and_promote(inst, eu, ev, p_truck, p_drone, sched, 0.40, True, tag, backbone_2opt=True),
        _build_tour_and_promote(inst, eu, ev, p_truck, p_drone, sched, 0.60, True, tag, backbone_2opt=True),
    ]
    return min(cands, key=lambda s: float(s["makespan_sec"]))


def _warmstart_model_worker(task: Tuple[Any, ...]) -> Dict[str, Any]:
    g, nf, pf, eu, ev, mode, arr_a, arr_b, seed, iters, model_name = task
    inst = reconstruct_instance(nf, pf, g, name_prefix=model_name)
    sched = AirtightMultiDroneScheduler(num_drones=3)

    t0 = time.perf_counter()
    if mode == "kl":
        init_sol = decode_kl_guided(inst, eu, ev, arr_a, arr_b, sched, apply_2opt=True)
    else:
        lg = arr_a.astype(np.float64)
        lg = lg - lg.max(axis=-1, keepdims=True)
        pr = np.exp(lg)
        pr /= pr.sum(axis=-1, keepdims=True)
        init_sol = _decode_probs_bb2_fair(inst, eu, ev, pr[:, 1], pr[:, 2], sched, model_name)
    ov_ms = (time.perf_counter() - t0) * 1000.0

    snaps = run_warmstart_alns_trajectory(
        inst, init_sol, checkpoint_iterations=iters, seed=seed, init_overhead_ms=ov_ms
    )
    return {
        "g": int(g),
        "curves": {int(it): (float(v["makespan_min"]), float(v["total_latency_ms"])) for it, v in snaps.items()},
    }


def _paired_stats(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 42) -> Dict[str, Any]:
    diff = a - b
    nz = diff[np.abs(diff) > 1e-9]
    p_val = float(wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")[1]) if len(nz) >= 3 else 1.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_means = diff[idx].mean(axis=1)
    return {
        "n": int(len(diff)),
        "mean_diff_min": float(diff.mean()),
        "ci95_low_min": float(np.percentile(boot_means, 2.5)),
        "ci95_high_min": float(np.percentile(boot_means, 97.5)),
        "win_pct": float(100.0 * np.mean(diff < -1e-6)),
        "tie_pct": float(100.0 * np.mean(np.abs(diff) <= 1e-6)),
        "p_value": p_val,
    }


def _atomic_save(path: str, payload: Dict[str, Any]) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def _infer_model(kind: str, ckpt_path: str, features: torch.Tensor, scale_n: int, device: torch.device):
    if kind == "kl":
        model = ARGUSPointCloudEncoder(
            in_dim=26, d_model=128, nhead=4, num_layers=4, dim_feedforward=512, latent_dim=8, dropout=0.1, attention_mode="global"
        ).to(device)
    elif kind == "bce":
        model = BCEEdgeTransformer(in_dim=26, d_model=128, nhead=4, num_layers=4, dim_feedforward=512, dropout=0.1).to(device)
    elif kind == "gat":
        model = EdgeGATNet(in_dim=26, d_model=128, nhead=4, num_layers=4, dropout=0.1).to(device)
    elif kind == "mlp":
        model = EdgeMLPClassifier(in_dim=26, d_model=208, num_layers=4, mlp_ratio=2, dropout=0.1).to(device)
    else:
        raise ValueError(kind)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    bs = DEFAULT_TRAIN_BATCH_SIZES.get(scale_n, 8)
    outs_a, outs_b = [], []
    with torch.no_grad():
        for i in range(0, len(features), bs):
            xb = features[i : i + bs].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                if kind == "kl":
                    m, lv = model(xb)
                    outs_a.append(m.float().cpu().numpy())
                    outs_b.append(lv.float().cpu().numpy())
                else:
                    outs_a.append(model(xb).float().cpu().numpy())
    if kind == "kl":
        return np.concatenate(outs_a, 0), np.concatenate(outs_b, 0)
    return np.concatenate(outs_a, 0), None


def main() -> None:
    parser = argparse.ArgumentParser(description="Fair ALNS@200 comparison across ARGUS-Global and external baselines")
    parser.add_argument("--data_dir", type=str, default=os.path.join(EXP_DIR, "data", "elsevier_v3"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = resolve_data_root(args.data_dir)
    ckpt_dir = os.path.join(EXP_DIR, "checkpoints")
    res_dir = os.path.join(EXP_DIR, "results")
    out_path = os.path.join(res_dir, "ablation_alns200_comparison.json")

    if os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    else:
        payload = {"models": {}, "paired_stats_at_200": {}}

    # Matched 25-epoch feature stats for N={32,50} plus flagship 50-epoch stats
    fmean_25, fstd_25 = compute_pooled_feature_stats(root, (32, 50))
    ckpt_50 = torch.load(os.path.join(ckpt_dir, "argus_global_best.pt"), map_location="cpu", weights_only=False)
    fmean_50, fstd_50 = ckpt_50["feat_mean"], ckpt_50["feat_std"]
    del ckpt_50

    splits_25 = {
        sp: load_multiscale_tensors(root, sp, (32, 50), fmean_25, fstd_25, keep_routing_metadata=True)
        for sp in ("test_unseen", "test_ood_clustered")
    }
    splits_50 = {
        sp: load_multiscale_tensors(root, sp, (32, 50), fmean_50, fstd_50, keep_routing_metadata=True)
        for sp in ("test_unseen", "test_ood_clustered")
    }

    model_specs = [
        ("ARGUS_Global_25ep", "kl", os.path.join(ckpt_dir, "ablation_argus_global_matched.pt"), splits_25),
        ("BCE_Transformer_25ep", "bce", os.path.join(ckpt_dir, "ablation_bce_transformer_global.pt"), splits_25),
        ("Edge_GAT_25ep", "gat", os.path.join(ckpt_dir, "ablation_edge_gat_gnn.pt"), splits_25),
        ("Edge_MLP_25ep", "mlp", os.path.join(ckpt_dir, "ablation_edge_mlp_noattn.pt"), splits_25),
        ("ARGUS_Global_50ep", "kl", os.path.join(ckpt_dir, "argus_global_best.pt"), splits_50),
    ]

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for mname, kind, ckpt_path, sp_source in model_specs:
            payload["models"].setdefault(mname, {})
            for sp_name in ("test_unseen", "test_ood_clustered"):
                payload["models"][mname].setdefault(sp_name, {})
                for sc in (32, 50):
                    sc_s = str(sc)
                    if sc_s in payload["models"][mname][sp_name]:
                        print(f"[+] Skipping cached {mname} | {sp_name} N={sc}", flush=True)
                        continue

                    ent = sp_source[sp_name][sc]
                    G = int(ent["num_graphs"])
                    t_m0 = time.perf_counter()
                    arr_a, arr_b = _infer_model(kind, ckpt_path, ent["features"], sc, device)
                    tasks = [
                        (
                            g, ent["node_f"][g], ent["pair_f"][g], ent["edge_u"], ent["edge_v"],
                            kind, arr_a[g], (arr_b[g] if arr_b is not None else None),
                            args.seed + g, ITERS, mname,
                        )
                        for g in range(G)
                    ]
                    res = list(pool.map(_warmstart_model_worker, tasks))
                    alns_ref = ent["makespans"]
                    cp_curves = ent.get("checkpoint_curves", {})
                    scr200 = cp_curves[200]["makespans"]

                    by_it_ms = {it: np.asarray([r["curves"][it][0] for r in res], dtype=np.float64) for it in ITERS}
                    by_it_lt = {it: np.asarray([r["curves"][it][1] for r in res], dtype=np.float64) for it in ITERS}

                    entry = {
                        "num_graphs": G,
                        "wall_sec": float(time.perf_counter() - t_m0),
                        "ref_alns500_mean": float(alns_ref.mean()),
                        "scratch200_mean": float(scr200.mean()),
                        "means_min": {str(it): float(by_it_ms[it].mean()) for it in ITERS},
                        "gaps_pct": {str(it): float(np.mean(100.0 * (by_it_ms[it] - alns_ref) / alns_ref)) for it in ITERS},
                        "lat_ms": {str(it): float(by_it_lt[it].mean()) for it in ITERS},
                        "per_graph_200": by_it_ms[200].tolist(),
                    }
                    payload["models"][mname][sp_name][sc_s] = entry
                    _atomic_save(out_path, payload)

                    print(
                        f"[{mname:<22} | {sp_name:<18} N={sc}] "
                        f"@0={entry['means_min']['0']:.2f}m -> @50={entry['means_min']['50']:.2f}m "
                        f"-> @100={entry['means_min']['100']:.2f}m -> @200={entry['means_min']['200']:.2f}m "
                        f"({entry['gaps_pct']['200']:+.2f}%) | Scr@200={scr200.mean():.2f}m | Ref@500={alns_ref.mean():.2f}m "
                        f"[{entry['wall_sec']:.1f}s]",
                        flush=True,
                    )

    # Paired Wilcoxon at ALNS@200 (both ARGUS 25ep and ARGUS 50ep vs comparators)
    print("\n================ PAIRED SIGNIFICANCE AT ALNS@200 ================", flush=True)
    for sp_name in ("test_unseen", "test_ood_clustered"):
        payload["paired_stats_at_200"][sp_name] = {}
        for sc_s in ("32", "50"):
            ent_ref = splits_25[sp_name][int(sc_s)]
            scr200 = ent_ref["checkpoint_curves"][200]["makespans"]
            a25 = np.asarray(payload["models"]["ARGUS_Global_25ep"][sp_name][sc_s]["per_graph_200"])
            a50 = np.asarray(payload["models"]["ARGUS_Global_50ep"][sp_name][sc_s]["per_graph_200"])
            bce = np.asarray(payload["models"]["BCE_Transformer_25ep"][sp_name][sc_s]["per_graph_200"])
            gat = np.asarray(payload["models"]["Edge_GAT_25ep"][sp_name][sc_s]["per_graph_200"])
            mlp = np.asarray(payload["models"]["Edge_MLP_25ep"][sp_name][sc_s]["per_graph_200"])

            stats_block = {
                "argus25_vs_bce200": _paired_stats(a25, bce),
                "argus25_vs_gat200": _paired_stats(a25, gat),
                "argus25_vs_mlp200": _paired_stats(a25, mlp),
                "argus25_vs_scratch200": _paired_stats(a25, scr200),
                "argus50_vs_bce200": _paired_stats(a50, bce),
                "argus50_vs_gat200": _paired_stats(a50, gat),
                "argus50_vs_mlp200": _paired_stats(a50, mlp),
                "argus50_vs_scratch200": _paired_stats(a50, scr200),
                "bce200_vs_scratch200": _paired_stats(bce, scr200),
                "gat200_vs_scratch200": _paired_stats(gat, scr200),
                "mlp200_vs_scratch200": _paired_stats(mlp, scr200),
            }
            payload["paired_stats_at_200"][sp_name][sc_s] = stats_block
            print(f"\n[{sp_name} N={sc_s}]")
            for k, st in stats_block.items():
                print(f"  {k:<22}: d={st['mean_diff_min']:+.2f}m [{st['ci95_low_min']:+.2f}, {st['ci95_high_min']:+.2f}] win={st['win_pct']:.1f}% p={st['p_value']:.3e}")

    payload["total_wall_sec"] = float(time.perf_counter() - t0)
    _atomic_save(out_path, payload)
    print(f"\n[+] Saved full baseline@200 comparison in {payload['total_wall_sec']/60:.2f} min -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
