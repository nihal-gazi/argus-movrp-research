"""
Matched Single-Machine Interleaved Runtime Benchmark for ARGUS-Global + BB2-ALNS vs. Scratch ALNS.

Runs Scratch TrueALNSSolver (0..500 iters), ARGUS-BB2 (Iter=0 decode), Plain Warm-Start ALNS (0..200 iters),
and Guided Warm-Start ALNS (0..200 iters) back-to-back per graph inside the same 8-worker ProcessPoolExecutor
pool under identical CPU thread affinity and thermal state, producing strictly apples-to-apples timings across
all 8 test regimes (Unseen N=12..100 and OOD Clustered N=32, 50).
"""

import os
import sys
import json
import time
import argparse
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, Any, List, Tuple

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
import torch

EXP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

from src.argus_global_encoder import ARGUSPointCloudEncoder
from src.elsevier_dataset_gen import AirtightMultiDroneScheduler, TrueALNSSolver
from src.elsevier_argus_pipeline import (
    ALL_TRAIN_SCALES,
    ALL_OOD_SCALES,
    DEFAULT_TRAIN_BATCH_SIZES,
    resolve_elsevier_root,
    load_multiscale_tensors,
    reconstruct_elsevier_instance,
    decode_kl_guided_elsevier,
    extract_launch_ordered_sorties,
    run_warmstart_alns_trajectory,
    run_argus_guided_alns,
)


def _interleaved_graph_worker(task: Tuple[Any, ...]) -> Dict[str, Any]:
    """
    Executes Scratch@500, BB2@0, Plain@200, and Guided@200 on the same graph inside one worker
    after local module warmup so CPU cache/power state is identical across comparators.
    """
    g, nf, pf, eu, ev, mu_g, ls_g, seed_scr, seed_ws, scratch_cps, warm_cps, gpu_ms = task
    inst = reconstruct_elsevier_instance(nf, pf, g, name_prefix="latcal")
    sched = AirtightMultiDroneScheduler(num_drones=3)

    # 1. Scratch TrueALNSSolver (0, 50, 200, 300, 500)
    solver = TrueALNSSolver(num_drones=3, iterations=max(scratch_cps))
    sn_scr, _ = solver.solve_trajectory(inst, checkpoint_iterations=list(scratch_cps), seed=seed_scr)

    # 2. ARGUS-BB2 1-shot construction + end-to-end GPU+CPU overhead
    t_b0 = time.perf_counter()
    init_sol = decode_kl_guided_elsevier(inst, eu, ev, mu_g, ls_g, sched, apply_2opt=True)
    bb2_cpu_ms = (time.perf_counter() - t_b0) * 1000.0
    sorties_ordered = extract_launch_ordered_sorties(init_sol["drone_sorties"])
    init_payload = {"truck_tour": init_sol["truck_tour"], "drone_sorties": sorties_ordered}
    bb2_total_ms = float(gpu_ms) + bb2_cpu_ms

    # 3. Plain & Guided Warm-Start ALNS (0, 50, 200)
    sn_plain = run_warmstart_alns_trajectory(
        inst, init_payload, checkpoint_iterations=warm_cps, seed=seed_ws, init_overhead_ms=bb2_total_ms
    )
    sn_guided = run_argus_guided_alns(
        inst, init_payload, eu, ev, mu_g, ls_g, checkpoint_iterations=warm_cps, seed=seed_ws, init_overhead_ms=bb2_total_ms
    )

    return {
        "g": int(g),
        "gpu_infer_ms": float(gpu_ms),
        "bb2_cpu_ms": float(bb2_cpu_ms),
        "bb2_total_ms": float(bb2_total_ms),
        "bb2_makespan_min": float(init_sol["makespan_min"]),
        "scratch_lat_ms": {int(k): float(v["total_latency_ms"]) for k, v in sn_scr.items()},
        "scratch_makespan_min": {int(k): float(v["makespan_min"]) for k, v in sn_scr.items()},
        "plain_lat_ms": {int(k): float(v["total_latency_ms"]) for k, v in sn_plain.items()},
        "plain_makespan_min": {int(k): float(v["makespan_min"]) for k, v in sn_plain.items()},
        "guided_lat_ms": {int(k): float(v["total_latency_ms"]) for k, v in sn_guided.items()},
        "guided_makespan_min": {int(k): float(v["makespan_min"]) for k, v in sn_guided.items()},
    }


def _warmup_worker(_: int) -> int:
    rng = np.random.default_rng(0)
    _ = rng.random((128, 128)).sum()
    return 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Matched single-machine interleaved latency calibration")
    parser.add_argument("--data_dir", type=str, default=os.path.join(EXP_DIR, "data", "elsevier_v3"))
    parser.add_argument("--n_cal", type=int, default=32, help="Paired graphs per regime (multiple of workers recommended)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_wall0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = resolve_elsevier_root(args.data_dir)
    ckpt_path = os.path.join(EXP_DIR, "checkpoints", "argus_global_elsevier_best.pt")
    res_dir = os.path.join(EXP_DIR, "results")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    fmean, fstd = ckpt["feat_mean"], ckpt["feat_std"]
    model = ARGUSPointCloudEncoder(
        in_dim=26, d_model=128, nhead=4, num_layers=4, dim_feedforward=512, latent_dim=8, dropout=0.1, attention_mode="global"
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    scratch_cps = (0, 50, 200, 300, 500)
    warm_cps = (0, 50, 200)
    calibrated: Dict[str, Any] = {
        "meta": {
            "n_cal_target": int(args.n_cal),
            "workers": int(args.workers),
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "protocol": "interleaved_paired_per_graph_same_worker_pool",
        },
        "splits": {},
    }

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(_warmup_worker, range(args.workers * 2)))

        for split_name, scales in [("test_unseen", ALL_TRAIN_SCALES), ("test_ood_clustered", ALL_OOD_SCALES)]:
            sp_data = load_multiscale_tensors(root, split_name, scales, fmean, fstd, keep_routing_metadata=True, max_per_scale=args.n_cal)
            calibrated["splits"][split_name] = {}

            for sc, ent in sorted(sp_data.items()):
                G = int(ent["num_graphs"])
                bs = max(1, DEFAULT_TRAIN_BATCH_SIZES.get(sc, 4))
                feats = ent["features"]

                with torch.no_grad():
                    _ = model(feats[:1].to(device))
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_inf0 = time.perf_counter()
                mus, lss = [], []
                with torch.no_grad():
                    for i in range(0, G, bs):
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                            m, l = model(feats[i : i + bs].to(device))
                        mus.append(m.float().cpu().numpy())
                        lss.append(l.float().cpu().numpy())
                if device.type == "cuda":
                    torch.cuda.synchronize()
                gpu_ms = (time.perf_counter() - t_inf0) * 1000.0 / max(1, G)
                mu_np, ls_np = np.concatenate(mus, 0), np.concatenate(lss, 0)

                seed_offset = 10000 if split_name == "test_ood_clustered" else 0
                tasks = [
                    (
                        g, ent["node_f"][g], ent["pair_f"][g], ent["edge_u"], ent["edge_v"],
                        mu_np[g], ls_np[g], args.seed + 50000 + seed_offset + g, args.seed + g,
                        scratch_cps, warm_cps, gpu_ms,
                    )
                    for g in range(G)
                ]
                res = list(pool.map(_interleaved_graph_worker, tasks))

                rec = {
                    "num_cal_graphs": G,
                    "gpu_infer_ms_per_graph": float(gpu_ms),
                    "bb2_cpu_decode_ms": float(np.mean([r["bb2_cpu_ms"] for r in res])),
                    "bb2_total_ms": float(np.mean([r["bb2_total_ms"] for r in res])),
                    "scratch_lat_ms": {str(it): float(np.mean([r["scratch_lat_ms"][it] for r in res])) for it in scratch_cps},
                    "plain_lat_ms": {str(it): float(np.mean([r["plain_lat_ms"][it] for r in res])) for it in warm_cps},
                    "guided_lat_ms": {str(it): float(np.mean([r["guided_lat_ms"][it] for r in res])) for it in warm_cps},
                }
                rec["speedup_plain200_vs_ref500"] = rec["scratch_lat_ms"]["500"] / max(1e-6, rec["plain_lat_ms"]["200"])
                rec["speedup_guided200_vs_ref500"] = rec["scratch_lat_ms"]["500"] / max(1e-6, rec["guided_lat_ms"]["200"])
                calibrated["splits"][split_name][str(sc)] = rec

                print(
                    f"[{split_name:<18} N={sc:3d} ({G}g)] "
                    f"GPU={gpu_ms:5.2f}ms BB2={rec['bb2_total_ms']:6.1f}ms | "
                    f"Scr0={rec['scratch_lat_ms']['0']:5.1f}ms Scr200={rec['scratch_lat_ms']['200']:7.1f}ms "
                    f"Plain200={rec['plain_lat_ms']['200']:7.1f}ms Guided200={rec['guided_lat_ms']['200']:7.1f}ms "
                    f"Scr300={rec['scratch_lat_ms']['300']:7.1f}ms Ref500={rec['scratch_lat_ms']['500']:7.1f}ms | "
                    f"Speedup={rec['speedup_plain200_vs_ref500']:.2f}x",
                    flush=True,
                )
            del sp_data

    # Save standalone calibration JSON AND merge cleanly into both result JSONs
    out_cal_path = os.path.join(res_dir, "matched_runtime_benchmark.json")
    with open(out_cal_path, "w", encoding="utf-8") as f:
        json.dump(calibrated, f, indent=2)

    ab_path = os.path.join(res_dir, "elsevier_ablations_and_significance.json")
    if os.path.exists(ab_path):
        with open(ab_path, "r", encoding="utf-8") as f:
            ab_data = json.load(f)
        ab_data["matched_runtime_benchmark"] = calibrated
        with open(ab_path, "w", encoding="utf-8") as f:
            json.dump(ab_data, f, indent=2)

    print(f"\n[+] Matched runtime calibration finished in {(time.perf_counter()-t_wall0)/60:.2f} min -> {out_cal_path}")


if __name__ == "__main__":
    main()
