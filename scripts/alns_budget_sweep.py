"""
ALNS Budget Sweep (@0, @10, @25, @50) Across Neural Models, Distance_BB2_Sim, and Scratch.

Evaluates 0, 10, 25, and 50 iterations of `TrueALNSSolver` on held-out Uniform N={32, 50}
instances (350 total graphs by default), comparing:
  - `Scratch_Short50`: Cold-start TrueALNSSolver(iterations=50)
  - `Distance_BB2_Sim`: Non-neural geometric heuristic sim = exp(-2 * d_uv) decoded via BB2
  - `ARGUS_Global_25ep`, `BCE_Transformer_25ep`, `Edge_GAT_25ep`, `Edge_MLP_25ep`:
    Matched 25-epoch models decoded via BB2
  - `ARGUS_Global_50ep`: Flagship 50-epoch ARGUS-Global decoded via BB2

Stores per-instance `per_graph` makespan lists, paired Wilcoxon + bootstrap 95% CIs at
every checkpoint (`0, 10, 25, 50`), and spike-free single-core interleaved latencies.

Usage:
  python scripts/alns_budget_sweep.py --data_dir data/mdvrp_v3 --workers 6
  python scripts/alns_budget_sweep.py --recalibrate_only --lat_cal_n 32
"""

import gc
import os
import sys
import json
import time
import argparse
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, Any, Tuple, List, Sequence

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
from src.mdvrp_simulator import AirtightMultiDroneScheduler, TrueALNSSolver
from src.bb2_pipeline import (
    resolve_data_root,
    compute_pooled_feature_stats,
    load_multiscale_tensors,
    reconstruct_instance,
    decode_kl_guided,
    _build_tour_and_promote,
    run_warmstart_alns_trajectory,
)
from scripts.run_ablations_and_significance import BCEEdgeTransformer


def _atomic_save(path: str, payload: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def _decode_scores_bb2(inst, eu, ev, sc_t, sc_d, sched, tag: str) -> Dict[str, Any]:
    cands = [
        _build_tour_and_promote(inst, eu, ev, sc_t, sc_d, sched, 0.45, True, tag, backbone_2opt=False),
        _build_tour_and_promote(inst, eu, ev, sc_t, sc_d, sched, 0.40, True, tag, backbone_2opt=True),
        _build_tour_and_promote(inst, eu, ev, sc_t, sc_d, sched, 0.60, True, tag, backbone_2opt=True),
    ]
    return min(cands, key=lambda s: float(s["makespan_sec"]))


def _distance_bb2_scores(pair_f_graph: np.ndarray, eu: np.ndarray, ev: np.ndarray) -> np.ndarray:
    """Computes pure geometric proximity scores `exp(-2 * d_uv)` from normalized distances."""
    return np.exp(-2.0 * pair_f_graph[eu, ev, 0].astype(np.float64))


def _scratch_worker(task: Tuple[Any, ...]) -> Dict[str, Any]:
    g, nf, pf, seed, iters, tag = task
    inst = reconstruct_instance(nf, pf, g, name_prefix=tag)
    solver = TrueALNSSolver(num_drones=3, iterations=max(iters))
    snaps, _ = solver.solve_trajectory(inst, checkpoint_iterations=list(iters), seed=int(seed))
    return {
        "g": int(g),
        "curves": {int(it): (float(snaps[it]["makespan_min"]), float(snaps[it]["total_latency_ms"])) for it in iters},
    }


def _warmstart_worker(task: Tuple[Any, ...]) -> Dict[str, Any]:
    g, nf, pf, eu, ev, mode, arr_a, arr_b, seed, iters, tag = task
    inst = reconstruct_instance(nf, pf, g, name_prefix=tag)
    sched = AirtightMultiDroneScheduler(num_drones=3)
    t0 = time.perf_counter()
    if mode == "kl":
        init_sol = decode_kl_guided(inst, eu, ev, arr_a, arr_b, sched, apply_2opt=True)
    elif mode == "logits":
        lg = arr_a.astype(np.float64)
        lg = lg - lg.max(axis=-1, keepdims=True)
        pr = np.exp(lg)
        pr /= pr.sum(axis=-1, keepdims=True)
        init_sol = _decode_scores_bb2(inst, eu, ev, pr[:, 1], pr[:, 2], sched, tag)
    elif mode == "raw_scores":
        init_sol = _decode_scores_bb2(inst, eu, ev, arr_a, arr_b, sched, tag)
    else:
        raise ValueError(mode)
    ov_ms = (time.perf_counter() - t0) * 1000.0
    snaps = run_warmstart_alns_trajectory(
        inst, init_sol, checkpoint_iterations=iters, seed=int(seed), init_overhead_ms=ov_ms
    )
    return {
        "g": int(g),
        "curves": {int(it): (float(snaps[it]["makespan_min"]), float(snaps[it]["total_latency_ms"])) for it in iters},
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

    bs = 4 if scale_n >= 50 else 8
    outs_a, outs_b = [], []
    if device.type == "cuda":
        with torch.no_grad():
            xw = features[: min(bs, len(features))].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = model(xw)
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(features), bs):
            xb = features[i : i + bs].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                if kind == "kl":
                    m, lv = model(xb)
                    outs_a.append(m.float().cpu().numpy())
                    outs_b.append(lv.float().cpu().numpy())
                else:
                    outs_a.append(model(xb).float().cpu().numpy())
    if device.type == "cuda":
        torch.cuda.synchronize()
    inf_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(features))
    if kind == "kl":
        return np.concatenate(outs_a, 0), np.concatenate(outs_b, 0), inf_ms
    return np.concatenate(outs_a, 0), None, inf_ms


def _summarize(
    res: List[Dict[str, Any]], alns_ref: np.ndarray, iters: Sequence[int], wall_sec: float, inf_ms: float = 0.0
) -> Dict[str, Any]:
    by_ms = {it: np.asarray([r["curves"][it][0] for r in res], dtype=np.float64) for it in iters}
    by_lt = {it: np.asarray([r["curves"][it][1] for r in res], dtype=np.float64) for it in iters}
    return {
        "num_graphs": int(len(res)),
        "wall_sec": float(wall_sec),
        "inf_ms_per_graph": float(inf_ms),
        "ref_alns500_mean": float(alns_ref.mean()),
        "means_min": {str(it): float(by_ms[it].mean()) for it in iters},
        "gaps_pct": {str(it): float(np.mean(100.0 * (by_ms[it] - alns_ref) / alns_ref)) for it in iters},
        "lat_ms": {str(it): float(by_lt[it].mean() + inf_ms) for it in iters},
        "per_graph": {str(it): by_ms[it].tolist() for it in iters},
    }


def _lat_summary(arr: List[float]) -> Dict[str, float]:
    a = np.asarray(arr, dtype=np.float64)
    if len(a) >= 5:
        lo, hi = np.percentile(a, [10.0, 90.0])
        trimmed = a[(a >= lo) & (a <= hi)]
        iqm = float(trimmed.mean()) if len(trimmed) > 0 else float(a.mean())
    else:
        iqm = float(a.mean())
    return {
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "iqm": iqm,
        "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
    }


def _run_interleaved_latency_cal(
    ent50: Dict[str, Any],
    ent25: Dict[str, Any],
    specs: List[Tuple[str, str, str, bool]],
    iters: Tuple[int, ...],
    seed: int,
    cal_n: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Single-process, GC-isolated, interleaved latency calibration per graph across all sweep models."""
    G = int(ent50["num_graphs"])
    n_use = min(int(cal_n), G)
    warm_idx = min(n_use, G - 1) if G > 1 else 0
    feat_slice = max(n_use, warm_idx + 1)
    eu, ev = ent50["edge_u"], ent50["edge_v"]
    scale_n = int(ent50["node_f"].shape[1])

    model_preds: Dict[str, Tuple[str, np.ndarray, Any, float]] = {}
    for name, kind, ckpt_path, use_50 in specs:
        if kind in ("kl", "bce", "gat", "mlp"):
            ent = ent50 if use_50 else ent25
            arr_a, arr_b, inf_ms = _infer_model(kind, ckpt_path, ent["features"][:feat_slice], scale_n, device)
            model_preds[name] = ("kl" if kind == "kl" else "logits", arr_a, arr_b, float(inf_ms))

    lats: Dict[str, Dict[int, List[float]]] = {name: {it: [] for it in iters} for name, *_ in specs}
    sched = AirtightMultiDroneScheduler(num_drones=3)
    order = [-1] + list(range(n_use))

    for step_idx, g_raw in enumerate(order):
        is_warmup = g_raw < 0
        g = warm_idx if is_warmup else g_raw
        inst = reconstruct_instance(ent25["node_f"][g], ent25["pair_f"][g], g, name_prefix="sweepcal")
        run_order = specs if step_idx % 2 == 0 else list(reversed(specs))

        gc.collect()
        gc.disable()
        step_res: Dict[str, Dict[int, float]] = {}
        try:
            for name, kind, _ckpt, _use50 in run_order:
                if kind == "scratch":
                    solver = TrueALNSSolver(num_drones=3, iterations=max(iters))
                    sn, _ = solver.solve_trajectory(inst, checkpoint_iterations=list(iters), seed=int(seed + g))
                    step_res[name] = {it: float(sn[it]["total_latency_ms"]) for it in iters}
                elif kind == "dist_sim":
                    sim = _distance_bb2_scores(ent25["pair_f"][g], eu, ev)
                    t0 = time.perf_counter()
                    init_sol = _decode_scores_bb2(inst, eu, ev, sim, sim, sched, name)
                    ov_ms = (time.perf_counter() - t0) * 1000.0
                    sn = run_warmstart_alns_trajectory(
                        inst, init_sol, checkpoint_iterations=iters, seed=int(seed + g), init_overhead_ms=ov_ms
                    )
                    step_res[name] = {it: float(sn[it]["total_latency_ms"]) for it in iters}
                else:
                    wmode, arr_a, arr_b, inf_ms = model_preds[name]
                    t0 = time.perf_counter()
                    if wmode == "kl":
                        init_sol = decode_kl_guided(inst, eu, ev, arr_a[g], arr_b[g], sched, apply_2opt=True)
                    else:
                        lg = arr_a[g].astype(np.float64)
                        lg = lg - lg.max(axis=-1, keepdims=True)
                        pr = np.exp(lg)
                        pr /= pr.sum(axis=-1, keepdims=True)
                        init_sol = _decode_scores_bb2(inst, eu, ev, pr[:, 1], pr[:, 2], sched, name)
                    ov_ms = (time.perf_counter() - t0) * 1000.0
                    sn = run_warmstart_alns_trajectory(
                        inst, init_sol, checkpoint_iterations=iters, seed=int(seed + g), init_overhead_ms=ov_ms
                    )
                    step_res[name] = {it: float(sn[it]["total_latency_ms"]) + inf_ms for it in iters}
        finally:
            gc.enable()

        if not is_warmup:
            for name, per_it in step_res.items():
                for it, val in per_it.items():
                    lats[name][it].append(val)

    return {
        "n_cal": int(n_use),
        "models": {
            name: {
                "inf_ms": float(model_preds[name][3]) if name in model_preds else 0.0,
                "by_iter": {str(it): _lat_summary(lats[name][it]) for it in iters},
            }
            for name, *_ in specs
        },
    }


def _apply_lat_cal(scale_entry: Dict[str, Any], cal: Dict[str, Any], iters: Tuple[int, ...]) -> None:
    n_cal = int(cal["n_cal"])
    for name, mcal in cal["models"].items():
        if name not in scale_entry:
            continue
        ent = scale_entry[name]
        ent["inf_ms_per_graph"] = float(mcal["inf_ms"])
        ent["lat_cal_n"] = n_cal
        ent["lat_stats"] = mcal["by_iter"]
        ent["lat_ms"] = {str(it): float(mcal["by_iter"][str(it)]["mean"]) for it in iters}
        print(
            f"  [Cal {name:<22}] " + " | ".join(f"@{it}={ent['lat_ms'][str(it)]:6.1f}ms" for it in iters),
            flush=True,
        )


def compute_paired_block(payload: Dict[str, Any], scales: Sequence[int], iters: Sequence[int]) -> None:
    payload["paired"] = {}
    for sc in scales:
        sc_s = str(sc)
        if sc_s not in payload.get("scales", {}):
            continue
        sc_d = payload["scales"][sc_s]
        payload["paired"][sc_s] = {}
        print(f"\n[Paired Wilcoxon | Unseen N={sc_s}]", flush=True)
        for it in iters:
            cp = str(it)
            payload["paired"][sc_s][cp] = {}
            a25 = np.asarray(sc_d["ARGUS_Global_25ep"]["per_graph"][cp], dtype=np.float64)
            a50 = np.asarray(sc_d["ARGUS_Global_50ep"]["per_graph"][cp], dtype=np.float64)
            for comp in ("BCE_Transformer_25ep", "Edge_GAT_25ep", "Edge_MLP_25ep", "Distance_BB2_Sim", "Scratch_Short50"):
                if comp not in sc_d:
                    continue
                b = np.asarray(sc_d[comp]["per_graph"][cp], dtype=np.float64)
                st25 = _paired_stats(a25, b)
                payload["paired"][sc_s][cp][f"ARGUS25_vs_{comp}"] = st25
                payload["paired"][sc_s][cp][f"ARGUS50_vs_{comp}"] = _paired_stats(a50, b)
                print(
                    f"  @{cp:<2} ARGUS25 vs {comp:<21}: d={st25['mean_diff_min']:+.2f}m "
                    f"[{st25['ci95_low_min']:+.2f}, {st25['ci95_high_min']:+.2f}] "
                    f"win={st25['win_pct']:.1f}% p={st25['p_value']:.2e}",
                    flush=True,
                )
            payload["paired"][sc_s][cp]["ARGUS50_vs_ARGUS25"] = _paired_stats(a50, a25)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", type=str, default=os.path.join(EXP_DIR, "data", "mdvrp_v3"))
    ap.add_argument("--ckpt", type=str, default=os.path.join(EXP_DIR, "checkpoints", "argus_global_best.pt"))
    ap.add_argument("--scales", type=str, default="32,50")
    ap.add_argument("--iters", type=str, default="0,10,25,50")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--lat_cal_n", type=int, default=32, help="Paired graphs/scale for single-core interleaved latency calibration")
    ap.add_argument("--recalibrate_only", action="store_true", help="Keep per-graph makespans from --out JSON and recalibrate latencies + paired stats")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true", help="Fast verification on 4 graphs/scale")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = resolve_data_root(args.data_dir)
    ckpt_dir = os.path.join(EXP_DIR, "checkpoints")
    scales = tuple(int(x) for x in args.scales.split(",") if x.strip())
    iters = tuple(int(x) for x in args.iters.split(",") if x.strip())
    out_path = args.out or os.path.join(
        EXP_DIR, "results", "alns_budget_sweep_smoke.json" if args.smoke else "alns_budget_sweep.json"
    )
    max_ev = 4 if args.smoke else None
    lat_cal_n = min(4, args.lat_cal_n) if args.smoke else int(args.lat_cal_n)

    fmean_25, fstd_25 = compute_pooled_feature_stats(root, (32, 50), max_per_scale=8 if args.smoke else None)
    ckpt_50 = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    fmean_50, fstd_50 = ckpt_50["feat_mean"], ckpt_50["feat_std"]
    del ckpt_50
    gc.collect()

    specs = [
        ("Scratch_Short50", "scratch", "", False),
        ("Distance_BB2_Sim", "dist_sim", "", False),
        ("ARGUS_Global_25ep", "kl", os.path.join(ckpt_dir, "ablation_argus_global_matched.pt"), False),
        ("BCE_Transformer_25ep", "bce", os.path.join(ckpt_dir, "ablation_bce_transformer_global.pt"), False),
        ("Edge_GAT_25ep", "gat", os.path.join(ckpt_dir, "ablation_edge_gat_gnn.pt"), False),
        ("Edge_MLP_25ep", "mlp", os.path.join(ckpt_dir, "ablation_edge_mlp_noattn.pt"), False),
        ("ARGUS_Global_50ep", "kl", args.ckpt, True),
    ]

    if args.recalibrate_only:
        with open(out_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        payload["config"] = {**vars(args), "resolved_root": root, "scales": list(scales), "iters": list(iters)}
        payload["latency_calibration_protocol"] = {
            "mode": "single_core_gc_disabled_interleaved_per_graph",
            "cal_n_per_regime": int(lat_cal_n),
        }
        for sc in scales:
            print(f"\n================ Recalibrating Unseen N={sc} (n_cal={lat_cal_n}) ================", flush=True)
            sp_25 = load_multiscale_tensors(root, "test_unseen", (sc,), fmean_25, fstd_25, keep_routing_metadata=True, max_per_scale=max(lat_cal_n + 1, 2))
            sp_50 = load_multiscale_tensors(root, "test_unseen", (sc,), fmean_50, fstd_50, keep_routing_metadata=True, max_per_scale=max(lat_cal_n + 1, 2))
            cal = _run_interleaved_latency_cal(sp_50[sc], sp_25[sc], specs, iters, args.seed, lat_cal_n, device)
            _apply_lat_cal(payload["scales"][str(sc)], cal, iters)
            del sp_25, sp_50
            gc.collect()
        compute_paired_block(payload, scales, iters)
        _atomic_save(out_path, payload)
        print(f"\n[+] Recalibrated sweep JSON in {(time.perf_counter()-t_start)/60:.1f} min -> {out_path}", flush=True)
        return

    payload: Dict[str, Any] = {
        "config": {**vars(args), "resolved_root": root, "scales": list(scales), "iters": list(iters)},
        "latency_calibration_protocol": (
            {"mode": "single_core_gc_disabled_interleaved_per_graph", "cal_n_per_regime": int(lat_cal_n)}
            if lat_cal_n > 0 else {"mode": "sequential_pool"}
        ),
        "scales": {},
        "paired": {},
    }

    sp_25 = load_multiscale_tensors(root, "test_unseen", scales, fmean_25, fstd_25, keep_routing_metadata=True, max_per_scale=max_ev)
    sp_50 = load_multiscale_tensors(root, "test_unseen", scales, fmean_50, fstd_50, keep_routing_metadata=True, max_per_scale=max_ev)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for sc in scales:
            sc_s = str(sc)
            payload["scales"][sc_s] = {}
            for name, kind, ckpt_path, use_50 in specs:
                ent = sp_50[sc] if use_50 else sp_25[sc]
                G = int(ent["num_graphs"])
                eu, ev = ent["edge_u"], ent["edge_v"]
                alns_ref = ent["makespans"]
                t0 = time.perf_counter()
                inf_ms = 0.0
                if kind == "scratch":
                    tasks = [(g, ent["node_f"][g], ent["pair_f"][g], args.seed + g, iters, name) for g in range(G)]
                    res = list(pool.map(_scratch_worker, tasks))
                elif kind == "dist_sim":
                    tasks = []
                    for g in range(G):
                        sim = _distance_bb2_scores(ent["pair_f"][g], eu, ev)
                        tasks.append((g, ent["node_f"][g], ent["pair_f"][g], eu, ev, "raw_scores", sim, sim, args.seed + g, iters, name))
                    res = list(pool.map(_warmstart_worker, tasks))
                else:
                    arr_a, arr_b, inf_ms = _infer_model(kind, ckpt_path, ent["features"], sc, device)
                    wmode = "kl" if kind == "kl" else "logits"
                    tasks = [
                        (g, ent["node_f"][g], ent["pair_f"][g], eu, ev, wmode, arr_a[g], (arr_b[g] if arr_b is not None else None), args.seed + g, iters, name)
                        for g in range(G)
                    ]
                    res = list(pool.map(_warmstart_worker, tasks))
                wall = time.perf_counter() - t0
                entry = _summarize(res, alns_ref, iters, wall, inf_ms)
                payload["scales"][sc_s][name] = entry
                _atomic_save(out_path, payload)
                m = entry["means_min"]
                print(
                    f"[{name:<22} | Unseen N={sc}] "
                    + " -> ".join(f"@{it}={m[str(it)]:.2f}m" for it in iters)
                    + f" (gap@{iters[-1]}={entry['gaps_pct'][str(iters[-1])]:+.2f}%) [{wall:.1f}s]",
                    flush=True,
                )

            if lat_cal_n > 0:
                cal = _run_interleaved_latency_cal(sp_50[sc], sp_25[sc], specs, iters, args.seed, lat_cal_n, device)
                _apply_lat_cal(payload["scales"][sc_s], cal, iters)

    compute_paired_block(payload, scales, iters)
    payload["total_wall_sec"] = float(time.perf_counter() - t_start)
    _atomic_save(out_path, payload)
    print(f"\n[+] Saved ALNS budget sweep in {payload['total_wall_sec']/60:.1f} min -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
