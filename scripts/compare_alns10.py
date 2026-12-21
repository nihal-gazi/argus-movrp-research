"""
ALNS@10 Short-Polishing Comparison Across All Scales (N=12..100 & OOD Clustered).

Compares 10 iterations of ALNS fine-polishing (`warm_iter=10`) initialized from:
  - Flagship 50-epoch `ARGUS-Global` (Plain@10 and Guided@10 with Uncertainty Prune)
  - Matched 25-epoch baselines (`ARGUS_Global_25ep`, `BCE_Transformer_25ep`,
    `Edge_GAT_25ep`, `Edge_MLP_25ep`)
against cold-start `Scratch` ALNS evaluated independently at budgets
`k in {10, 15, 20, 25, 30}` (plus `Scratch@0`) to identify:
  1. The exact Scratch iteration count `k` where `Scratch@k` matches `ARGUS@10`.
  2. End-to-end latency speedup (including GPU inference + BB2 decode + ALNS@10) vs.
     equivalent-quality `Scratch@k`.
  3. Whether KL-manifold warm starts retain a significant advantage over external
     neural baselines after short 10-iteration polishing.

Usage:
  python scripts/compare_alns10.py --data_dir data/mdvrp_v3 --workers 6
"""

import gc
import os
import sys
import json
import time
import argparse
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, Any, Tuple, List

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
    ALL_TRAIN_SCALES,
    ALL_OOD_SCALES,
    resolve_data_root,
    compute_pooled_feature_stats,
    load_multiscale_tensors,
    reconstruct_instance,
    decode_kl_guided,
    _build_tour_and_promote,
    run_warmstart_alns_trajectory,
    run_argus_guided_alns,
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


def _scratch_budget_worker(task: Tuple[Any, ...]) -> Dict[str, Any]:
    """Runs independent `TrueALNSSolver(iterations=budget)` so cooling matches exact budget."""
    g, nf, pf, seed, budget, tag = task
    inst = reconstruct_instance(nf, pf, g, name_prefix=tag)
    solver = TrueALNSSolver(num_drones=3, iterations=int(budget))
    cps = [0, int(budget)] if int(budget) > 0 else [0]
    snaps, _ = solver.solve_trajectory(inst, checkpoint_iterations=cps, seed=int(seed))
    s_end = snaps[int(budget)]
    return {
        "g": int(g),
        "ms_0": float(snaps[0]["makespan_min"]),
        "lt_0": float(snaps[0]["total_latency_ms"]),
        "ms_end": float(s_end["makespan_min"]),
        "lt_end": float(s_end["total_latency_ms"]),
    }


def _warmstart_worker(task: Tuple[Any, ...]) -> Dict[str, Any]:
    g, nf, pf, eu, ev, mode, arr_a, arr_b, seed, warm_iter, guided, tag = task
    inst = reconstruct_instance(nf, pf, g, name_prefix=tag)
    sched = AirtightMultiDroneScheduler(num_drones=3)

    t0 = time.perf_counter()
    if mode == "kl":
        init_sol = decode_kl_guided(inst, eu, ev, arr_a, arr_b, sched, apply_2opt=True)
    else:
        lg = arr_a.astype(np.float64)
        lg = lg - lg.max(axis=-1, keepdims=True)
        pr = np.exp(lg)
        pr /= pr.sum(axis=-1, keepdims=True)
        init_sol = _decode_scores_bb2(inst, eu, ev, pr[:, 1], pr[:, 2], sched, tag)
    ov_ms = (time.perf_counter() - t0) * 1000.0

    cps = (0, int(warm_iter))
    if guided:
        snaps = run_argus_guided_alns(
            inst, init_sol, eu, ev, arr_a, arr_b,
            checkpoint_iterations=cps, seed=int(seed), init_overhead_ms=ov_ms,
        )
    else:
        snaps = run_warmstart_alns_trajectory(
            inst, init_sol, checkpoint_iterations=cps, seed=int(seed), init_overhead_ms=ov_ms,
        )
    return {
        "g": int(g),
        "ms_0": float(snaps[0]["makespan_min"]),
        "lt_0": float(snaps[0]["total_latency_ms"]),
        "ms_end": float(snaps[int(warm_iter)]["makespan_min"]),
        "lt_end": float(snaps[int(warm_iter)]["total_latency_ms"]),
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

    bs = 2 if scale_n >= 75 else (4 if scale_n >= 50 else 8)
    outs_a, outs_b = [], []
    if device.type == "cuda":
        # Warm up CUDA kernels/allocator before timing so the first regime is not penalized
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
    model_specs: List[Tuple[str, str, str, bool, bool]],
    scratch_budgets: List[int],
    warm_iter: int,
    seed: int,
    cal_n: int,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Single-process, GC-isolated, interleaved latency calibration across matched graphs.

    Eliminates ProcessPoolExecutor worker contention and wave-to-wave OS scheduling
    spikes by timing all Scratch budgets and warm-started models back-to-back per graph
    on one core (preceded by a discarded warmup graph and alternating comparator order).
    """
    G = int(ent50["num_graphs"])
    n_use = min(int(cal_n), G)
    warm_idx = min(n_use, G - 1) if G > 1 else 0
    feat_slice = max(n_use, warm_idx + 1)
    eu, ev = ent50["edge_u"], ent50["edge_v"]

    # Cache GPU predictions & clean warmed CUDA inference latency once per regime
    model_preds: Dict[str, Tuple[str, np.ndarray, Any, float, bool]] = {}
    for mname, kind, ckpt_path, guided, use_50 in model_specs:
        ent = ent50 if use_50 else ent25
        arr_a, arr_b, inf_ms = _infer_model(kind, ckpt_path, ent["features"][:feat_slice], int(ent["node_f"].shape[1]), device)
        model_preds[mname] = ("kl" if kind == "kl" else "logits", arr_a, arr_b, float(inf_ms), guided)

    scr_lat: Dict[int, List[float]] = {int(kb): [] for kb in scratch_budgets}
    scr0_lat: List[float] = []
    mod_lat0: Dict[str, List[float]] = {m[0]: [] for m in model_specs}
    mod_lat10: Dict[str, List[float]] = {m[0]: [] for m in model_specs}

    order = [-1] + list(range(n_use))  # -1 is a discarded JIT/cache warmup pass
    sched = AirtightMultiDroneScheduler(num_drones=3)

    for step_idx, g_raw in enumerate(order):
        is_warmup = g_raw < 0
        g = warm_idx if is_warmup else g_raw
        inst = reconstruct_instance(ent50["node_f"][g], ent50["pair_f"][g], g, name_prefix="latcal")

        def _time_scratch() -> Tuple[List[float], Dict[int, float]]:
            s0_vals: List[float] = []
            sb_vals: Dict[int, float] = {}
            for kb in scratch_budgets:
                solver = TrueALNSSolver(num_drones=3, iterations=int(kb))
                sn, _ = solver.solve_trajectory(inst, checkpoint_iterations=[0, int(kb)], seed=int(seed + g))
                s0_vals.append(float(sn[0]["total_latency_ms"]))
                sb_vals[int(kb)] = float(sn[int(kb)]["total_latency_ms"])
            return s0_vals, sb_vals

        def _time_models() -> Dict[str, Tuple[float, float]]:
            out_m: Dict[str, Tuple[float, float]] = {}
            for mname, kind, _ckpt, guided, _use50 in model_specs:
                wmode, arr_a, arr_b, inf_ms, is_g = model_preds[mname]
                t0 = time.perf_counter()
                if wmode == "kl":
                    init_sol = decode_kl_guided(inst, eu, ev, arr_a[g], arr_b[g], sched, apply_2opt=True)
                else:
                    lg = arr_a[g].astype(np.float64)
                    lg = lg - lg.max(axis=-1, keepdims=True)
                    pr = np.exp(lg)
                    pr /= pr.sum(axis=-1, keepdims=True)
                    init_sol = _decode_scores_bb2(inst, eu, ev, pr[:, 1], pr[:, 2], sched, mname)
                ov_ms = (time.perf_counter() - t0) * 1000.0
                cps = (0, int(warm_iter))
                if is_g:
                    sn = run_argus_guided_alns(
                        inst, init_sol, eu, ev, arr_a[g], arr_b[g],
                        checkpoint_iterations=cps, seed=int(seed + g), init_overhead_ms=ov_ms,
                    )
                else:
                    sn = run_warmstart_alns_trajectory(
                        inst, init_sol, checkpoint_iterations=cps, seed=int(seed + g), init_overhead_ms=ov_ms,
                    )
                out_m[mname] = (float(sn[0]["total_latency_ms"]) + inf_ms, float(sn[int(warm_iter)]["total_latency_ms"]) + inf_ms)
            return out_m

        gc.collect()
        gc.disable()
        try:
            if step_idx % 2 == 0:
                s0_vals, sb_vals = _time_scratch()
                m_vals = _time_models()
            else:
                m_vals = _time_models()
                s0_vals, sb_vals = _time_scratch()
        finally:
            gc.enable()

        if not is_warmup:
            scr0_lat.append(float(np.mean(s0_vals)))
            for kb, v in sb_vals.items():
                scr_lat[kb].append(v)
            for mname, (l0, l10) in m_vals.items():
                mod_lat0[mname].append(l0)
                mod_lat10[mname].append(l10)

    return {
        "n_cal": int(n_use),
        "scratch_0": _lat_summary(scr0_lat),
        "scratch": {str(kb): _lat_summary(scr_lat[kb]) for kb in scratch_budgets},
        "models": {
            mname: {
                "inf_ms": model_preds[mname][3],
                "lat_0": _lat_summary(mod_lat0[mname]),
                "lat_end": _lat_summary(mod_lat10[mname]),
            }
            for mname, *_ in model_specs
        },
    }


def _apply_lat_cal(
    reg_entry: Dict[str, Any], cal: Dict[str, Any], scratch_budgets: List[int], warm_iter: int
) -> None:
    """Overwrites latency fields with spike-free single-core interleaved calibration stats."""
    n_cal = int(cal["n_cal"])
    if "0" in reg_entry["scratch"]:
        s0 = cal["scratch_0"]
        reg_entry["scratch"]["0"]["lat_ms"] = s0["mean"]
        reg_entry["scratch"]["0"]["lat_stats"] = s0
        reg_entry["scratch"]["0"]["lat_cal_n"] = n_cal
    for kb in scratch_budgets:
        key = str(kb)
        if key in reg_entry["scratch"] and key in cal["scratch"]:
            st = cal["scratch"][key]
            reg_entry["scratch"][key]["lat_ms"] = st["mean"]
            reg_entry["scratch"][key]["lat_stats"] = st
            reg_entry["scratch"][key]["lat_cal_n"] = n_cal
            print(
                f"  [Cal Scratch@{kb:<2}] mean={st['mean']:6.1f}ms | med={st['median']:6.1f}ms | iqm={st['iqm']:6.1f}ms (std={st['std']:5.1f}ms)",
                flush=True,
            )
    for mname, mcal in cal["models"].items():
        if mname not in reg_entry["models"]:
            continue
        ent = reg_entry["models"][mname]
        ent["inf_ms_per_graph"] = float(mcal["inf_ms"])
        ent["lat_0_ms"] = float(mcal["lat_0"]["mean"])
        ent["lat_0_stats"] = mcal["lat_0"]
        ent["lat_end_ms"] = float(mcal["lat_end"]["mean"])
        ent["lat_end_stats"] = mcal["lat_end"]
        ent["lat_cal_n"] = n_cal
        print(
            f"  [Cal {mname:<24}] @0={ent['lat_0_ms']:6.1f}ms -> @{warm_iter}={ent['lat_end_ms']:6.1f}ms "
            f"(med={mcal['lat_end']['median']:6.1f}ms, iqm={mcal['lat_end']['iqm']:6.1f}ms, gpu={mcal['inf_ms']:4.2f}ms)",
            flush=True,
        )
    s20 = reg_entry["scratch"].get("20", {}).get("lat_ms", float("nan"))
    a50 = reg_entry["models"].get("ARGUS_Global_50ep", {}).get("lat_end_ms", float("nan"))
    if np.isfinite(s20) and np.isfinite(a50) and a50 > 0:
        print(f"  -> Calibrated latency: ARGUS50@10={a50:.1f}ms vs Scratch@20={s20:.1f}ms ({s20/a50:.2f}x)", flush=True)


def _pack(res: List[Dict[str, Any]], alns_ref: np.ndarray, wall_sec: float, inf_ms: float = 0.0) -> Dict[str, Any]:
    ms0 = np.asarray([r["ms_0"] for r in res], dtype=np.float64)
    lt0 = np.asarray([r["lt_0"] for r in res], dtype=np.float64)
    ms_end = np.asarray([r["ms_end"] for r in res], dtype=np.float64)
    lt_end = np.asarray([r["lt_end"] for r in res], dtype=np.float64)
    return {
        "num_graphs": int(len(res)),
        "wall_sec": float(wall_sec),
        "inf_ms_per_graph": float(inf_ms),
        "ref_alns500_mean": float(alns_ref.mean()),
        "ms_0_mean": float(ms0.mean()),
        "gap_0_pct": float(np.mean(100.0 * (ms0 - alns_ref) / alns_ref)),
        "lat_0_ms": float(lt0.mean() + inf_ms),
        "ms_end_mean": float(ms_end.mean()),
        "gap_end_pct": float(np.mean(100.0 * (ms_end - alns_ref) / alns_ref)),
        "lat_end_ms": float(lt_end.mean() + inf_ms),
        "per_graph_0": ms0.tolist(),
        "per_graph_end": ms_end.tolist(),
    }


def _interp_crossover(target_ms: float, scratch_points: List[Tuple[int, float]]) -> float:
    """Linearly interpolates equivalent Scratch iteration count for `target_ms`."""
    pts = sorted(scratch_points, key=lambda x: x[0])
    if target_ms >= pts[0][1]:
        return float(pts[0][0])
    for (k0, v0), (k1, v1) in zip(pts[:-1], pts[1:]):
        if v0 >= target_ms >= v1 and abs(v0 - v1) > 1e-9:
            frac = (v0 - target_ms) / (v0 - v1)
            return float(k0 + frac * (k1 - k0))
    return float(pts[-1][0])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", type=str, default=os.path.join(EXP_DIR, "data", "mdvrp_v3"))
    ap.add_argument("--ckpt", type=str, default=os.path.join(EXP_DIR, "checkpoints", "argus_global_best.pt"))
    ap.add_argument("--warm_iter", type=int, default=10)
    ap.add_argument("--scratch_budgets", type=str, default="10,15,20,25,30,40")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--lat_cal_n", type=int, default=32, help="Paired graphs/regime for single-core interleaved latency calibration (0 disables)")
    ap.add_argument("--recalibrate_only", action="store_true", help="Keep quality stats from --out JSON and recalibrate latencies only")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true", help="Fast verification on 4 graphs/scale")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = resolve_data_root(args.data_dir)
    ckpt_dir = os.path.join(EXP_DIR, "checkpoints")
    out_path = args.out or os.path.join(
        EXP_DIR, "results", "alns10_comparison_smoke.json" if args.smoke else "alns10_comparison.json"
    )
    scratch_budgets = [int(x) for x in args.scratch_budgets.split(",") if x.strip()]
    max_ev = 4 if args.smoke else None
    lat_cal_n = min(4, args.lat_cal_n) if args.smoke else int(args.lat_cal_n)

    ckpt_flag = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    fmean_50, fstd_50 = ckpt_flag["feat_mean"], ckpt_flag["feat_std"]
    del ckpt_flag
    fmean_25, fstd_25 = compute_pooled_feature_stats(root, (32, 50), max_per_scale=8 if args.smoke else None)
    gc.collect()

    regimes = [("test_unseen", sc) for sc in ALL_TRAIN_SCALES] + [("test_ood_clustered", sc) for sc in ALL_OOD_SCALES]
    model_specs = [
        ("ARGUS_Global_50ep", "kl", args.ckpt, False, True),
        ("ARGUS_Global_50ep_Guided", "kl", args.ckpt, True, True),
        ("ARGUS_Global_25ep", "kl", os.path.join(ckpt_dir, "ablation_argus_global_matched.pt"), False, False),
        ("BCE_Transformer_25ep", "bce", os.path.join(ckpt_dir, "ablation_bce_transformer_global.pt"), False, False),
        ("Edge_GAT_25ep", "gat", os.path.join(ckpt_dir, "ablation_edge_gat_gnn.pt"), False, False),
        ("Edge_MLP_25ep", "mlp", os.path.join(ckpt_dir, "ablation_edge_mlp_noattn.pt"), False, False),
    ]

    if args.recalibrate_only:
        with open(out_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        payload["latency_calibration_protocol"] = {
            "mode": "single_core_gc_disabled_interleaved_per_graph",
            "cal_n_per_regime": int(lat_cal_n),
            "warm_iter": int(args.warm_iter),
        }
        for split_name, sc in regimes:
            reg_key = f"{split_name}_{sc}"
            reg_entry = payload["regimes"][reg_key]
            print(f"\n================ Recalibrating {reg_key} (n_cal={lat_cal_n}, single-core interleaved) ================", flush=True)
            sp_50 = load_multiscale_tensors(root, split_name, (sc,), fmean_50, fstd_50, keep_routing_metadata=True, max_per_scale=max(lat_cal_n + 1, 2))
            sp_25 = load_multiscale_tensors(root, split_name, (sc,), fmean_25, fstd_25, keep_routing_metadata=True, max_per_scale=max(lat_cal_n + 1, 2))
            cal = _run_interleaved_latency_cal(
                sp_50[sc], sp_25[sc], model_specs, scratch_budgets, args.warm_iter, args.seed, lat_cal_n, device
            )
            _apply_lat_cal(reg_entry, cal, scratch_budgets, args.warm_iter)
            _atomic_save(out_path, payload)
            del sp_50, sp_25
            gc.collect()
        print(f"\n[+] Updated spike-free interleaved latencies in {(time.perf_counter()-t_start)/60:.1f} min -> {out_path}", flush=True)
        return

    payload: Dict[str, Any] = {
        "config": {**vars(args), "resolved_root": root, "scratch_budgets": scratch_budgets},
        "latency_calibration_protocol": (
            {"mode": "single_core_gc_disabled_interleaved_per_graph", "cal_n_per_regime": int(lat_cal_n)}
            if lat_cal_n > 0 else {"mode": "sequential_pool"}
        ),
        "regimes": {},
    }

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for split_name, sc in regimes:
            reg_key = f"{split_name}_{sc}"
            print(f"\n================ {reg_key} (ALNS@{args.warm_iter} vs Scratch@{{{args.scratch_budgets}}}) ================", flush=True)
            sp_50 = load_multiscale_tensors(root, split_name, (sc,), fmean_50, fstd_50, keep_routing_metadata=True, max_per_scale=max_ev)
            sp_25 = load_multiscale_tensors(root, split_name, (sc,), fmean_25, fstd_25, keep_routing_metadata=True, max_per_scale=max_ev)
            ent50, ent25 = sp_50[sc], sp_25[sc]
            G = int(ent50["num_graphs"])
            eu, ev = ent50["edge_u"], ent50["edge_v"]
            alns_ref = ent50["makespans"]

            reg_entry: Dict[str, Any] = {"num_graphs": G, "ref_alns500_mean": float(alns_ref.mean()), "scratch": {}, "models": {}, "paired": {}}

            # Independent Scratch budgets (each uses exact budget SA cooling)
            scr_pts: List[Tuple[int, float]] = []
            for kb in scratch_budgets:
                t0 = time.perf_counter()
                tasks = [(g, ent50["node_f"][g], ent50["pair_f"][g], args.seed + g, kb, f"Scratch_{kb}") for g in range(G)]
                res = list(pool.map(_scratch_budget_worker, tasks))
                packed = _pack(res, alns_ref, time.perf_counter() - t0)
                if "0" not in reg_entry["scratch"]:
                    reg_entry["scratch"]["0"] = {
                        "ms_mean": packed["ms_0_mean"],
                        "gap_pct": packed["gap_0_pct"],
                        "lat_ms": packed["lat_0_ms"],
                        "per_graph": packed["per_graph_0"],
                    }
                    scr_pts.append((0, packed["ms_0_mean"]))
                reg_entry["scratch"][str(kb)] = {
                    "ms_mean": packed["ms_end_mean"],
                    "gap_pct": packed["gap_end_pct"],
                    "lat_ms": packed["lat_end_ms"],
                    "wall_sec": packed["wall_sec"],
                    "per_graph": packed["per_graph_end"],
                }
                scr_pts.append((kb, packed["ms_end_mean"]))
                print(
                    f"  [Scratch@{kb:<2}] {packed['ms_end_mean']:6.2f}m ({packed['gap_end_pct']:+5.2f}%) | lat={packed['lat_end_ms']:6.1f}ms",
                    flush=True,
                )

            # Warm-started neural baselines at warm_iter
            for mname, kind, ckpt_path, guided, use_50 in model_specs:
                ent = ent50 if use_50 else ent25
                t0 = time.perf_counter()
                arr_a, arr_b, inf_ms = _infer_model(kind, ckpt_path, ent["features"], sc, device)
                wmode = "kl" if kind == "kl" else "logits"
                tasks = [
                    (g, ent["node_f"][g], ent["pair_f"][g], eu, ev, wmode, arr_a[g], (arr_b[g] if arr_b is not None else None),
                     args.seed + g, args.warm_iter, guided, mname)
                    for g in range(G)
                ]
                res = list(pool.map(_warmstart_worker, tasks))
                packed = _pack(res, alns_ref, time.perf_counter() - t0, inf_ms=inf_ms)
                reg_entry["models"][mname] = packed
                print(
                    f"  [{mname:<24}] @0={packed['ms_0_mean']:6.2f}m (lat={packed['lat_0_ms']:6.1f}ms) -> "
                    f"@{args.warm_iter}={packed['ms_end_mean']:6.2f}m ({packed['gap_end_pct']:+5.2f}%, lat={packed['lat_end_ms']:6.1f}ms)",
                    flush=True,
                )

            # Crossover & paired significance analysis
            a50_arr = np.asarray(reg_entry["models"]["ARGUS_Global_50ep"]["per_graph_end"])
            a50_g_arr = np.asarray(reg_entry["models"]["ARGUS_Global_50ep_Guided"]["per_graph_end"])
            a25_arr = np.asarray(reg_entry["models"]["ARGUS_Global_25ep"]["per_graph_end"])
            a50_mean = reg_entry["models"]["ARGUS_Global_50ep"]["ms_end_mean"]
            eq_k = _interp_crossover(a50_mean, scr_pts)
            reg_entry["argus50_equiv_scratch_iter"] = eq_k

            for kb in (10, 20, 25):
                if str(kb) in reg_entry["scratch"]:
                    s_arr = np.asarray(reg_entry["scratch"][str(kb)]["per_graph"])
                    reg_entry["paired"][f"ARGUS50_{args.warm_iter}_vs_Scratch{kb}"] = _paired_stats(a50_arr, s_arr)
                    reg_entry["paired"][f"ARGUS50Guided_{args.warm_iter}_vs_Scratch{kb}"] = _paired_stats(a50_g_arr, s_arr)
            for comp in ("BCE_Transformer_25ep", "Edge_GAT_25ep", "Edge_MLP_25ep"):
                c_arr = np.asarray(reg_entry["models"][comp]["per_graph_end"])
                reg_entry["paired"][f"ARGUS25_{args.warm_iter}_vs_{comp}"] = _paired_stats(a25_arr, c_arr)
                reg_entry["paired"][f"ARGUS50_{args.warm_iter}_vs_{comp}"] = _paired_stats(a50_arr, c_arr)

            reg_entry["paired"]["ARGUS50Guided_vs_Plain"] = _paired_stats(a50_g_arr, a50_arr)

            if lat_cal_n > 0:
                cal = _run_interleaved_latency_cal(
                    ent50, ent25, model_specs, scratch_budgets, args.warm_iter, args.seed, lat_cal_n, device
                )
                _apply_lat_cal(reg_entry, cal, scratch_budgets, args.warm_iter)

            lat_a10 = reg_entry["models"]["ARGUS_Global_50ep"]["lat_end_ms"]
            s20_lat = reg_entry["scratch"].get("20", {}).get("lat_ms", float("nan"))
            st10 = reg_entry["paired"].get(f"ARGUS50_{args.warm_iter}_vs_Scratch10", {})
            st20 = reg_entry["paired"].get(f"ARGUS50_{args.warm_iter}_vs_Scratch20", {})
            print(
                f"  -> Equiv Scratch iter ~ {eq_k:.1f} | "
                f"vs Scr@10: {st10.get('mean_diff_min', 0):+.2f}m (p={st10.get('p_value', 1):.2e}) | "
                f"vs Scr@20: {st20.get('mean_diff_min', 0):+.2f}m (p={st20.get('p_value', 1):.2e}, lat {lat_a10:.1f} vs {s20_lat:.1f}ms, {s20_lat/lat_a10:.2f}x)",
                flush=True,
            )

            payload["regimes"][reg_key] = reg_entry
            _atomic_save(out_path, payload)
            del sp_50, sp_25, ent50, ent25
            gc.collect()

    payload["total_wall_sec"] = float(time.perf_counter() - t_start)
    _atomic_save(out_path, payload)
    print(f"\n[+] Saved ALNS@{args.warm_iter} comparison in {payload['total_wall_sec']/60:.1f} min -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
