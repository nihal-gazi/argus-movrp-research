"""
Adaptive uncertainty guidance for warm-started ALNS.

The paper found that static guidance (encoder uncertainties from iteration 0) helps for N <= 50
but is 1.77 min worse than plain ALNS at N = 100, because the iteration-0 scores go stale as the
search reshapes the route. Re-running the encoder does not help: the edge features depend only on
the instance, not on the current solution, so the encoder output would be identical.

This script evaluates *adaptive* guidance instead: the weight of the encoder prior in the
uncertainty destroy operator decays as exp(-it / tau), shifting it toward current-solution
removal costs. For every instance, Plain, Guided (static) and Guided (tau) start from the same
ARGUS-BB2 schedule with the same seed, and all are compared with paired Wilcoxon tests.

Output: results/adaptive_guidance.json (the published results files are not modified).

    python scripts/eval_adaptive_guidance.py --data_dir data/mdvrp_v3 --scales 50,75,100 --taus 25,50,100
"""

import os
import sys
import json
import time
import argparse
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Tuple

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
import torch

EXP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

from src.argus_global_encoder import ARGUSPointCloudEncoder
from src.mdvrp_simulator import AirtightMultiDroneScheduler
from src.bb2_pipeline import (
    DEFAULT_TRAIN_BATCH_SIZES,
    resolve_data_root,
    load_multiscale_tensors,
    reconstruct_instance,
    decode_kl_guided,
    run_warmstart_alns_trajectory,
    run_argus_guided_alns,
)
from scripts.run_ablations_and_significance import _paired_stats


def _worker(task: Tuple[Any, ...]) -> Dict[str, Any]:
    g, nf, pf, eu, ev, mu_g, ls_g, seed, iters, taus = task
    inst = reconstruct_instance(nf, pf, g, name_prefix="adg")
    sched = AirtightMultiDroneScheduler(num_drones=3)
    t0 = time.perf_counter()
    init_sol = decode_kl_guided(inst, eu, ev, mu_g, ls_g, sched, apply_2opt=True)
    ov_ms = (time.perf_counter() - t0) * 1000.0

    def _pack(snaps):
        return {int(k): (float(v["makespan_min"]), float(v["total_latency_ms"])) for k, v in snaps.items()}

    out = {
        "g": g,
        "plain": _pack(run_warmstart_alns_trajectory(inst, init_sol, iters, seed=seed, init_overhead_ms=ov_ms)),
        "static": _pack(run_argus_guided_alns(inst, init_sol, eu, ev, mu_g, ls_g, iters, seed=seed, init_overhead_ms=ov_ms)),
    }
    for tau in taus:
        out[f"tau{tau:g}"] = _pack(
            run_argus_guided_alns(inst, init_sol, eu, ev, mu_g, ls_g, iters, seed=seed, init_overhead_ms=ov_ms, guidance_tau=tau)
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", default=os.path.join(EXP_DIR, "data", "mdvrp_v3"))
    ap.add_argument("--checkpoint", default=os.path.join(EXP_DIR, "checkpoints", "argus_global_best.pt"))
    ap.add_argument("--split", default="test_unseen", choices=["test_unseen", "test_ood_clustered"])
    ap.add_argument("--scales", default="50,75,100")
    ap.add_argument("--taus", default="25,50,100", help="comma-separated decay constants in iterations")
    ap.add_argument("--iters", default="0,50,100,150,200")
    ap.add_argument("--max_graphs", type=int, default=0, help="limit instances per size (0 = all)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(EXP_DIR, "results", "adaptive_guidance.json"))
    args = ap.parse_args()

    t_wall = time.perf_counter()
    scales = [int(x) for x in args.scales.split(",") if x.strip()]
    taus = [float(x) for x in args.taus.split(",") if x.strip()]
    iters = tuple(int(x) for x in args.iters.split(",") if x.strip())
    last = max(iters)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = resolve_data_root(args.data_dir)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = ARGUSPointCloudEncoder(
        in_dim=26, d_model=128, nhead=4, num_layers=4, dim_feedforward=512, latent_dim=8, dropout=0.1, attention_mode="global"
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    data = load_multiscale_tensors(
        root, args.split, scales, ckpt["feat_mean"], ckpt["feat_std"], keep_routing_metadata=True,
        max_per_scale=args.max_graphs or None,
    )
    results: Dict[str, Any] = {}
    variants = ["plain", "static"] + [f"tau{t:g}" for t in taus]
    for sc, ent in sorted(data.items()):
        G = ent["num_graphs"]
        bs = DEFAULT_TRAIN_BATCH_SIZES.get(sc, 4)
        mus: List[np.ndarray] = []
        lss: List[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, G, bs):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    m, l = model(ent["features"][i : i + bs].to(device))
                mus.append(m.float().cpu().numpy())
                lss.append(l.float().cpu().numpy())
        mu_np, ls_np = np.concatenate(mus, 0), np.concatenate(lss, 0)

        tasks = [
            (g, ent["node_f"][g], ent["pair_f"][g], ent["edge_u"], ent["edge_v"], mu_np[g], ls_np[g], 42 + g, iters, taus)
            for g in range(G)
        ]
        t0 = time.perf_counter()
        n_wrk = min(args.workers, G)
        if n_wrk > 1:
            with ProcessPoolExecutor(max_workers=n_wrk) as ex:
                res = list(ex.map(_worker, tasks))
        else:
            res = [_worker(t) for t in tasks]

        ref = np.asarray(ent["makespans"], dtype=np.float64)
        ms = {v: {it: np.asarray([r[v][it][0] for r in res]) for it in iters} for v in variants}
        lat = {v: float(np.mean([r[v][last][1] for r in res])) for v in variants}
        entry: Dict[str, Any] = {
            "num_graphs": G,
            "ref_alns500_mean": float(ref.mean()),
            "means": {v: {str(it): float(ms[v][it].mean()) for it in iters} for v in variants},
            "gap_pct_at_last": {v: float(np.mean(100.0 * (ms[v][last] - ref) / ref)) for v in variants},
            "latency_ms_at_last": lat,
            "paired_at_last": {},
        }
        for v in variants[1:]:
            entry["paired_at_last"][f"{v}_vs_plain"] = _paired_stats(ms[v][last], ms["plain"][last])
        for v in variants[2:]:
            entry["paired_at_last"][f"{v}_vs_static"] = _paired_stats(ms[v][last], ms["static"][last])
        results[str(sc)] = entry

        line = " | ".join(f"{v}={ms[v][last].mean():.2f}" for v in variants)
        print(f"[N={sc} {args.split} G={G}] @{last}: {line}  ({time.perf_counter() - t0:.0f}s)")
        for v in variants[1:]:
            st = entry["paired_at_last"][f"{v}_vs_plain"]
            print(f"    {v:>8} - plain: {st['mean_diff_min']:+.2f} min, win {st['win_pct']:.1f}%, p={st['wilcoxon_p']:.2e}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"config": {**vars(args), "wall_sec": time.perf_counter() - t_wall}, "split": args.split, "by_scale": results}, f, indent=2)
    print(f"[+] Saved -> {args.out}")


if __name__ == "__main__":
    main()
