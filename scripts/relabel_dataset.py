"""
Relabel training instances with a larger ALNS budget (higher-quality reference labels).

In MDVRP-15K the training labels for N = 50, 75 and 100 come from 400, 350 and 300 ALNS
iterations, while validation and test references use 500. This script re-solves the stored
training instances with `--iters` iterations and `--restarts` independent restarts, keeps the
better of the new and the stored schedule for every instance, verifies every bundle with the
simulator, and writes a complete dataset copy to `--out_dir`:

  * relabelled splits/sizes are rewritten,
  * every other file is hard-linked (or copied) unchanged, so validation and test are identical,
  * relabel_manifest.json records per-size improvement statistics.

The source dataset is never modified. The run is resumable: finished instances are cached in
`<out_dir>/_relabel_partial/` and skipped on restart.

    python scripts/relabel_dataset.py --data_dir data/mdvrp_v3 --out_dir data/mdvrp_v3_hq \\
        --scales 50,75,100 --iters 500 --restarts 3 --workers 8
    python scripts/train_multiscale.py --data_dir data/mdvrp_v3_hq --epochs 50 --fresh
"""

import os
import sys
import json
import time
import shutil
import argparse
import multiprocessing as mp
from typing import Any, Dict, List

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np

EXP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

from src.mdvrp_simulator import _worker_init, relabel_instance_worker  # torch-free


def _link_or_copy(src: str, dst: str) -> None:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst):
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _mirror_dataset(src_root: str, out_root: str, skip: set) -> None:
    for dirpath, _, files in os.walk(src_root):
        if "_shards" in dirpath or "_relabel_partial" in dirpath:
            continue
        for fn in files:
            src = os.path.join(dirpath, fn)
            rel = os.path.relpath(src, src_root)
            if rel in skip:
                continue
            _link_or_copy(src, os.path.join(out_root, rel))


def relabel_bundle(bundle: Dict[str, Any], iters: int, restarts: int, workers: int, cache_path: str,
                   max_instances: int = 0, chunk: int = 64) -> Dict[str, Any]:
    """Re-solves the instances of one bundle in place and returns improvement statistics."""
    import torch

    G = int(bundle["num_instances"])
    N = int(bundle["scale_n"])
    dist = str(bundle["distribution"])
    seeds = bundle["seeds"].tolist()
    old_ms = bundle["makespans"].numpy().astype(np.float64)
    coords = bundle["coords"].numpy()
    todo_n = min(G, max_instances) if max_instances else G

    done: Dict[int, Dict[str, Any]] = torch.load(cache_path, weights_only=False) if os.path.exists(cache_path) else {}
    pending = [g for g in range(todo_n) if g not in done]
    print(f"  N={N}: {todo_n} instances ({len(done)} cached, {len(pending)} to solve), "
          f"{iters} iters x {restarts} restarts, {workers} workers")

    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=max(1, workers), initializer=_worker_init, maxtasksperchild=50) as pool:
        for c0 in range(0, len(pending), chunk):
            part = pending[c0 : c0 + chunk]
            tasks = [(g, N, int(seeds[g]), dist, iters, restarts, float(old_ms[g]), coords[g]) for g in part]
            for r in pool.imap_unordered(relabel_instance_worker, tasks):
                done[int(r["idx"])] = r
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            torch.save(done, cache_path + ".tmp")
            os.replace(cache_path + ".tmp", cache_path)
            n_done = len([g for g in range(todo_n) if g in done])
            rate = (time.perf_counter() - t0) / max(1, c0 + len(part))
            eta_min = rate * (len(pending) - c0 - len(part)) / 60.0
            print(f"    {n_done}/{todo_n} done | {rate:.1f} s/instance | ETA {eta_min:.1f} min", flush=True)

    improved = 0
    for g in range(todo_n):
        r = done[g]
        if not r["improved"]:
            continue
        improved += 1
        bundle["y_0"][g] = torch.from_numpy(r["y_0"])
        bundle["makespans"][g] = float(r["makespan_min"])
        bundle["sorties"][g] = int(r["sorties"])
        bundle["actual_iters"][g] = int(iters)
        bundle["alns_latency_ms"][g] = float(r["latency_ms"])
        bundle["max_single_sortie_wh"][g] = float(r["max_wh"])
        bundle["truck_tours"][g] = r["truck_tour"]
        bundle["drone_sorties"][g] = r["drone_sorties"]

    new_ms = bundle["makespans"].numpy().astype(np.float64)[:todo_n]
    gain = old_ms[:todo_n] - new_ms
    bundle["relabel"] = {"iterations": iters, "restarts": restarts, "instances": todo_n, "improved": improved}
    return {
        "scale_n": N, "instances": todo_n, "improved": improved,
        "improved_pct": 100.0 * improved / max(1, todo_n),
        "old_mean_min": float(old_ms[:todo_n].mean()), "new_mean_min": float(new_ms.mean()),
        "mean_gain_min": float(gain.mean()), "max_gain_min": float(gain.max()) if todo_n else 0.0,
        "mean_gain_pct": float(np.mean(100.0 * gain / old_ms[:todo_n])),
    }


def main() -> None:
    import torch
    from src.mdvrp_simulator import verify_bundle_integrity
    from src.bb2_pipeline import resolve_data_root

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", default=os.path.join(EXP_DIR, "data", "mdvrp_v3"))
    ap.add_argument("--out_dir", default=os.path.join(EXP_DIR, "data", "mdvrp_v3_hq"))
    ap.add_argument("--split", default="train")
    ap.add_argument("--scales", default="50,75,100")
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--restarts", type=int, default=3)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--max_instances", type=int, default=0, help="relabel only the first K per size (0 = all)")
    args = ap.parse_args()

    src_root = resolve_data_root(args.data_dir)
    out_root = os.path.abspath(args.out_dir)
    if os.path.abspath(src_root) == out_root:
        raise SystemExit("--out_dir must differ from the source dataset")
    scales = [int(x) for x in args.scales.split(",") if x.strip()]
    targets = {os.path.join(args.split, f"scale_n{n}_{args.split}.pt"): n for n in scales}
    for rel in targets:
        if not os.path.exists(os.path.join(src_root, rel)):
            raise SystemExit(f"Missing {os.path.join(src_root, rel)}")

    print(f"[+] Source {src_root} -> {out_root}")
    _mirror_dataset(src_root, out_root, skip=set(targets))

    t_wall = time.perf_counter()
    stats: List[Dict[str, Any]] = []
    for rel, n in targets.items():
        dst = os.path.join(out_root, rel)
        if os.path.exists(dst):
            print(f"  N={n}: {dst} already exists, skipping")
            continue
        bundle = torch.load(os.path.join(src_root, rel), map_location="cpu", weights_only=False)
        cache = os.path.join(out_root, "_relabel_partial", f"{args.split}_n{n}.pt")
        st = relabel_bundle(bundle, args.iters, args.restarts, args.workers, cache, args.max_instances)
        if args.max_instances:
            # keep only the relabelled prefix so every label in the file has the new budget
            k = st["instances"]
            for key, val in list(bundle.items()):
                if hasattr(val, "shape") and len(getattr(val, "shape", ())) > 0 and val.shape[0] == bundle["num_instances"]:
                    bundle[key] = val[:k]
                elif isinstance(val, list) and len(val) == bundle["num_instances"]:
                    bundle[key] = val[:k]
            if "checkpoint_curves" in bundle:
                bundle.pop("checkpoint_curves")
            bundle["num_instances"] = k
        print(f"  N={n}: verifying {bundle['num_instances']} schedules with the simulator...")
        verify_bundle_integrity(bundle)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        torch.save(bundle, dst + ".tmp")
        os.replace(dst + ".tmp", dst)
        stats.append(st)
        print(f"  N={n}: improved {st['improved']}/{st['instances']} ({st['improved_pct']:.1f}%), "
              f"mean {st['old_mean_min']:.2f} -> {st['new_mean_min']:.2f} min ({st['mean_gain_pct']:.2f}%)")

    manifest = {"source": src_root, "split": args.split, "iters": args.iters, "restarts": args.restarts,
                "wall_min": (time.perf_counter() - t_wall) / 60.0, "by_scale": stats}
    with open(os.path.join(out_root, "relabel_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    shutil.rmtree(os.path.join(out_root, "_relabel_partial"), ignore_errors=True)
    print(f"[+] Done in {manifest['wall_min']:.1f} min. Train on it with:\n"
          f"    python scripts/train_multiscale.py --data_dir {out_root} --epochs 50 --fresh")


if __name__ == "__main__":
    main()
