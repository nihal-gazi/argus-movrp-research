"""
Multi-seed version of the controlled five-model comparison (paper Table VI).

The published comparison trains each model once (seed 42). This script trains every model with
several seeds on the same N = 32, 50 splits, decodes all of them with ARGUS-BB2, and reports
  * mean and standard deviation across seeds of every metric,
  * per-seed paired Wilcoxon tests of ARGUS-Global against each alternative, and
  * a pooled test on per-instance makespans averaged over seeds (instances are the unit).

Seed 42 reuses the existing checkpoints in checkpoints/ when they are present, so the published
run is one of the seeds. New checkpoints go to checkpoints/multiseed/ (git-ignored).

Output: results/ablations_multiseed.json (results/ablations_and_significance.json is untouched).

    python scripts/run_multiseed_ablations.py --data_dir data/mdvrp_v3 --seeds 42,43,44,45,46
"""

import os
import sys
import json
import time
import argparse
from typing import Any, Dict, List, Tuple

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
import torch

EXP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

from src.bb2_pipeline import resolve_data_root
from scripts.run_ablations_and_significance import (
    _load_ablation_splits,
    _paired_stats,
    train_and_eval_ablation_variant,
)

VARIANTS = [
    ("ARGUS_Global_Matched", "global"),
    ("ARGUS_Sparse_CERN", "sparse"),
    ("BCE_Transformer_Global", "bce"),
    ("Edge_GAT_GNN", "gat"),
    ("Edge_MLP_NoAttn", "mlp"),
]
REFERENCE = "ARGUS_Global_Matched"
METRICS = ("makespan_mean_min", "gap_vs_alns_pct", "anchor_kl_truck_auroc", "anchor_kl_truck_prauc",
           "anchor_kl_drone_auroc", "anchor_kl_drone_prauc")


def _ckpt_path(ckpt_dir: str, vname: str, seed: int, smoke: bool) -> str:
    suffix = "_smoke" if smoke else ""
    legacy = os.path.join(ckpt_dir, f"ablation_{vname.lower()}{suffix}.pt")
    if seed == 42 and os.path.exists(legacy):
        return legacy  # the published single-seed run
    return os.path.join(ckpt_dir, "multiseed", f"ablation_{vname.lower()}_s{seed}{suffix}.pt")


def summarize(raw: Dict[int, Dict[str, Any]], seeds: List[int], variants: List[Tuple[str, str]],
              verbose: bool = True) -> Dict[str, Any]:
    """Aggregates per-seed results: mean/std per metric, per-seed and pooled paired tests vs ARGUS-Global."""
    summary: Dict[str, Any] = {}
    for sp in ("test_unseen", "test_ood_clustered"):
        summary[sp] = {}
        for sc in ("32", "50"):
            cell: Dict[str, Any] = {"by_variant": {}, "vs_reference": {}}
            per_graph = {
                v: np.stack([np.asarray(raw[s][v]["splits"][sp][sc]["per_graph_makespans"]) for s in seeds])
                for v, _ in variants
            }  # (n_seeds, n_graphs)
            for v, _ in variants:
                stats = {}
                for m in METRICS:
                    vals = [raw[s][v]["splits"][sp][sc].get(m) for s in seeds]
                    vals = [float(x) for x in vals if x is not None]
                    if vals:
                        stats[m] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                                    "per_seed": vals}
                stats["train_sec_mean"] = float(np.mean([raw[s][v]["train_sec"] for s in seeds]))
                stats["params"] = int(raw[seeds[0]][v]["params"])
                cell["by_variant"][v] = stats
            ref = per_graph[REFERENCE]
            for v, _ in variants:
                if v == REFERENCE:
                    continue
                per_seed = [_paired_stats(ref[i], per_graph[v][i]) for i in range(len(seeds))]
                cell["vs_reference"][v] = {
                    "pooled_seed_mean": _paired_stats(ref.mean(axis=0), per_graph[v].mean(axis=0)),
                    "per_seed": per_seed,
                    "seeds_reference_better": int(sum(p["mean_diff_min"] < 0 for p in per_seed)),
                    "seeds_significant_p05": int(sum(p["mean_diff_min"] < 0 and p["wilcoxon_p"] < 0.05 for p in per_seed)),
                    "max_p": float(max(p["wilcoxon_p"] for p in per_seed)),
                }
            summary[sp][sc] = cell

            if not verbose:
                continue
            print(f"\n--- {sp} N={sc} ({len(seeds)} seeds) ---")
            for v, _ in variants:
                ms = cell["by_variant"][v]["makespan_mean_min"]
                pr = cell["by_variant"][v].get("anchor_kl_truck_prauc", {"mean": float("nan"), "std": 0.0})
                extra = ""
                if v in cell["vs_reference"]:
                    vr = cell["vs_reference"][v]
                    pooled = vr["pooled_seed_mean"]
                    extra = (f" | Global-{v}: {pooled['mean_diff_min']:+.2f} min, win {pooled['win_pct']:.1f}%, "
                             f"p={pooled['wilcoxon_p']:.1e}; Global better in {vr['seeds_reference_better']}/{len(seeds)} seeds")
                print(f"  {v:<24} BB2@0 {ms['mean']:.2f} ± {ms['std']:.2f} min | TrPR {pr['mean']:.3f} ± {pr['std']:.3f}{extra}")

    return summary


def merge_runs(paths: List[str], out: str) -> None:
    """Combine per-seed results from several runs (e.g. seeds split across two machines) and re-summarize."""
    raw: Dict[int, Dict[str, Any]] = {}
    variant_names: List[str] = []
    configs = []
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        configs.append({"file": os.path.basename(path), **payload["config"]})
        for v in payload["config"]["variants"].split(","):
            if v not in variant_names:
                variant_names.append(v)
        for seed_s, per_variant in payload["per_seed_raw"].items():
            seed = int(seed_s)
            if seed in raw:
                raise SystemExit(f"seed {seed} appears in more than one file; seeds must be disjoint")
            raw[seed] = per_variant
    seeds = sorted(raw)
    variants = [(v, k) for v, k in VARIANTS if v in variant_names]
    missing = [(s, v) for s in seeds for v, _ in variants if v not in raw[s]]
    if missing:
        raise SystemExit(f"incomplete runs, missing (seed, variant): {missing}")
    summary = summarize(raw, seeds, variants)
    merged = {
        "config": {"merged_from": configs, "seeds": seeds, "variants": ",".join(v for v, _ in variants)},
        "summary": summary,
        "per_seed_raw": {str(s): raw[s] for s in seeds},
    }
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2)
    print(f"[+] Merged seeds {seeds} from {len(paths)} files -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", default=os.path.join(EXP_DIR, "data", "mdvrp_v3"))
    ap.add_argument("--seeds", default="42,43,44,45,46")
    ap.add_argument("--ablation_epochs", type=int, default=25)
    ap.add_argument("--variants", default=",".join(v for v, _ in VARIANTS), help="subset of variant names")
    ap.add_argument("--smoke", action="store_true", help="tiny data and 2 epochs, for testing the script")
    ap.add_argument("--out", default=os.path.join(EXP_DIR, "results", "ablations_multiseed.json"))
    ap.add_argument("--merge", nargs="+", metavar="JSON",
                    help="combine result files from runs on different machines (disjoint seeds) into --out")
    args = ap.parse_args()

    if args.merge:
        merge_runs(args.merge, args.out)
        return

    t_wall = time.perf_counter()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    wanted = set(args.variants.split(","))
    variants = [(v, k) for v, k in VARIANTS if v in wanted]
    if REFERENCE not in wanted:
        raise SystemExit(f"{REFERENCE} must be included: it is the reference for the paired tests")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = resolve_data_root(args.data_dir)
    ckpt_dir = os.path.join(EXP_DIR, "checkpoints")
    os.makedirs(os.path.join(ckpt_dir, "multiseed"), exist_ok=True)
    epochs = 2 if args.smoke else args.ablation_epochs
    _, _, splits = _load_ablation_splits(root, (32, 50), max_tr=20 if args.smoke else None, max_ev=6 if args.smoke else None)

    # raw[seed][variant] = output of train_and_eval_ablation_variant (with per-graph makespans)
    raw: Dict[int, Dict[str, Any]] = {}
    for seed in seeds:
        raw[seed] = {}
        for vname, kind in variants:
            print(f"\n===== seed {seed} | {vname} =====")
            raw[seed][vname] = train_and_eval_ablation_variant(
                vname, kind, splits["train"], splits["val"], splits["test_unseen"], splits["test_ood_clustered"],
                _ckpt_path(ckpt_dir, vname, seed, args.smoke), device, epochs=epochs, lr=1e-3, seed=seed,
            )

    summary = summarize(raw, seeds, variants)

    payload = {
        "config": {**vars(args), "seeds": seeds, "wall_sec": time.perf_counter() - t_wall},
        "summary": summary,
        "per_seed_raw": {str(s): raw[s] for s in seeds},
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[+] Saved -> {args.out}  ({(time.perf_counter() - t_wall) / 60:.1f} min)")


if __name__ == "__main__":
    main()
