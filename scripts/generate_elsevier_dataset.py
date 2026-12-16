"""
Local High-Throughput Resumable Dataset Generator for MOVRP (Exp 29 / Elsevier).

Designed for multi-core local laptops/desktops (e.g. Ryzen 7 5825U 8C/16T, 16 GB RAM):
  - Workers stay torch-free (~50 MB RAM each, zero heavy DLL startup).
  - Auto-detects CPU threads and free physical RAM, leaving 2 threads for OS responsiveness.
  - Saves atomic shards every 25-100 graphs; Ctrl+C pauses cleanly and re-running resumes
    from the exact last completed shard.
"""

import argparse
import multiprocessing as mp
import os
import sys

EXP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

from src.elsevier_dataset_gen import (
    PRESET_PLANS,
    detect_compute_resources,
    run_worker_spawn_probe,
    run_dataset_generation_pipeline,
)


def parse_args() -> argparse.Namespace:
    default_out = os.path.join(EXP_DIR, "data", "elsevier_v3")
    parser = argparse.ArgumentParser(
        description="Local Multi-Core Resumable ALNS Dataset Generator for MOVRP"
    )
    parser.add_argument(
        "--preset",
        type=str,
        default="ELSEVIER_10K_STANDARD",
        choices=list(PRESET_PLANS.keys()),
        help="Dataset size preset (default: ELSEVIER_10K_STANDARD)",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default=default_out,
        help=f"Output dataset directory (default: {default_out})",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Worker processes (0 = auto-detect safe core & RAM limit)",
    )
    parser.add_argument(
        "--no_ood",
        action="store_true",
        help="Skip optional Clustered OOD unseen test split",
    )
    parser.add_argument(
        "--cleanup_shards",
        action="store_true",
        help="Delete temporary _shards after each split is merged & verified",
    )
    parser.add_argument(
        "--eta_only",
        action="store_true",
        help="Run quick CPU calibration (~4s) to print exact ETA on this laptop and exit",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = os.path.abspath(args.out_dir)
    if args.preset == "SMOKE_TEST_MINI" and not out_dir.endswith("_SMOKE"):
        out_dir = out_dir + "_SMOKE"

    hw = detect_compute_resources(mem_per_worker_gb=0.14, reserve_ram_gb=1.25, headroom_threads=2)
    workers = int(args.workers) if int(args.workers) > 0 else int(hw["recommended_workers"])
    plan = PRESET_PLANS[args.preset]

    print("=" * 78)
    print("  LOCAL MOVRP MULTI-CORE DATASET GENERATOR (Unified Causal Physics)")
    print("=" * 78)
    print(f"  Preset            : {args.preset}")
    print(f"  Output Directory  : {out_dir}")
    print(f"  Train / Val / Test: {sum(plan['train_counts'].values()):,} / {sum(plan['val_counts'].values()):,} / {sum(plan['test_counts'].values()):,}")
    if not args.no_ood and plan.get("ood_clustered_counts"):
        print(f"  OOD Clustered Test: {sum(plan['ood_clustered_counts'].values()):,}")
    print(f"  CPU / Affinity    : {hw['logical_cpus']} logical / {hw['effective_cores']} usable")
    print(f"  System RAM        : {hw['avail_ram_gb']:.2f} GB free / {hw['total_ram_gb']:.2f} GB total")
    print(f"  Active Workers    : {workers} (torch-free ~50 MB/worker)")
    print("=" * 78, flush=True)

    n_probed = run_worker_spawn_probe(workers)
    print(f"[+] Spawn pool health check passed ({n_probed} workers ready).", flush=True)

    try:
        run_dataset_generation_pipeline(
            preset=args.preset,
            out_dir=out_dir,
            include_ood=not args.no_ood,
            cleanup_shards=args.cleanup_shards,
            worker_override=workers,
            eta_only=args.eta_only,
            hw_info=hw,
        )
    except KeyboardInterrupt:
        print("\n[!] Paused safely by user (Ctrl+C).")
        print("    All completed shards & splits are intact on disk.")
        print(f"    Re-run the exact same command to resume `{args.preset}` from where it stopped.")
        sys.exit(130)


if __name__ == "__main__":
    mp.freeze_support()
    main()
