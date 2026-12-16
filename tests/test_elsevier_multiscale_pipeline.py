"""Tests for Multi-Scale Elsevier v3 ARGUS-Global pipeline, physics parity, and warm-start ALNS."""

import os
import sys
import subprocess
import numpy as np
import torch

EXP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

from src.edge_cloud_dataset import EdgeCloudMOVRPDataset, build_directed_edge_pairs
from src.elsevier_dataset_gen import (
    AirtightMultiDroneScheduler,
    generate_split_resumable,
    run_dataset_generation_pipeline,
)
from src.elsevier_argus_pipeline import (
    resolve_elsevier_root,
    compute_pooled_feature_stats,
    reconstruct_elsevier_instance,
    decode_dbscan_elsevier,
    decode_kl_guided_elsevier,
    extract_launch_ordered_sorties,
    run_warmstart_alns_trajectory,
    run_argus_guided_alns,
)


def _get_or_make_root(tmp_path) -> str:
    data_dir = os.path.join(EXP_DIR, "data", "elsevier_v3")
    if os.path.exists(os.path.join(data_dir, "train", "scale_n32_train.pt")):
        return resolve_elsevier_root(data_dir)
    # Standalone fallback when repo is freshly cloned without pre-generated data/
    mini_dir = str(tmp_path / "mini_data")
    for n in (12, 20):
        generate_split_resumable("train", n, 4, 80000 + n * 100, "uniform", (10,), mini_dir, num_workers=2, shard_size=2)
    generate_split_resumable("val", 20, 2, 90000, "uniform", (10,), mini_dir, num_workers=2, shard_size=2)
    return mini_dir


def test_pooled_stats_match_exact_concat(tmp_path):
    root = _get_or_make_root(tmp_path)
    max_n = 4
    mean_stream, std_stream = compute_pooled_feature_stats(root, scales=(12, 20), max_per_scale=max_n)

    raw_chunks = []
    for n in (12, 20):
        ds = EdgeCloudMOVRPDataset(os.path.join(root, "train", f"scale_n{n}_train.pt"), indices=np.arange(max_n))
        raw_chunks.append((ds.features * ds.feat_std + ds.feat_mean).reshape(-1, 26).double())
    all_pts = torch.cat(raw_chunks, dim=0)
    mean_exact = all_pts.mean(dim=0).float()
    std_exact = torch.sqrt((all_pts.var(dim=0, unbiased=False)).clamp(min=1e-10)).float()

    assert torch.allclose(mean_stream, mean_exact, atol=1e-4)
    assert torch.allclose(std_stream, std_exact, atol=1e-4)


def test_unified_elsevier_decoders_and_warmstart_alns(tmp_path):
    root = _get_or_make_root(tmp_path)
    raw = torch.load(os.path.join(root, "val", "scale_n20_val.pt"), map_location="cpu", weights_only=False)
    nf = raw["node_f"][0].numpy()
    pf = raw["pair_f"][0].numpy()
    inst = reconstruct_elsevier_instance(nf, pf, idx=0, name_prefix="test")
    u_arr, v_arr, _ = build_directed_edge_pairs(20)
    scheduler = AirtightMultiDroneScheduler(num_drones=3)

    rng = np.random.default_rng(123)
    mu = rng.normal(0.0, 1.0, size=(len(u_arr), 8))
    ls = np.full((len(u_arr), 8), -0.5)
    preds = rng.choice([-1, 0, 1], size=len(u_arr), p=[0.9, 0.05, 0.05])

    sol_db = decode_dbscan_elsevier(inst, u_arr, v_arr, preds, scheduler)
    sol_kl = decode_kl_guided_elsevier(inst, u_arr, v_arr, mu, ls, scheduler, apply_2opt=True)
    assert sol_db["is_feasible"] and sol_db["makespan_min"] > 0.0
    assert sol_kl["is_feasible"] and sol_kl["makespan_min"] > 0.0

    snaps = run_warmstart_alns_trajectory(inst, sol_kl, checkpoint_iterations=(0, 10), seed=42, init_overhead_ms=1.5)
    assert set(snaps.keys()) == {0, 10}
    assert snaps[0]["is_feasible"] and snaps[10]["is_feasible"]
    assert snaps[10]["makespan_min"] <= snaps[0]["makespan_min"] + 1e-6

    snaps_g = run_argus_guided_alns(inst, sol_kl, u_arr, v_arr, mu, ls, checkpoint_iterations=(0, 10), seed=42, init_overhead_ms=1.5)
    assert set(snaps_g.keys()) == {0, 10}
    assert snaps_g[0]["is_feasible"] and snaps_g[10]["is_feasible"]
    assert snaps_g[10]["makespan_min"] <= snaps_g[0]["makespan_min"] + 1e-6


def test_launch_ordered_sorties_preserves_replay_feasibility():
    from types import SimpleNamespace
    s_late = SimpleNamespace(cust_id=4, launch_id=6, rend_id=2, l_idx=1, r_idx=2, t_launch_sec=20.0)
    s_early = SimpleNamespace(cust_id=1, launch_id=6, rend_id=7, l_idx=1, r_idx=3, t_launch_sec=10.0)
    ordered = extract_launch_ordered_sorties([s_late, s_early])
    assert [x["cust_id"] for x in ordered] == [1, 4]


def test_smoke_end_to_end_cli(tmp_path):
    data_dir = str(tmp_path / "smoke_ds_SMOKE")
    run_dataset_generation_pipeline(
        "SMOKE_TEST_MINI", out_dir=data_dir, include_ood=True, cleanup_shards=True, worker_override=2
    )

    script = os.path.join(EXP_DIR, "scripts", "train_elsevier_argus_multiscale.py")
    subprocess.run(
        [sys.executable, script, "--data_dir", data_dir, "--smoke", "--fresh", "--warm_iters", "0,10", "--workers", "2"],
        check=True,
    )
    assert os.path.exists(os.path.join(EXP_DIR, "results", "elsevier_argus_global_summary_smoke.json"))
    assert os.path.exists(os.path.join(EXP_DIR, "results", "elsevier_argus_global_results_smoke.png"))
