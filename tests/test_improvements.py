"""Tests for adaptive guidance, dataset relabelling and the multi-seed comparison driver."""

import os
import subprocess
import sys

import numpy as np
import torch

EXP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

from src.mdvrp_simulator import (  # noqa: E402
    AirtightMultiDroneScheduler,
    generate_movrp_instance,
    generate_split_resumable,
    verify_bundle_integrity,
)
from src.edge_cloud_dataset import build_directed_edge_pairs  # noqa: E402
from src.bb2_pipeline import (  # noqa: E402
    _current_removal_costs,
    decode_kl_guided,
    kl_uncertainty_removal,
    run_argus_guided_alns,
)


def _toy_problem(n=14, seed=123):
    inst = generate_movrp_instance(num_nodes=n, seed=seed)
    u, v, _ = build_directed_edge_pairs(n)
    rng = np.random.default_rng(0)
    mu = rng.normal(size=(len(u), 8)).astype(np.float32)
    ls = rng.normal(scale=0.3, size=(len(u), 8)).astype(np.float32)
    init = decode_kl_guided(inst, u, v, mu, ls, AirtightMultiDroneScheduler(num_drones=3), apply_2opt=True)
    return inst, u, v, mu, ls, init


def _fields(n):
    rng = np.random.default_rng(1)
    return rng.random((n, n)), rng.random((n, n)), rng.random((n, n))


def test_prior_weight_one_reproduces_static_operator():
    inst, _, _, _, _, init = _toy_problem()
    tour = [int(x) for x in init["truck_tour"]]
    sorties = [{"cust_id": s.cust_id, "launch_id": s.launch_id, "rend_id": s.rend_id} for s in init["drone_sorties"]]
    p_tr, p_dr, sig = _fields(inst.num_nodes)
    a = kl_uncertainty_removal(inst, tour, sorties, 4, np.random.default_rng(7), p_tr, p_dr, sig)
    b = kl_uncertainty_removal(inst, tour, sorties, 4, np.random.default_rng(7), p_tr, p_dr, sig, prior_weight=1.0)
    assert a == b


def test_prior_weight_zero_follows_current_removal_cost():
    inst, _, _, _, _, init = _toy_problem()
    tour = [int(x) for x in init["truck_tour"]]
    sorties = [{"cust_id": s.cust_id, "launch_id": s.launch_id, "rend_id": s.rend_id} for s in init["drone_sorties"]]
    p_tr, p_dr, sig = _fields(inst.num_nodes)
    cost = _current_removal_costs(inst, tour, sorties)
    top = max(cost, key=cost.get)
    # power_p -> large makes the operator pick the highest-ranked customer first
    _, _, removed = kl_uncertainty_removal(inst, tour, sorties, 1, np.random.default_rng(3), p_tr, p_dr, sig,
                                           power_p=60.0, prior_weight=0.0)
    assert top in removed


def test_adaptive_guided_alns_stays_feasible_and_monotone():
    inst, u, v, mu, ls, init = _toy_problem()
    snaps = run_argus_guided_alns(inst, init, u, v, mu, ls, checkpoint_iterations=(0, 10, 20), seed=5, guidance_tau=10.0)
    ms = [snaps[i]["makespan_min"] for i in (0, 10, 20)]
    assert all(snaps[i]["is_feasible"] for i in (0, 10, 20))
    assert ms[0] >= ms[1] >= ms[2]


def test_relabel_never_worsens_labels_and_passes_integrity(tmp_path):
    from scripts.relabel_dataset import relabel_bundle

    out = str(tmp_path / "mini")
    generate_split_resumable("train", 12, 3, 81000, "uniform", (5,), out, num_workers=1, shard_size=3)
    path = os.path.join(out, "train", "scale_n12_train.pt")
    bundle = torch.load(path, weights_only=False)
    old = bundle["makespans"].clone()
    stats = relabel_bundle(bundle, iters=40, restarts=1, workers=1, cache_path=str(tmp_path / "cache.pt"))
    assert stats["instances"] == 3
    assert torch.all(bundle["makespans"] <= old + 1e-6)
    verify_bundle_integrity(bundle)


def test_new_experiment_scripts_have_working_cli():
    for script in ("run_multiseed_ablations.py", "eval_adaptive_guidance.py", "relabel_dataset.py"):
        r = subprocess.run([sys.executable, os.path.join(EXP_DIR, "scripts", script), "--help"],
                           capture_output=True, text=True, cwd=EXP_DIR, timeout=120)
        assert r.returncode == 0, r.stderr


def _synthetic_multiseed_raw(seeds, n_graphs=30, rng_seed=0):
    from scripts.run_multiseed_ablations import VARIANTS

    rng = np.random.default_rng(rng_seed)
    raw = {}
    for s in seeds:
        raw[s] = {}
        for k, (v, _) in enumerate(VARIANTS):
            splits = {}
            for sp in ("test_unseen", "test_ood_clustered"):
                splits[sp] = {}
                for sc in ("32", "50"):
                    base = 80.0 + rng.normal(scale=0.2, size=n_graphs)
                    ms = base + (0.0 if k == 0 else 1.0 + 0.3 * k)  # reference is best by construction
                    splits[sp][sc] = {"per_graph_makespans": ms.tolist(), "makespan_mean_min": float(ms.mean()),
                                      "gap_vs_alns_pct": 20.0 + k, "anchor_kl_truck_auroc": 0.95,
                                      "anchor_kl_truck_prauc": 0.25 + 0.02 * k}
            raw[s][v] = {"splits": splits, "train_sec": 100.0 * (k + 1), "params": 1000 + k}
    return raw


def test_multiseed_summary_aggregates_seeds_and_paired_tests():
    from scripts.run_multiseed_ablations import VARIANTS, summarize

    seeds = [42, 43, 44]
    raw = _synthetic_multiseed_raw(seeds)
    out = summarize(raw, seeds, VARIANTS, verbose=False)
    cell = out["test_unseen"]["32"]
    assert set(cell["by_variant"]) == {v for v, _ in VARIANTS}
    assert len(cell["by_variant"]["Edge_GAT_GNN"]["makespan_mean_min"]["per_seed"]) == 3
    vr = cell["vs_reference"]["Edge_MLP_NoAttn"]
    assert vr["seeds_reference_better"] == 3
    assert vr["pooled_seed_mean"]["mean_diff_min"] < 0
    assert vr["pooled_seed_mean"]["wilcoxon_p"] < 1e-3
    assert "ARGUS_Global_Matched" not in cell["vs_reference"]


def test_multiseed_merge_combines_disjoint_seed_files(tmp_path):
    import json
    import pytest
    from scripts.run_multiseed_ablations import VARIANTS, merge_runs

    names = ",".join(v for v, _ in VARIANTS)
    raw = _synthetic_multiseed_raw([42, 43, 44, 45])
    for name, seeds in (("a.json", [42, 43]), ("b.json", [44, 45])):
        payload = {"config": {"variants": names, "seeds": seeds}, "summary": {},
                   "per_seed_raw": {str(s): raw[s] for s in seeds}}
        (tmp_path / name).write_text(json.dumps(payload))

    out = tmp_path / "merged.json"
    merge_runs([str(tmp_path / "a.json"), str(tmp_path / "b.json")], str(out))
    merged = json.loads(out.read_text())
    assert merged["config"]["seeds"] == [42, 43, 44, 45]
    cell = merged["summary"]["test_unseen"]["50"]
    assert len(cell["by_variant"]["Edge_GAT_GNN"]["makespan_mean_min"]["per_seed"]) == 4
    assert cell["vs_reference"]["Edge_MLP_NoAttn"]["seeds_reference_better"] == 4

    with pytest.raises(SystemExit):
        merge_runs([str(tmp_path / "a.json"), str(tmp_path / "a.json")], str(tmp_path / "dup.json"))
