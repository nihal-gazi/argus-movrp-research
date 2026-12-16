"""End-to-end verification tests for local CLI & standalone Colab dataset generators."""

import json
import os
import subprocess
import sys
import numpy as np
import torch

EXP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

from src.edge_cloud_dataset import EdgeCloudMOVRPDataset, LABEL_TRUCK, LABEL_DRONE, LABEL_INCORRECT
from src import elsevier_dataset_gen as core


def test_colab_notebook_end_to_end_smoke_and_argus_compat(tmp_path):
    nb_path = os.path.join(EXP_DIR, "colab_dataset_generator.ipynb")
    assert os.path.exists(nb_path)
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 6

    old_cwd = os.getcwd()
    env = {"__name__": "__main__"}
    try:
        os.chdir(str(tmp_path))
        for idx, cell in enumerate(code_cells):
            src = "".join(cell["source"])
            if idx == 1:
                src = src.replace('PRESET = "ELSEVIER_10K_STANDARD"', 'PRESET = "SMOKE_TEST_MINI"')
                src = src.replace("WORKER_OVERRIDE = 0", "WORKER_OVERRIDE = 2")
            exec(compile(src, f"<colab_cell_{idx}>", "exec"), env)

        out_dir = env["BASE_OUT_DIR"]
        assert out_dir.endswith("_SMOKE")
        man_path = os.path.join(out_dir, "dataset_manifest.json")
        assert os.path.exists(man_path)

        with open(man_path, "r", encoding="utf-8") as f:
            man = json.load(f)
        assert man["preset"] == "SMOKE_TEST_MINI"
        assert set(man["splits"].keys()) == {"test_unseen", "val", "train", "test_ood_clustered"}
        assert "preflight_eta" in man and man["preflight_eta"]["est_wall_sec"] > 0.0
        assert man["preflight_eta"]["total_remaining_graphs"] == 44

        n32_test_pt = man["splits"]["test_unseen"]["32"]["file_path"]
        raw = torch.load(n32_test_pt, map_location="cpu", weights_only=False)
        assert set(raw["checkpoint_curves"].keys()) == {0, 10, 20}
        assert float(raw["alns_latency_ms"].mean()) > 0.0

        for split_name, n_val in [("train", 12), ("train", 32), ("test_unseen", 100), ("test_ood_clustered", 32)]:
            pt_file = man["splits"][split_name][str(n_val)]["file_path"]
            ds = EdgeCloudMOVRPDataset(pt_file)
            M = n_val * (n_val - 1)
            assert ds.features.shape[1:] == (M, 26)
            lbl0 = ds.labels[0]
            assert int((lbl0 == LABEL_TRUCK).sum()) >= 1
            assert int((lbl0 == LABEL_INCORRECT).sum()) > 0
            assert int((lbl0 == LABEL_TRUCK).sum() + (lbl0 == LABEL_DRONE).sum() + (lbl0 == LABEL_INCORRECT).sum()) == M
    finally:
        os.chdir(old_cwd)


def test_local_cli_eta_only_and_torch_free_workers(tmp_path):
    # 1. Verify spawned ALNS workers never import torch (keeps per-worker RAM tiny on 16GB laptops)
    check_code = (
        f"import sys; sys.path.insert(0, {EXP_DIR!r}); "
        "from src.elsevier_dataset_gen import solve_instance_worker; "
        "res = solve_instance_worker((0, 12, 12345, 'uniform', 3, (10,))); "
        "assert res['makespan_min'] > 0; "
        "assert 'torch' not in sys.modules, 'Worker imported torch unexpectedly!'; "
        "print('TORCH_FREE_OK')"
    )
    out = subprocess.run([sys.executable, "-c", check_code], capture_output=True, text=True, check=True)
    assert "TORCH_FREE_OK" in out.stdout

    # 2. Verify local Ryzen CLI script runs cleanly in --eta_only and full smoke modes
    cli_path = os.path.join(EXP_DIR, "scripts", "generate_elsevier_dataset.py")
    eta_run = subprocess.run(
        [sys.executable, cli_path, "--preset", "SMOKE_TEST_MINI", "--out_dir", str(tmp_path / "cli_out"), "--workers", "2", "--eta_only"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "PRE-FLIGHT FULL SCRIPT ETA PREDICTION" in eta_run.stdout

    full_run = subprocess.run(
        [sys.executable, cli_path, "--preset", "SMOKE_TEST_MINI", "--out_dir", str(tmp_path / "cli_out"), "--workers", "2"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ZERO seed leakage across 44 verified graphs" in full_run.stdout


def test_shard_resume_and_iteration_isolation(tmp_path):
    core_dir = str(tmp_path)
    hw = core.detect_compute_resources(mem_per_worker_gb=0.14, reserve_ram_gb=1.25)
    assert hw["effective_cores"] >= 1
    assert 1 <= hw["recommended_workers"] <= hw["effective_cores"]

    shard_dir = os.path.join(core_dir, "_shards", "train_n12")
    recs = [core.solve_instance_worker((i, 12, 77700 + i, "uniform", 3, (15,))) for i in range(2)]
    core.atomic_torch_save(recs, os.path.join(shard_dir, "shard_00002_test.pt"))

    st = core.generate_split_resumable(
        split_name="train",
        scale_n=12,
        num_instances=4,
        seed_offset=77700,
        distribution="uniform",
        checkpoints=(15,),
        out_dir=core_dir,
        num_workers=2,
        shard_size=2,
    )
    merged = torch.load(st["file_path"], map_location="cpu", weights_only=False)
    assert np.isclose(float(merged["alns_latency_ms"][0]), recs[0]["latency_ms"], atol=1e-4)
    assert merged["num_instances"] == 4

    st2 = core.generate_split_resumable(
        split_name="train",
        scale_n=12,
        num_instances=4,
        seed_offset=77700,
        distribution="uniform",
        checkpoints=(25,),
        out_dir=core_dir,
        num_workers=2,
        shard_size=2,
    )
    merged2 = torch.load(st2["file_path"], map_location="cpu", weights_only=False)
    assert int(merged2["alns_iterations"]) == 25
    assert torch.all(merged2["actual_iters"] == 25)
