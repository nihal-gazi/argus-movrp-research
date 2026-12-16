"""
Builds the 100% self-contained Google Colab Notebook (`colab_dataset_generator.ipynb`)
directly from `src/elsevier_dataset_gen.py` so Colab and local generation share one
verified single source of truth with zero code duplication.
"""

import json
import os
from typing import Any, Dict, List


def make_cell(cell_type: str, source: str) -> Dict[str, Any]:
    lines = [line + "\n" for line in source.splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    if cell_type == "code":
        return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": lines}
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def build_colab_notebook(out_ipynb_path: str) -> str:
    exp_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    core_src_path = os.path.join(exp_dir, "src", "elsevier_dataset_gen.py")
    with open(core_src_path, "r", encoding="utf-8") as f:
        core_module_code = f.read()

    cells: List[Dict[str, Any]] = []

    c_intro = """# High-Core Causal MOVRP Dataset Generator (Springer / Elsevier ARGUS Benchmark)

**100% standalone, resume-safe, auto-scaling multi-core dataset builder.**  
Zero external repositories or `pip install` steps required.

### What this notebook produces
1. **Clean Unified Causal Physics (`K = 3` drones)**:
   - 3D aerodynamic cruise & climb power curves (`160 Wh` battery limit **including mid-air hover burn** during delayed rendezvous).
   - Road circuity factor `kappa = 1.25`, `60s` curbside truck service, `10s/30s/15s` launch/service/recovery overheads, and strict FIFO concurrency.
   - Ropke-Pisinger `TrueALNSSolver` (`Random`, `WorstCost`, `Shaw` destroy × `Greedy`, `Regret-2` repair + sortie-safe `2-Opt`).
2. **Resource Auto-Detection (Runs optimally on ANY Colab CPU VM)**:
   - Detects Linux cgroup v1/v2 CPU quotas, thread affinity, and available RAM automatically.
   - Workers stay torch-free (`~50 MB` RAM each) and pin BLAS to 1 thread so multi-core scaling stays fast with zero OOMs.
3. **Disconnect-Proof Google Drive Sharding & Pre-Flight ETA**:
   - Prints a calibrated full-run ETA (`~4s` calibration) before starting, and writes atomic shards every `25–100` graphs directly to Google Drive.
"""
    cells.append(make_cell("markdown", c_intro))

    c_drive = """#@title 1. Mount Google Drive & Set Output Directory
import os

OUTPUT_SUBDIR = "MOVRP_Elsevier_Dataset_v3" #@param {type:"string"}

try:
    from google.colab import drive  # type: ignore
    drive.mount("/content/drive", force_remount=False)
    BASE_OUT_DIR = os.path.join("/content/drive/MyDrive", OUTPUT_SUBDIR)
    IS_COLAB = True
    print(f"[+] Google Drive mounted -> {BASE_OUT_DIR}")
except ImportError:
    BASE_OUT_DIR = os.path.abspath(os.path.join(".", OUTPUT_SUBDIR))
    IS_COLAB = False
    print(f"[+] Running outside Colab -> local output directory: {BASE_OUT_DIR}")

os.makedirs(BASE_OUT_DIR, exist_ok=True)
"""
    cells.append(make_cell("code", c_drive))

    c_cfg = """#@title 2. Dataset Preset & Compute Configuration Form
PRESET = "ELSEVIER_10K_STANDARD" #@param ["SMOKE_TEST_MINI", "ELSEVIER_6K_FAST", "ELSEVIER_10K_STANDARD", "ELSEVIER_15K_MAX"]
INCLUDE_OOD_CLUSTERED_TEST = True #@param {type:"boolean"}
CLEANUP_SHARDS_AFTER_MERGE = False #@param {type:"boolean"}
WORKER_OVERRIDE = 0 #@param {type:"integer"}  # 0 = Auto-detect optimal cgroup + RAM-safe workers
"""
    cells.append(make_cell("code", c_cfg))

    c_write_core = f"""#@title 3. Materialize Self-Contained Core Module (`movrp_gen_core.py`)
import os
import sys

CORE_SOURCE = {repr(core_module_code)}

CORE_PATH = os.path.abspath("movrp_gen_core.py")
with open(CORE_PATH, "w", encoding="utf-8") as _f:
    _f.write(CORE_SOURCE)

core_dir = os.path.dirname(CORE_PATH)
if core_dir not in sys.path:
    sys.path.insert(0, core_dir)

import movrp_gen_core as core

PLAN = core.PRESET_PLANS[PRESET]
if PRESET == "SMOKE_TEST_MINI" and not BASE_OUT_DIR.endswith("_SMOKE"):
    BASE_OUT_DIR = BASE_OUT_DIR + "_SMOKE"
    os.makedirs(BASE_OUT_DIR, exist_ok=True)

print(f"[+] Wrote & imported standalone core module: {{CORE_PATH}}")
print(f"[*] Selected Preset: {{PRESET}} -> {{BASE_OUT_DIR}}")
print(f"    Train / Val / Test: {{sum(PLAN['train_counts'].values()):,}} / {{sum(PLAN['val_counts'].values()):,}} / {{sum(PLAN['test_counts'].values()):,}}")
if INCLUDE_OOD_CLUSTERED_TEST:
    print(f"    OOD Clustered Test: {{sum(PLAN['ood_clustered_counts'].values()):,}}")
"""
    cells.append(make_cell("code", c_write_core))

    c_probe = """#@title 4. Auto-Detect Compute Resources & Run Multi-Core Spawn Self-Test
hw = core.detect_compute_resources(mem_per_worker_gb=0.14, reserve_ram_gb=1.25, headroom_threads=0 if IS_COLAB else 2)
NUM_WORKERS = int(WORKER_OVERRIDE) if int(WORKER_OVERRIDE) > 0 else int(hw["recommended_workers"])

print("=== Runtime Hardware Auto-Detection ===")
for k, v in hw.items():
    print(f"  {k:<22s}: {v}")
print(f"  ACTIVE_POOL_WORKERS   : {NUM_WORKERS}")
if hw["gpu_available"]:
    print("\\n[!] NOTE: A GPU runtime is attached, but ALNS dataset generation is CPU-only.")
    print("    You can safely switch to a High-RAM CPU runtime to save GPU compute units!")

n_probed = core.run_worker_spawn_probe(NUM_WORKERS)
print(f"[+] Spawn Pool Self-Test PASSED ({n_probed} parallel workers verified).")
"""
    cells.append(make_cell("code", c_probe))

    c_run = """#@title 5. Pre-Flight ETA Calibration & Multi-Scale Resumable Generation
manifest = core.run_dataset_generation_pipeline(
    preset=PRESET,
    out_dir=BASE_OUT_DIR,
    include_ood=INCLUDE_OOD_CLUSTERED_TEST,
    cleanup_shards=CLEANUP_SHARDS_AFTER_MERGE,
    worker_override=NUM_WORKERS,
    hw_info=hw,
)
"""
    cells.append(make_cell("code", c_run))

    c_verify = """#@title 6. Re-Verify Output Schema & Zero Seed Leakage
total_graphs = core.audit_dataset_manifest(BASE_OUT_DIR)
assert total_graphs > 0
"""
    cells.append(make_cell("code", c_verify))

    nb = {
        "cells": cells,
        "metadata": {
            "accelerator": "CPU",
            "colab": {"name": "colab_dataset_generator.ipynb", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }
    os.makedirs(os.path.dirname(out_ipynb_path), exist_ok=True)
    with open(out_ipynb_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    return out_ipynb_path


if __name__ == "__main__":
    exp_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    out_nb = os.path.join(exp_dir, "colab_dataset_generator.ipynb")
    path = build_colab_notebook(out_nb)
    print(f"Generated Colab notebook -> {path}")
