# ARGUS-MDVRP: Probabilistic Edge Embeddings for Warm-Starting Truck–Multi-Drone Routing

[![tests](https://github.com/nihal-gazi/argus-movrp-research/actions/workflows/tests.yml/badge.svg)](https://github.com/nihal-gazi/argus-movrp-research/actions/workflows/tests.yml)
[![simulation smoke](https://github.com/nihal-gazi/argus-movrp-research/actions/workflows/simulation-smoke.yml/badge.svg)](https://github.com/nihal-gazi/argus-movrp-research/actions/workflows/simulation-smoke.yml)
[![paper](https://github.com/nihal-gazi/argus-movrp-research/actions/workflows/paper.yml/badge.svg)](https://github.com/nihal-gazi/argus-movrp-research/actions/workflows/paper.yml)

This repository contains the code, pretrained weights, benchmark generator, evaluation logs and Elsevier JNCA-format
manuscript ([`paper/main.pdf`](paper/main.pdf)) for:

> **Probabilistic Edge Embeddings for Warm-Starting Truck–Multi-Drone Routing**
> Nihal Gazi, Ayushman Bhattacharya, Debasree Sarkar, Goutam Saha, Saubhagya Kunti

A truck carries three drones that share one launch and recovery deck. Each instance is turned into a cloud of all
$N(N-1)$ directed edges. A 0.83 M-parameter Transformer (**ARGUS-Global**) embeds every edge as a Gaussian in
$\mathbb{R}^8$ and is trained with an asymmetric KL objective, so that truck and drone edges collect near two
orthogonal anchors. A deterministic decoder (**ARGUS-BB2**) turns the KL scores into a schedule that passes the
physics check, and that schedule warm-starts adaptive large neighborhood search (ALNS).

> **Naming.** The repository is called *MOVRP* for historical reasons. The manuscript uses **MD-VRP**
> (multi-drone VRP), because MOVRP usually means *multi-objective* VRP.

<p align="center">
  <img src="paper/figures/fig1_architecture_pipeline.png" alt="ARGUS-Global + BB2-ALNS pipeline" width="96%"/>
</p>

---

## Contents

1. [Key results](#1-key-results)
2. [Problem model](#2-problem-model)
3. [Method](#3-method)
4. [Repository layout](#4-repository-layout)
5. [Installation](#5-installation)
6. [Usage](#6-usage)
7. [Benchmark (MDVRP-15K)](#7-benchmark-mdvrp-15k)
8. [Testing and CI](#8-testing-and-ci)
9. [Reproducing the paper](#9-reproducing-the-paper)
10. [Known limitations](#10-known-limitations)
11. [Citation](#11-citation)
12. [License](#12-license)

---

## 1. Key results

All results are on 1,050 held-out instances: 850 uniform with N = 12 to 100, and 200 out-of-distribution (OOD) with
four Gaussian clusters at N = 32 and 50. Gaps are relative to **Ref-ALNS@500** (ALNS run for 500 iterations).
Runtimes are per instance and were measured interleaved on the same 8-worker CPU pool.

| Test set (instances) | Truck AUROC (untrained → trained) | BB2@0 (min, gap) | Scratch@200 (min, s) | Plain@200 (min, gap, s) | Plain@200 − Scratch@200 (Δ min, p, win %) | Speedup vs Ref-ALNS@500 |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| Uniform N=12 (150)  | 0.4500 → **0.9578** | 51.34 (+35.3%)  | 39.19 (0.26)  | 39.14 (+0.86%, 0.27)    | −0.05, 0.710, 37.3          | 2.44× |
| Uniform N=20 (150)  | 0.4253 → **0.9550** | 71.09 (+30.2%)  | 56.14 (0.63)  | 55.91 (+1.75%, 0.68)    | −0.22, 0.771, 49.3          | 2.25× |
| Uniform N=32 (200)  | 0.3856 → **0.9518** | 94.74 (+24.1%)  | 78.68 (2.09)  | **76.74** (+0.13%, 2.22)  | **−1.94, 2.8e-6, 66.5**   | 2.37× |
| Uniform N=50 (150)  | 0.3541 → **0.9555** | 126.17 (+22.0%) | 106.69 (11.55)| **104.62** (+1.10%, 11.79)| **−2.07, 2.1e-4, 57.3**   | 2.81× |
| Uniform N=75 (100)  | 0.3277 → **0.9604** | 165.74 (+20.9%) | 141.97 (26.85)| **137.99** (+0.65%, 35.20)| **−3.98, 6.6e-6, 69.0**   | 2.17× |
| Uniform N=100 (100) | 0.3123 → **0.9667** | 203.87 (+20.6%) | 175.88 (59.30)| **169.34** (+0.13%, 61.08)| **−6.54, 3.0e-10, 76.0**  | 2.64× |
| OOD N=32 (100)      | 0.4480 → **0.9365** | 63.45 (+20.7%)  | 53.87 (5.91)  | **53.18** (+0.95%, 6.65)  | **−0.69, 1.4e-2, 61.0**   | 2.29× |
| OOD N=50 (100)      | 0.4183 → **0.9407** | 85.41 (+19.5%)  | 73.61 (18.49) | **72.84** (+1.80%, 16.47) | **−0.77, 1.0e-2, 63.0**   | 2.74× |

**Controlled 25-epoch comparison (N = 32, 50; same ARGUS-BB2 decoder).** The cross-entropy models reach a higher
truck PR-AUC (Edge-GAT 0.385, BCE-Transformer 0.368, ARGUS-Global 0.257 at uniform N = 32), yet ARGUS-Global
gives shorter one-shot routes:

| Compared with | Params | ARGUS-Global shorter on | Δ makespan | Worst-case p |
|:--|--:|:-:|:-:|:-:|
| Edge-GAT (GATv2 GNN)   | 1,000,323 | 67.0–73.3% | −1.58 to −4.16 min | 4.5e-5 |
| BCE-Transformer        | 813,955   | 65.5–80.0% | −1.59 to −4.53 min | 1.7e-5 |
| Edge-MLP (pointwise)   | 790,403   | 69.5–88.0% | −2.63 to −5.62 min | 4.8e-10 |
| ARGUS-Sparse (r = 0.2) | 831,120   | 44.0–51.3% (tie) | −0.34 to +0.13 min | ≥ 0.444 |

Global attention matches sparse attention on route quality and trains 14% faster (890.8 s against 1,035.8 s),
because the fused attention kernel runs without a mask.

The full tables are in [`paper/main.pdf`](paper/main.pdf), and the raw numbers are in [`results/`](results/).

---

## 2. Problem model

The fleet simulator in [`src/mdvrp_simulator.py`](src/mdvrp_simulator.py) is used for data generation, training
labels, decoding and evaluation alike. Every reported makespan comes from the same causal simulation.

```mermaid
sequenceDiagram
    autonumber
    participant T as Truck (road, κ = 1.25, 10 m/s)
    participant Dk as Launch/recovery deck (FIFO)
    participant D as Drone d ∈ {0,1,2}
    participant C as Customer k (eligible, q_k ≤ 2.5 kg)

    T->>Dk: arrive at launch stop u
    Dk->>D: launch (10 s separation between launches)
    D->>C: climb 5 m/s → cruise 15 m/s at 50 m → descend 3 m/s
    C-->>D: drop-off (30 s)
    D->>Dk: fly to recovery stop w (u before w on the route)
    alt drone arrives before truck
        D-->>D: hover, hover energy counts against 160 Wh
    else truck arrives before drone
        T-->>T: wait at w, departure delayed
    end
    Dk->>T: recovery (15 s separation between recoveries)
    T->>T: continue, makespan = arrival of truck and all drones at depot N−1
```

| Parameter | Value | Parameter | Value |
|---|---|---|---|
| Service area | 10 km × 10 km | Start / end depot | U[1–4 km]² / U[6–9 km]² |
| Truck speed | 10 m/s, road circuity 1.25 | Truck service time | 60 s |
| Drones | 3, shared FIFO deck | Tare mass / max payload | 5 kg / 2.5 kg |
| Battery limit | 160 Wh (incl. hover while waiting) | Cruise speed / altitude | 15 m/s / 50 m |
| Launch / recovery separation | 10 s / 15 s | Drone eligibility | Bernoulli(0.8) |
| Demand | U(0.5, 2.5) kg | Objective | makespan $C_{\max}$ (minutes) |

---

## 3. Method

### 3.1 End-to-end pipeline

```mermaid
flowchart LR
    subgraph INPUT["Instance"]
        G["MD-VRP graph<br/>N nodes, depots 0 and N−1"]
    end
    subgraph REP["Edge point cloud (src/edge_cloud_dataset.py)"]
        E["All M = N(N−1) directed edges"]
        F["26-D invariant features<br/>4 tail · 4 head · 5 pairwise<br/>4 depot flags · 9 relational"]
        Z["Standardize with<br/>training-set μ, σ"]
    end
    subgraph ENC["ARGUS-Global (src/argus_global_encoder.py)"]
        L["Linear 26→128 + LN"]
        T["4 × pre-LN Transformer<br/>unmasked SDPA, h=4, d_ff=512"]
        H["Gaussian head<br/>μ_e ∈ ℝ⁸, log σ_e ∈ [−4, 2]"]
    end
    subgraph DEC["Decoding (src/bb2_pipeline.py)"]
        K["KL affinities<br/>s_T = −KL(q_e‖p_T), s_D = −KL(q_e‖p_D)"]
        B["ARGUS-BB2<br/>tour + 2-opt + sorties"]
        S["Feasible schedule<br/>(BB2@0)"]
    end
    subgraph SEARCH["Refinement (src/mdvrp_simulator.py)"]
        A["ALNS, B iterations<br/>Plain or Guided"]
        O["Final schedule, C_max"]
    end
    G --> E --> F --> Z --> L --> T --> H --> K --> B --> S --> A --> O
```

### 3.2 Training objective (latent geometry)

```mermaid
flowchart TB
    Q["Edge Gaussian q_e = N(μ_e, diag σ_e²)"]
    PT["Truck anchor p_T<br/>a_T = [1,1,1,1,0,0,0,0], σ = 0.4"]
    PD["Drone anchor p_D<br/>a_D = [0,0,0,0,1,1,1,1], σ = 0.4"]
    Q -- "closed-form KL" --> PT
    Q -- "closed-form KL" --> PD
    PT & PD --> LOG["Logits z_e = [−3, −KL_T/4, −KL_D/4]"]
    LOG --> CE["L_CE (class weights 1 : 15 : 14)  × 2.0"]
    Q --> TI["L_tight: KL of positives to own anchor  × 0.30"]
    Q --> SG["L_σ: hinge σ_e ≥ 1.4 on background  × 0.15"]
    Q --> DI["L_disp: k-NN repulsion (k=6, r=0.9) on background  × 0.45"]
    Q --> BX["L_box: ‖μ_e‖∞ ≤ 4  × 0.05"]
    CE & TI & SG & DI & BX --> LT["Total loss L"]
```

Implementation: [`src/kl_loss.py`](src/kl_loss.py). Optimizer: AdamW (lr 1e-3, wd 1e-4), clipping 2.0, 1-epoch
warm-up, cosine decay to 3e-5 over 50 epochs, single-size minibatches with sizes shuffled across batches, bf16
autocast for the Transformer, and FP32 for the KL terms. The checkpoint is selected by
`0.55·AUROC_T + 0.45·AUROC_D − 0.03·L_val` on the validation set.

### 3.3 ARGUS-BB2 decoder

```mermaid
flowchart TD
    A0["KL affinities s_T, s_D"] --> A1["Greedy truck tour 0 → N−1<br/>on highest s_T edges"]
    A1 --> A2["2-opt on road durations"]
    A2 --> A3{"For each eligible customer k on the tour<br/>and each launch/recovery pair (u, w), u before w"}
    A3 --> A4["Makespan saving ΔC and<br/>sortie energy E(k,u,w) incl. hover"]
    A4 --> A5{"ΔC > 0 and E ≤ 160 Wh?"}
    A5 -- yes --> A6["Candidate, ranked by s_D(u,k)"]
    A5 -- no --> A3
    A6 --> A7["Accept non-conflicting sorties greedily,<br/>remove k from tour"]
    A7 --> A8["Schedule sorties in launch order<br/>on the FIFO deck"]
    A8 --> A9["Physics check → feasible BB2@0"]
    A9 --> A10{"Budget B > 0?"}
    A10 -- yes --> A11["ALNS: random / worst / Shaw removal,<br/>greedy / regret-2 repair, sortie-preserving 2-opt,<br/>roulette weights (segment 25, reaction 0.15), SA (T0 ratio 0.03)"]
    A10 -- no --> A12["Return schedule"]
    A11 --> A12
```

**Guided** ALNS adds a fourth **Uncertainty Prune** (`uncertainty_prune`) destroy operator driven by the initial KL posteriors and latent uncertainty σ_e. It helps for N ≤ 50, but at N = 100
it is 1.77 min worse than **Plain**, because the uncertainties from iteration 0 go stale (see
[§10](#10-known-limitations)).

### 3.4 Models compared

| Model | File | Params | What changes relative to ARGUS-Global |
|---|---|--:|---|
| ARGUS-Global | `src/argus_global_encoder.py` | 831,120 | — |
| ARGUS-Sparse | `src/argus_global_encoder.py` | 831,120 | attention masked to edge midpoints within r = 0.20 |
| BCE-Transformer | `scripts/run_ablations_and_significance.py` | 813,955 | 3-class linear head and weighted CE instead of the KL head and loss |
| Edge-GAT | `src/external_baselines.py` | 1,000,323 | 4-layer GATv2 node/edge message passing, CE |
| Edge-MLP | `src/external_baselines.py` | 790,403 | pointwise residual MLP, no exchange of information between edges |

---

## 4. Repository layout

```
.
├── src/                              # Library code (imported as `src.*`)
│   ├── mdvrp_simulator.py            # Fleet physics, FIFO scheduler, ALNS, instance generator, presets
│   ├── edge_cloud_dataset.py         # 26-D edge features, labels from reference solutions, Dataset
│   ├── argus_global_encoder.py       # ARGUS-Global / ARGUS-Sparse pre-LN Transformer encoders
│   ├── kl_loss.py                    # Asymmetric dual-anchor KL loss with k-NN dispersion
│   ├── bb2_pipeline.py               # ARGUS-BB2 decoder, DBSCAN decoder, warm-start ALNS evaluation
│   ├── dbscan_eval.py                # KD-tree DBSCAN, ARI/NMI/double-majority metrics
│   └── external_baselines.py         # Edge-GAT (GATv2) and Edge-MLP baselines
├── scripts/                          # Command-line entry points
│   ├── generate_dataset.py           # Resumable multi-core benchmark generator
│   ├── train_multiscale.py           # 50-epoch multi-scale training, DBSCAN tuning, full evaluation
│   ├── run_ablations_and_significance.py  # 5-model comparison + Wilcoxon / bootstrap tests
│   ├── rebenchmark_matched_latencies.py   # Interleaved runtime benchmark on one machine
│   ├── evaluate_quickstart.py        # Evaluate the pretrained checkpoint on freshly generated instances
│   ├── run_validation.sh             # Run every check and write logs/validation_<host>_<time>.log
│   ├── run_multiseed_ablations.py    # Five-model comparison over several training seeds
│   ├── relabel_dataset.py            # Re-solve training labels with a larger ALNS budget
│   ├── eval_adaptive_guidance.py     # Plain vs static vs adaptive uncertainty-guided ALNS
│   ├── compare_alns10.py             # ALNS@10 warm-start vs Scratch@{10..40} across all 8 test regimes
│   ├── alns_budget_sweep.py          # Budget sweep (@0, @10, @25, @50) on Uniform N={32, 50}
│   └── build_colab_dataset_notebook.py    # Regenerates notebooks/colab_dataset_generator.ipynb
├── checkpoints/                      # Pretrained weights (state dicts, ~20 MB in total; see checkpoints/README.md)
│   ├── argus_global_best.pt          # 50-epoch flagship model
│   └── ablation_*.pt                 # 25-epoch models from the controlled comparison
├── results/                          # Evaluation logs behind every number in the paper (see results/README.md)
│   ├── argus_global_summary.json
│   ├── ablations_and_significance.json
│   ├── matched_runtime_benchmark.json
│   ├── alns10_comparison.json
│   ├── alns_budget_sweep.json
│   └── argus_global_results.png
├── notebooks/
│   └── colab_dataset_generator.ipynb # Colab benchmark generator (generated from src/; do not edit)
├── paper/                            # elsarticle (JNCA) manuscript (see paper/README.md)
│   ├── main.tex, main.pdf, references.bib
│   ├── sections/                     # 01_introduction … 05_conclusion
│   ├── figures/                      # fig1–fig6 (.pdf for LaTeX, .png for preview)
│   ├── tables/                       # Numeric dumps the tables were transcribed from
│   └── scripts/                      # Figure and table generators (read results/)
├── docs/
│   └── research-notes/               # Literature scans for follow-up multi-objective VRP work
├── tests/                            # pytest suite (fast + `slow` end-to-end)
├── logs/                             # Validation logs from scripts/run_validation.sh
├── data/                             # Generated datasets (git-ignored; see data/README.md)
├── .github/workflows/                # CI: tests, simulation smoke, paper build
├── pyproject.toml                    # Package metadata, pytest markers, ruff config
├── requirements.txt
└── conftest.py                       # Puts the repo root on sys.path for tests and scripts
```

Module dependencies:

```mermaid
flowchart LR
    SIM["mdvrp_simulator"] --> ECD["edge_cloud_dataset"]
    ENC["argus_global_encoder"]
    KL["kl_loss"]
    DB["dbscan_eval"]
    EXT["external_baselines"]
    ECD --> BB2["bb2_pipeline"]
    SIM --> BB2
    KL --> BB2
    DB --> BB2
    BB2 --> TR["scripts/train_multiscale"]
    ENC --> TR
    KL --> TR
    BB2 --> AB["scripts/run_ablations_and_significance"]
    ENC --> AB
    EXT --> AB
    BB2 --> QS["scripts/evaluate_quickstart"]
    ENC --> QS
    SIM --> GEN["scripts/generate_dataset"]
    SIM --> NB["scripts/build_colab_dataset_notebook"]
```

---

## 5. Installation

Python 3.10 or newer is required.

```bash
git clone https://github.com/nihal-gazi/argus-movrp-research.git
cd argus-movrp-research
python -m venv .venv && source .venv/bin/activate

# CPU-only PyTorch is enough for evaluation and tests; use the CUDA build for training.
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt          # or: pip install -e ".[dev]"
```

**Low-memory machines.** Dataset generation and the end-to-end test start worker processes. On machines with less
than about 8 GB of RAM, limit threads and workers (`OMP_NUM_THREADS=2`, `--workers 2`). On Linux you can also cap
memory, for example `systemd-run --user --scope -p MemoryMax=3G pytest -m "not slow"`.

---

## 6. Usage

### 6.1 Evaluate the pretrained model (no dataset download)

```bash
python scripts/evaluate_quickstart.py --scales 12,20,32,50 --num_graphs 3 --alns_iters 100
```

| Flag | Default | Meaning |
|---|---|---|
| `--scales` | `12,20,32,50` | Instance sizes to generate and solve |
| `--num_graphs` | `2` | Instances per size |
| `--alns_iters` | `100` | ALNS budget for the Scratch and Warm columns |
| `--distribution` | `uniform` | `uniform` or `clustered` (OOD layout) |
| `--seed` | `2026` | Instance seed |

The output reports truck/drone AUROC, the truck-only 2-opt makespan, BB2@0, Scratch@B, Warm@B and feasibility.

### 6.2 Generate the benchmark

```bash
python scripts/generate_dataset.py --preset MDVRP_15K --out_dir data/mdvrp_v3 --cleanup_shards
python scripts/generate_dataset.py --preset MDVRP_15K --eta_only    # print an ETA for this machine and exit
```

| Preset | Train | Val | Test | OOD | Train ALNS iters (N = 12…100) |
|---|--:|--:|--:|--:|---|
| `SMOKE_TEST_MINI` | 20 | 10 | 10 | 4 | 20 |
| `MDVRP_6K` | 5,800 | 550 | 550 | 100 | 300 … 200 |
| `MDVRP_10K` (default) | 10,000 | 600 | 600 | 200 | 500 … 300 |
| `MDVRP_15K` (paper) | 15,000 | 850 | 850 | 200 | 500, 500, 500, 400, 350, 300 |

The old names `ELSEVIER_6K_FAST`, `ELSEVIER_10K_STANDARD` and `ELSEVIER_15K_MAX` are still accepted as aliases.
Generation is resumable: shards are checkpointed and merged per split. Other flags: `--workers` (0 = auto),
`--no_ood`.

### 6.3 Train and evaluate

```bash
python scripts/train_multiscale.py --data_dir data/mdvrp_v3 --epochs 50
python scripts/train_multiscale.py --data_dir data/mdvrp_v3 --eval_only     # re-evaluate checkpoints/argus_global_best.pt
python scripts/train_multiscale.py --smoke                                  # small end-to-end run
```

Other flags: `--lr 1e-3`, `--seed 42`, `--workers 8`, `--warm_iters 0,50,100,200`, `--fresh` (ignore resume state).

### 6.4 Controlled comparison and significance tests

```bash
python scripts/run_ablations_and_significance.py --data_dir data/mdvrp_v3 --ablation_epochs 25
python scripts/rebenchmark_matched_latencies.py   --data_dir data/mdvrp_v3 --n_cal 32 --workers 8
```

### 6.5 Follow-up experiments (issue #3)

These scripts write new files under `results/` and never overwrite the published logs.

| Script | Question | Output |
|---|---|---|
| `scripts/run_multiseed_ablations.py --seeds 42,43,44,45,46` | Does the five-model comparison (Table VI) hold across training seeds? Reports mean ± std, per-seed Wilcoxon tests, and a pooled test on seed-averaged makespans. Seed 42 reuses the published checkpoints. | `results/ablations_multiseed.json`, `checkpoints/multiseed/` (git-ignored) |
| `scripts/relabel_dataset.py --scales 50,75,100 --iters 500 --restarts 3` | Do better training labels help? Re-solves the stored training instances (best of 3 × 500 iterations, never worse than the stored label), checks every schedule with the simulator, and writes a full dataset copy. | `data/mdvrp_v3_hq/` + `relabel_manifest.json` |
| `scripts/eval_adaptive_guidance.py --scales 50,75,100 --taus 25,50,100` | Can guided ALNS stop losing to plain ALNS at N = 100? The encoder-prior weight decays as exp(−it/τ), moving toward current-solution removal costs. | `results/adaptive_guidance.json` |
| `scripts/compare_alns10.py --workers 6` | Where does a short 10-iteration ALNS polish (`ALNS@10`) sit relative to cold-start `Scratch`? Compares flagship 50-epoch ARGUS-Global (Plain & Guided) and matched 25-epoch baselines (`ARGUS-Global`, `BCE-Transformer`, `Edge-GAT`, `Edge-MLP`) at `@0` and `@10` against independent `Scratch@{10,15,20,25,30,40}` runs across all 8 test regimes (`1,050` graphs; `--smoke` runs 4 graphs/scale), followed by single-core, GC-isolated interleaved latency calibration across 32 paired graphs/regime (`--lat_cal_n 32`; `--recalibrate_only` refreshes timings in place). Reports interpolated equivalent Scratch iteration `k`, paired Wilcoxon p-values, and spike-free mean/median/IQM end-to-end latencies. | `results/alns10_comparison.json`, `logs/alns10_comparison.log`, `logs/alns10_latency_calibration.log` |
| `scripts/alns_budget_sweep.py --workers 6` | How quickly does the KL warm-start lead fade over ALNS budgets `0, 10, 25, 50`? Evaluates flagship 50-epoch ARGUS-Global, matched 25-epoch models (`ARGUS-Global`, `BCE-Transformer`, `Edge-GAT`, `Edge-MLP`), `Scratch_Short50`, and `Distance_BB2_Sim` (a non-neural baseline scoring edges solely by geometric distance decay `exp(-2 * d_uv)` inside the same 3-threshold BB2 decoder) on Uniform `N = {32, 50}` (`350` graphs). Saves per-instance `per_graph` makespan lists, paired Wilcoxon + bootstrap CIs at each budget, and single-core interleaved latencies. | `results/alns_budget_sweep.json`, `logs/alns_budget_sweep.log` |

Re-running the encoder during search is *not* an option for guidance: the edge features depend only on the
instance, so the encoder output would not change. Adaptive guidance (`guidance_tau` in
`run_argus_guided_alns`) is the replacement; `guidance_tau=None` keeps the static behavior used in the paper.

---

## 7. Benchmark (MDVRP-15K)

```mermaid
flowchart LR
    P["Preset MDVRP_15K<br/>(src/mdvrp_simulator.py)"] --> I["Sample instance<br/>uniform or 4-cluster"]
    I --> R["Reference ALNS<br/>train: 500→300 iters by size<br/>val/test: 500 iters"]
    R --> V{"Simulator<br/>feasibility check"}
    V -- pass --> Y["y_0 encoding<br/>(route rank, drone flag, rendezvous)"]
    Y --> SH["Shards → merged .pt per split and size"]
    V -- fail --> I
    SH --> M["dataset_manifest.json"]
```

| Split | Sizes | Instances | Edges per instance | Ref-ALNS@500 (min) |
|---|---|--:|--:|---|
| Train | 12, 20, 32, 50, 75, 100 | 15,000 | 132–9,900 | 38.5–171.6 |
| Validation | same | 850 | 132–9,900 | 38.3–171.5 |
| Test (uniform) | same | 850 | 132–9,900 | 38.9–169.3 |
| Test (OOD, 4 clusters) | 32, 50 | 200 | 992–2,450 | 52.8–71.6 |

The full corpus is about 892 MB and is not tracked in git. Labels: 0 = background edge, 1 = truck edge,
2 = drone leg. More than 98% of edges are background at N = 100.

---

## 8. Testing and CI

One command runs every check and writes a log under `logs/` that can be committed:

```bash
bash scripts/run_validation.sh            # env, lint, fast + slow tests, quickstart, paper build
bash scripts/run_validation.sh --full     # also re-evaluates the flagship model on data/ and diffs results/
```

Individual checks:

```bash
pytest -m "not slow"     # ~20 s on CPU: encoder gradients, physics parity, decoders, notebook schema
pytest -m slow           # end-to-end: generate SMOKE_TEST_MINI → train → evaluate (≈15+ min on 2 cores)
ruff check .
```

```mermaid
flowchart LR
    subgraph PR["push / pull request"]
        L["tests.yml → lint<br/>ruff (correctness rules)"]
        U["tests.yml → unit<br/>pytest -m 'not slow'<br/>Python 3.10, 3.12 · CPU torch<br/>notebook sync check"]
    end
    subgraph SIM["src/** or scripts/** on main · weekly · manual"]
        Q["simulation-smoke.yml<br/>pretrained quickstart N=12,20,32"]
        E["pytest -m slow<br/>generate → train → evaluate"]
    end
    subgraph DOC["paper/** changes"]
        X["paper.yml<br/>latexmk elsarticle build<br/>fail on undefined refs/cites<br/>upload main.pdf"]
    end
    Q --> E
```

---

## 9. Reproducing the paper

Every table and figure is built from the logs in `results/`. The training and evaluation scripts write these logs,
so the paper can be rebuilt without rerunning the experiments:

```bash
python paper/scripts/build_paper_figures.py     # paper/figures/*.pdf|png and paper/tables/fig2_verified_case.json
python paper/scripts/export_verified_tables.py  # paper/tables/verified_tables_dump.txt
cd paper && latexmk -pdf main.tex
```

Hardware used in the paper: a single NVIDIA RTX 4060 Ti (16 GB) for training (279.8 min for 50 epochs, peak
6.13 GB) and 8 CPU workers for all ALNS runs and runtime measurements.

---

## 10. Known limitations

- **Quadratic attention.** Global attention over M = N(N−1) edges costs O(N⁴). At N = 100 it needs 6.13 GB at
  batch size 4, so N ≥ 500 needs sparsified candidate edges or linear attention.
- **DBSCAN decoding fails beyond N = 20.** Exact cluster recovery (double majority) drops to 0 for N ≥ 32, because
  solution edges become O(N⁻¹) of the cloud. ARGUS-BB2 avoids this by ranking instead of clustering.
- **Stale uncertainty.** Guided ALNS (`uncertainty_prune`) uses σ_e from iteration 0 only and falls behind Plain ALNS at N = 100.
- **Heuristic labels.** Labels and references come from ALNS, not an exact solver, and the large-N training
  labels use fewer iterations (300–400).
- **Single configuration.** Deterministic travel times, one truck, three drones and a fixed 160 Wh battery.
  Generalizing to other fleet configurations is tracked in the issue tracker.

---

## 11. Citation

```bibtex
@misc{gazi2026argusmdvrp,
  author = {Gazi, Nihal and Bhattacharya, Ayushman and Sarkar, Debasree and Saha, Goutam and Kunti, Saubhagya},
  title  = {Probabilistic Edge Embeddings for Warm-Starting Truck--Multi-Drone Routing},
  year   = {2026},
  note   = {Manuscript prepared for the Journal of Network and Computer Applications. Code: https://github.com/nihal-gazi/argus-movrp-research}
}
```

The edge-cloud KL formulation builds on ARGUS for particle tracking: N. Gazi et al., *EPJ Web of Conferences* 370,
01032 (2026), doi:10.1051/epjconf/202637001032.

---

## 12. License

The code, pretrained checkpoints and evaluation logs are released under the [MIT License](LICENSE).
The manuscript in `paper/` is not covered by this license; its copyright will follow the publisher's terms.
