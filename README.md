# ARGUS-Global + BB2-ALNS for Multi-Drone Truck Routing (MOVRP)

> **Global Edge Attention and Probabilistic Clustering for Multi-Drone Truck Routing**  
> Official implementation, pretrained weights, reproducible benchmark results, and full **14-page Elsevier manuscript** (`paper/main.pdf`).

<p align="center">
  <img src="paper/figures/fig1_architecture_pipeline.png" alt="ARGUS-Global + BB2-ALNS Architecture" width="96%"/>
</p>

---

## Overview

**ARGUS-MOVRP** recasts coordinated multi-drone vehicle routing graphs ($N \in \{12, 20, 32, 50, 75, 100\}$ nodes, $K = 3$ FIFO-synchronized drones) as invariant **26-dimensional directed edge point clouds** ($M = N(N-1)$ candidate transitions). An **831,120-parameter Pre-LN global self-attention Transformer** (`ARGUS-Global`) embeds edges into a diagonal Gaussian manifold $\mathcal{N}(\boldsymbol{\mu}_e, \mathrm{diag}(\boldsymbol{\sigma}_e^2)) \in \mathbb{R}^8$ trained with asymmetric dual-anchor Kullback--Leibler (KL) divergence and $k$-NN local background dispersion.

Rather than relying on brittle fixed-radius density thresholds (`DBSCAN`, whose strict Double-Majority metric decays to `0.000` at $N \ge 32$ under $O(N^{-1})$ positive edge dilution), the **`ARGUS-BB2`** Backbone-2-Opt decoder converts continuous KL affinities directly into **100.0% physically feasible** initial multi-drone schedules in milliseconds (`14.1`–`405.4 ms`), warm-starting unified causal Adaptive Large Neighborhood Search (`TrueALNSSolver`).

---

## Verified Benchmark Summary (`ELSEVIER_15K_MAX`, 1,050 Held-Out Test Graphs)

Evaluated strictly under identical unified causal aerodynamics (`160.0 Wh` battery ceiling with waiting hover power, `1.25` road circuity, 3-drone FIFO launch/recovery deck):

| Test Regime ($G$) | GPU Inf. (ms) | Truck AUROC (Rand $\to$ ARGUS) | KL Gap $\Delta$ (Rand $\to$ ARGUS) | `BB2@0` (min, Gap) | `Scratch@200` (min) | `Plain@200` (min, Gap) | Paired `Plain@200` vs `S200` ($p$-value, Win \%) | Speedup vs `GT@500` |
|:---|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Unseen $N=12$** (150) | 0.09 | $0.4500 \to \mathbf{0.9578}$ | $1.52 \to \mathbf{13.50}$ | 51.34 (+35.3%) | 39.19 | 39.14 (+0.86%) | $-0.05\text{m}$ ($0.710$, 37.3%/26.0% tie) | — |
| **Unseen $N=20$** (150) | 0.21 | $0.4253 \to \mathbf{0.9550}$ | $1.89 \to \mathbf{10.69}$ | 71.09 (+30.2%) | 56.14 | **55.91** (+1.75%) | $-0.22\text{m}$ ($0.771$, 49.3%) | — |
| **Unseen $N=32$** (200) | 0.51 | $0.3856 \to \mathbf{0.9518}$ | $2.17 \to \mathbf{11.67}$ | 94.74 (+24.1%) | 78.68 | **76.74** (+0.13%) | **$-1.94\text{m}$ ($2.81{\times}10^{-6}$, 66.5%)** | $1.03\times$ |
| **Unseen $N=50$** (150) | 1.32 | $0.3541 \to \mathbf{0.9555}$ | $2.33 \to \mathbf{16.39}$ | 126.17 (+22.0%) | 106.69 | **104.62** (+1.10%) | **$-2.07\text{m}$ ($2.10{\times}10^{-4}$, 57.3%)** | $2.27\times$ |
| **Unseen $N=75$** (100) | 4.48 | $0.3277 \to \mathbf{0.9604}$ | $2.40 \to \mathbf{22.55}$ | 165.74 (+20.9%) | 141.97 | **137.99** (+0.65%) | **$-3.98\text{m}$ ($6.56{\times}10^{-6}$, 69.0%)** | **$2.20\times$** |
| **Unseen $N=100$** (100) | 12.13 | $0.3123 \to \mathbf{0.9667}$ | $2.41 \to \mathbf{26.45}$ | 203.87 (+20.6%) | 175.88 | **169.34 (+0.13%)** | **$-6.54\text{m}$ ($3.00{\times}10^{-10}$, 76.0%)** | **$2.53\times$** |
| **OOD Clustered $N=32$** (100) | 0.40 | $0.4480 \to \mathbf{0.9365}$ | $1.68 \to \mathbf{10.85}$ | 63.45 (+20.7%) | 53.87 | **53.18** (+0.95%) | **$-0.69\text{m}$ ($1.42{\times}10^{-2}$, 61.0%)** | **$2.10\times$** |
| **OOD Clustered $N=50$** (100) | 1.44 | $0.4183 \to \mathbf{0.9407}$ | $1.83 \to \mathbf{14.46}$ | 85.41 (+19.5%) | 73.61 | **72.84** (+1.80%) | **$-0.77\text{m}$ ($1.03{\times}10^{-2}$, 63.0%)** | **$2.16\times$** |

- **Controlled 25-Epoch 3-Way Ablation (`N=32, 50` Uniform & OOD):** Although pointwise `BCE-Transformer` (`813,955` params) achieves higher marginal PR-AUC (`0.3684` vs. `0.2569` on Unseen $N=32$), `ARGUS-Global` beats `BCE-Transformer` on **65.5%–80.0%** of instances downstream (`-1.59 min` to `-4.53 min` lower 1-shot makespan, Wilcoxon $p \le 1.70 \times 10^{-5}$), while matching window-masked `ARGUS-Sparse` ($p \ge 0.444$) **14.0% faster** (`890.8 s` vs. `1,035.8 s`) with zero spatial cutoff tuning.

---

## Repository Structure

```
argus-movrp/
├── checkpoints/                          # Tracked pretrained flagship & ablation weights (~12.7 MB total)
│   ├── argus_global_elsevier_best.pt     # 50-epoch multi-scale ARGUS-Global checkpoint (831,120 params)
│   ├── ablation_argus_global_matched.pt  # 25-epoch Global control (N=32, 50)
│   ├── ablation_argus_sparse_cern.pt     # 25-epoch CERN radius-masked Sparse control
│   └── ablation_bce_transformer_global.pt# 25-epoch Binary Cross-Entropy control (813,955 params)
├── data/                                 # Dataset directory (raw .pt bundles excluded via .gitignore)
│   └── README.md
├── paper/                                # Complete Elsevier double-column LaTeX source & compiled PDF
│   ├── main.tex                          # Elsevier elsarticle (5p,twocolumn) master manuscript
│   ├── main.pdf                          # Compiled 14-page manuscript PDF
│   ├── references.bib                    # 24 CrossRef/OpenAlex-verified BibTeX entries
│   ├── sections/                         # Modular Introduction, Related Work, Methodology, Results, Conclusion
│   ├── figures/                          # 6 publication figures (.pdf + 300 DPI .png)
│   ├── tables/                           # Verified table exports matching JSON artifacts
│   └── scripts/                          # Reproducible figure & table generators
├── results/                              # Verified JSON evaluation logs & benchmark summary plot
│   ├── elsevier_argus_global_summary.json
│   ├── elsevier_ablations_and_significance.json
│   └── elsevier_argus_global_results.png
├── scripts/
│   ├── evaluate_quickstart.py            # Fast reviewer quickstart evaluator (loads pretrained checkpoint)
│   ├── generate_elsevier_dataset.py      # Resumable multi-core dataset generator (local CPU)
│   ├── train_elsevier_argus_multiscale.py# Multi-scale 50-epoch training, DBSCAN tuning & eval
│   ├── run_ablations_and_significance.py # 3-way ablation + paired Wilcoxon/bootstrap test suite
│   └── build_colab_dataset_notebook.py   # Synchronized Colab notebook compiler
├── src/
│   ├── argus_global_encoder.py           # Pre-LN Global & Sparse Edge Transformer encoders
│   ├── kl_loss.py                        # Asymmetric dual-anchor KL divergence + k-NN dispersion loss
│   ├── edge_cloud_dataset.py             # 26-D invariant edge point cloud builder & ground-truth extraction
│   ├── elsevier_dataset_gen.py           # Unified causal aerodynamics, 3-drone FIFO scheduler & TrueALNS
│   ├── elsevier_argus_pipeline.py        # ARGUS-BB2 Backbone-2-Opt decoder & warm-start ALNS trajectories
│   └── dbscan_eval.py                    # Euclidean KD-tree DBSCAN & anchor KL ranking evaluator
├── tests/                                # Automated unit & end-to-end pytest suite
├── colab_dataset_generator.ipynb         # Standalone Google Colab multi-core dataset generator
├── conftest.py
├── requirements.txt
└── .gitignore
```

---

## Quickstart for Reviewers & Co-Authors

### 1. Environment Setup & Unit Tests
```bash
pip install -r requirements.txt
pytest -v
```
`pytest` automatically runs end-to-end encoder gradient, causal physics parity, DBSCAN metric, Colab notebook schema, and smoke pipeline checks (generating temporary mini fixtures if `data/elsevier_v3/` is not present).

### 2. Run Pretrained Checkpoint Immediately (No Large Download Needed)
Evaluate the pretrained 50-epoch `checkpoints/argus_global_elsevier_best.pt` weights directly on freshly synthesized unseen causal instances:
```bash
python scripts/evaluate_quickstart.py --scales 12,20,32,50 --num_graphs 3 --alns_iters 100
```

### 3. Full Benchmark Reproduction
1. **Generate the `ELSEVIER_15K_MAX` corpus (`16,900` instances, ~892 MB merged):**
   ```bash
   python scripts/generate_elsevier_dataset.py --preset ELSEVIER_15K_MAX --out_dir data/elsevier_v3 --cleanup_shards
   ```
   *(Or `--preset SMOKE_TEST_MINI` for a 44-graph fast run, or use `colab_dataset_generator.ipynb`.)*
2. **Train `ARGUS-Global` across all 6 scales & evaluate:**
   ```bash
   python scripts/train_elsevier_argus_multiscale.py --data_dir data/elsevier_v3 --epochs 50
   ```
   *(Pass `--eval_only` to skip training and re-evaluate `checkpoints/argus_global_elsevier_best.pt`.)*
3. **Run 3-way ablations & paired Wilcoxon significance tests:**
   ```bash
   python scripts/run_ablations_and_significance.py --data_dir data/elsevier_v3 --ablation_epochs 25
   ```

### 4. Reproducing Paper Figures & Compiling Manuscript PDF
```bash
python paper/scripts/build_paper_figures.py
python paper/scripts/export_verified_tables.py
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```
