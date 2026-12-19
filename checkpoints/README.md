# Pretrained checkpoints

All files are plain PyTorch state dicts (load with `torch.load(..., map_location="cpu")`). They contain no
pickled classes, so renaming modules does not break them.

| File | Model | Params | Training | Used in |
|---|---|--:|---|---|
| `argus_global_best.pt` | ARGUS-Global (flagship) | 831,120 | 50 epochs, all six sizes, MDVRP-15K | Tables IV, V, VII, VIII; `scripts/evaluate_quickstart.py` |
| `ablation_argus_global_matched.pt` | ARGUS-Global | 831,120 | 25 epochs, N = 32, 50 | Table VI (reference row) |
| `ablation_argus_sparse_cern.pt` | ARGUS-Sparse (radius mask r = 0.20) | 831,120 | 25 epochs | Table VI |
| `ablation_bce_transformer_global.pt` | BCE-Transformer | 813,955 | 25 epochs | Table VI |
| `ablation_edge_gat_gnn.pt` | Edge-GAT (GATv2) | 1,000,323 | 25 epochs | Table VI |
| `ablation_edge_mlp_noattn.pt` | Edge-MLP | 790,403 | 25 epochs | Table VI |

The training scripts also write `*_latest*.pt` resume states and `*_smoke.pt` files here; both are git-ignored.
