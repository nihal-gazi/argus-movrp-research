# Dataset Directory (`data/`)

Large serialized `.pt` dataset bundles (`~892 MB` for the full `16,900`-graph `MDVRP_15K` corpus) are intentionally excluded from Git via `.gitignore` so cloning stays lightweight.

## Regenerating Datasets Deterministically

1. **Fast smoke-test dataset (`44` graphs across all splits & OOD clustered):**
   ```bash
   python scripts/generate_dataset.py --preset SMOKE_TEST_MINI --out_dir data/mdvrp_v3
   ```

2. **Full `16,900`-graph multi-scale benchmark (`MDVRP_15K`, `N=12..100`):**
   ```bash
   python scripts/generate_dataset.py --preset MDVRP_15K --out_dir data/mdvrp_v3 --cleanup_shards
   ```
   Or calibrate execution ETA first on your CPU:
   ```bash
   python scripts/generate_dataset.py --preset MDVRP_15K --eta_only
   ```

3. **Google Colab / High-Core Cloud Notebook:**
   Run `notebooks/colab_dataset_generator.ipynb` (generated from the exact single source of truth `src/mdvrp_simulator.py`) with Google Drive checkpointing enabled.
