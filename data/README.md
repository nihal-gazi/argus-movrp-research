# Dataset Directory (`data/`)

Large serialized `.pt` dataset bundles (`~892 MB` for the full `16,900`-graph `ELSEVIER_15K_MAX` corpus) are intentionally excluded from Git via `.gitignore` so cloning stays lightweight.

## Regenerating Datasets Deterministically

1. **Fast smoke-test dataset (`44` graphs across all splits & OOD clustered):**
   ```bash
   python scripts/generate_elsevier_dataset.py --preset SMOKE_TEST_MINI --out_dir data/elsevier_v3
   ```

2. **Full `16,900`-graph multi-scale benchmark (`ELSEVIER_15K_MAX`, `N=12..100`):**
   ```bash
   python scripts/generate_elsevier_dataset.py --preset ELSEVIER_15K_MAX --out_dir data/elsevier_v3 --cleanup_shards
   ```
   Or calibrate execution ETA first on your CPU:
   ```bash
   python scripts/generate_elsevier_dataset.py --preset ELSEVIER_15K_MAX --eta_only
   ```

3. **Google Colab / High-Core Cloud Notebook:**
   Run `colab_dataset_generator.ipynb` (generated from the exact single source of truth `src/elsevier_dataset_gen.py`) with Google Drive checkpointing enabled.
