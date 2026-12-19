# Notebooks

| Notebook | Purpose |
|---|---|
| `colab_dataset_generator.ipynb` | Self-contained Google Colab version of the benchmark generator, for high-core cloud machines, with Google Drive checkpointing. |

The notebook is **generated**: do not edit it by hand. It inlines `src/mdvrp_simulator.py`, so regenerate it after
any simulator change:

```bash
python scripts/build_colab_dataset_notebook.py
```

CI (`tests.yml`) fails if the committed notebook differs from the generated one.
