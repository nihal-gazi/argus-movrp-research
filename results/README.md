# Evaluation logs

Every number in the paper and the main README comes from these files. `paper/scripts/` reads them to rebuild
the figures and tables.

| File | Written by | Contents |
|---|---|---|
| `argus_global_summary.json` | `scripts/train_multiscale.py` | Training config, per-epoch `history`, validation-tuned DBSCAN parameters, and per-size metrics for the uniform (`test_unseen_by_scale`) and OOD (`test_ood_clustered_by_scale`) test sets |
| `ablations_and_significance.json` | `scripts/run_ablations_and_significance.py` | The 25-epoch five-model comparison, Guided/Plain/Scratch ALNS trajectories with Wilcoxon and bootstrap tests, and a copy of the runtime benchmark |
| `matched_runtime_benchmark.json` | `scripts/rebenchmark_matched_latencies.py` | Interleaved per-instance runtimes (32 instances per test set, 8 CPU workers) |
| `alns10_comparison.json` | `scripts/compare_alns10.py` | Short-budget `ALNS@10` comparison across all 8 test regimes (1,050 graphs): flagship & 25-epoch baselines vs cold-start `Scratch@{10,15,20,25,30,40}`, crossover iterations, paired Wilcoxon tests, and latencies |
| `alns_budget_sweep.json` | `scripts/alns_budget_sweep.py` | Budget sweep at `@0, @10, @25, @50` on Uniform `N={32,50}` (`Scratch_Short50`, `Distance_BB2_Sim` distance-decay heuristic, 25-epoch models, and 50-epoch ARGUS-Global), including per-instance `per_graph` lists, paired Wilcoxon tests at each budget, and single-core interleaved latencies |
| `argus_global_results.png` | `scripts/train_multiscale.py` | Summary plot of the flagship run |

Smoke-test outputs (`*_smoke*`) are git-ignored.
