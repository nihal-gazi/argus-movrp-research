"""
Exports and prints all verified summary statistics from JSON result artifacts
for exact citation in paper/elsevier_argus_movrp LaTeX tables and prose.
"""

import os
import json

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PAPER_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
REPO_ROOT = os.path.abspath(os.path.join(PAPER_DIR, ".."))
EXP_DIR = REPO_ROOT
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
OUT_PATH = os.path.join(PAPER_DIR, "tables", "verified_tables_dump.txt")

def main() -> None:
    with open(os.path.join(RESULTS_DIR, "elsevier_argus_global_summary.json"), "r", encoding="utf-8") as f:
        s = json.load(f)
    with open(os.path.join(RESULTS_DIR, "elsevier_ablations_and_significance.json"), "r", encoding="utf-8") as f:
        a = json.load(f)

    lines = []
    def log(msg: str = "") -> None:
        lines.append(msg)
        print(msg)

    # 1. History checkpoints
    log("=== 1. TRAINING HISTORY MILESTONES ===")
    hist = s["history"]
    log(f"Epochs={len(hist)}, Sum ep_sec={sum(r['ep_sec'] for r in hist):.2f}s ({sum(r['ep_sec'] for r in hist)/60:.2f}m)")
    for r in hist:
        if r["epoch"] in (1, 10, 20, 30, 40, 50):
            vtr = r.get("val_truck_auroc", float("nan"))
            vdr = r.get("val_drone_auroc", float("nan"))
            vsig = r.get("val_signal_auroc", float("nan"))
            vl = r.get("val_loss", float("nan"))
            pf1 = r.get("probe_f1", float("nan"))
            pdm = r.get("probe_dm", float("nan"))
            pari = r.get("probe_ari", float("nan"))
            log(f"Ep {r['epoch']:2d}: lr={r['lr']:.5f} trL={r['train_loss']:.4f} ce={r['train_ce']:.4f} tight={r['train_tight']:.4f} disp={r['train_disp']:.4f} kl={r['train_kl_c2i']:.2f} | valL={vl:.4f} TrAU={vtr:.4f} DrAU={vdr:.4f} SigAU={vsig:.4f} pF1={pf1:.4f} pDM={pdm:.4f} pARI={pari:.4f}")

    # 2. Latent & DBSCAN across all 8 test splits
    log("\n=== 2. LATENT SEPARATION & DBSCAN METRICS ACROSS ALL 8 SPLITS ===")
    for sp in ["test_unseen_by_scale", "test_ood_clustered_by_scale"]:
        log(f"\n[{sp}]")
        for sc in sorted(s[sp].keys(), key=lambda x: int(x)):
            sd = s[sp][sc]
            rd = sd["clustering_random"]
            sh = sd["clustering_argus_shared_eps"]
            ps = sd["clustering_argus_per_scale_eps"]
            rt = sd["routing"]
            log(f"N={sc} (M={sd['num_edges']}, G={sd['num_graphs']}, gpu_ms={sd['gpu_infer_ms_per_graph']:.3f}):")
            log(f"  Rand(eps={rd['eps']},ms={rd['min_samples']}): TrAU={rd['anchor_kl_truck_auroc']:.4f} DrAU={rd['anchor_kl_drone_auroc']:.4f} SigAU={rd['anchor_kl_signal_auroc']:.4f} TrPR={rd['anchor_kl_truck_prauc']:.4f} DrPR={rd['anchor_kl_drone_prauc']:.4f} kNN={rd['auroc_knn_density_mean']:.4f} sigAU={rd['auroc_neg_sigma_mean']:.4f} KLgap={rd['mean_kl_c2i_mean']:.2f} ARI={rd['ari_mean']:+.4f} NMI={rd['nmi_mean']:.4f} Pur={rd['purity_mean']:.4f}")
            log(f"  ShDB(eps={sh['eps']},ms={sh['min_samples']}): ARI={sh['ari_mean']:+.4f} NMI={sh['nmi_mean']:.4f} Pur={sh['purity_mean']:.4f} Rej={sh['noise_rejection_matched_mean']:.4f} TrF1={sh['truck_f1_mean']:.4f} DrF1={sh['drone_f1_mean']:.4f} SigF1={sh['signal_f1_mean']:.4f} DM={sh['double_majority_mean']:.4f} Cnt={sh['num_clusters_found_mean']:.2f} ms={rt['argus_dbscan_shared_mean_min']:.2f}(+{rt['argus_dbscan_shared_gap_pct']:.2f}%)")
            log(f"  PsDB(eps={ps['eps']},ms={ps['min_samples']}): TrAU={ps['anchor_kl_truck_auroc']:.4f} DrAU={ps['anchor_kl_drone_auroc']:.4f} SigAU={ps['anchor_kl_signal_auroc']:.4f} TrPR={ps['anchor_kl_truck_prauc']:.4f} DrPR={ps['anchor_kl_drone_prauc']:.4f} kNN={ps['auroc_knn_density_mean']:.4f} sigAU={ps['auroc_neg_sigma_mean']:.4f} KLgap={ps['mean_kl_c2i_mean']:.2f} ARI={ps['ari_mean']:+.4f} NMI={ps['nmi_mean']:.4f} Pur={ps['purity_mean']:.4f} Rej={ps['noise_rejection_matched_mean']:.4f} TrF1={ps['truck_f1_mean']:.4f} DrF1={ps['drone_f1_mean']:.4f} SigF1={ps['signal_f1_mean']:.4f} DM={ps['double_majority_mean']:.4f} Cnt={ps['num_clusters_found_mean']:.2f} ms={rt['argus_dbscan_mean_min']:.2f}(+{rt['argus_dbscan_gap_pct']:.2f}%)")

    # 3. Controlled 3-way ablations full dump
    log("\n=== 3. CONTROLLED 25-EPOCH 3-WAY ABLATION ===")
    ab = a["ablations"]
    for m in ["ARGUS_Global_Matched", "ARGUS_Sparse_CERN", "BCE_Transformer_Global"]:
        md = ab[m]
        log(f"{m} (params={md['params']}, train_sec={md['train_sec']:.2f}):")
        for sp in ["test_unseen", "test_ood_clustered"]:
            for sc in sorted(md["splits"][sp].keys(), key=lambda x: int(x)):
                d = md["splits"][sp][sc]
                log(f"  {sp} N={sc}: TrAU={d['anchor_kl_truck_auroc']:.4f} TrPR={d['anchor_kl_truck_prauc']:.4f} DrAU={d['anchor_kl_drone_auroc']:.4f} DrPR={d['anchor_kl_drone_prauc']:.4f} SigAU={d['anchor_kl_signal_auroc']:.4f} ARI={d.get('ari_mean', float('nan')):.4f} KLgap={d.get('mean_kl_c2i_mean', float('nan')):.2f} BB2_1shot={d['makespan_mean_min']:.2f} (+{d['gap_vs_alns_pct']:.2f}%)")

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n[+] Exported verified table dump to {OUT_PATH}")

if __name__ == "__main__":
    main()
