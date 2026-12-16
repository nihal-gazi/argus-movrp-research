"""
DBSCAN Clustering Evaluation & Unsupervised Hyperparameter Selection for ARGUS-MOVRP (Exp 29).

Computes full CERN-ARGUS & clustering fidelity metrics on 8D latent embeddings:
  - TrackML Double Majority Score (Eq. 3 & Eq. 4) per cluster and overall
  - Hungarian-matched Cluster Precision, Recall, and F1 (Truck Spine & Drone Flights)
  - Incorrect-Edge Noise Rejection Rate (percentage of noise edges excluded from matched clusters)
  - Adjusted Rand Index (ARI), Normalized Mutual Information (NMI), and Cluster Purity
  - Latent Correct-vs-Incorrect Separation (mean KL gap & unsupervised 1-NN density AUROC)
"""

from typing import Dict, Any, Tuple, Sequence, Optional
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, roc_auc_score, average_precision_score, pairwise_distances
from scipy.optimize import linear_sum_assignment

from src.edge_cloud_dataset import LABEL_INCORRECT, LABEL_TRUCK, LABEL_DRONE


def run_dbscan_single(mu: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    """Runs unsupervised DBSCAN in R^D latent space; returns cluster IDs (-1 = noise)."""
    return DBSCAN(eps=float(eps), min_samples=int(min_samples), metric="euclidean").fit_predict(mu)


def evaluate_graph_clustering(
    pred_clusters: np.ndarray,
    true_labels: np.ndarray,
) -> Dict[str, Any]:
    """
    Evaluates one graph's DBSCAN prediction `pred_clusters` (values in {-1, 0, 1, ...})
    against ground-truth `true_labels` ({0=Incorrect, 1=Truck, 2=Drone}).
    """
    true_classes = (LABEL_TRUCK, LABEL_DRONE)
    raw_non_noise = pred_clusters >= 0
    non_noise_ids: list = []
    counts_by_class = None

    if raw_non_noise.any():
        valid_cids = pred_clusters[raw_non_noise]
        valid_lbls = true_labels[raw_non_noise]
        uniq_cids, inv_idx = np.unique(valid_cids, return_inverse=True)
        non_noise_ids = [int(c) for c in uniq_cids]
        k_clusters = len(non_noise_ids)
        counts_by_class = np.vstack([
            np.bincount(inv_idx[valid_lbls == cls_i], minlength=k_clusters)
            for cls_i in (LABEL_INCORRECT, LABEL_TRUCK, LABEL_DRONE)
        ])  # shape (3, K)
        p_sizes = counts_by_class.sum(axis=0)

    # 1. TrackML Double Majority Criterion (CERN ARGUS Eq. 3 & Eq. 4)
    # A true cluster T_true is reconstructed iff there exists a predicted cluster T_pred s.t.
    #   |T_true & T_pred| / |T_true| > 0.5  AND  |T_true & T_pred| / |T_pred| > 0.5
    dm_hits: Dict[int, float] = {}
    for cls_id in true_classes:
        t_size = int((true_labels == cls_id).sum())
        ok = 0.0
        if t_size > 0 and counts_by_class is not None:
            inter = counts_by_class[cls_id]
            if np.any((inter > 0.5 * t_size) & (inter > 0.5 * p_sizes)):
                ok = 1.0
        dm_hits[cls_id] = ok

    dm_overall = 0.5 * (dm_hits[LABEL_TRUCK] + dm_hits[LABEL_DRONE])

    # 2. Optimal 1-to-1 cluster matching (Hungarian on F1 score)
    best_stats: Dict[int, Dict[str, float]] = {
        cls_id: {"precision": 0.0, "recall": 0.0, "f1": 0.0, "matched_cid": -1}
        for cls_id in true_classes
    }
    matched_signal_mask = np.zeros_like(true_labels, dtype=bool)

    if counts_by_class is not None:
        t_sizes = np.array([max(1, int((true_labels == cls_id).sum())) for cls_id in true_classes], dtype=np.float64)[:, None]
        inter_mat = counts_by_class[list(true_classes), :].astype(np.float64)
        prec_mat = inter_mat / np.maximum(1.0, p_sizes[None, :].astype(np.float64))
        rec_mat = inter_mat / t_sizes
        denom = prec_mat + rec_mat
        f1_mat = np.where(denom > 0.0, 2.0 * prec_mat * rec_mat / np.maximum(1e-12, denom), 0.0)

        row_ind, col_ind = linear_sum_assignment(-f1_mat)
        for r_i, c_i in zip(row_ind, col_ind):
            cls_id = true_classes[r_i]
            cid = non_noise_ids[c_i]
            if f1_mat[r_i, c_i] > 0.0:
                best_stats[cls_id] = {
                    "precision": float(prec_mat[r_i, c_i]),
                    "recall": float(rec_mat[r_i, c_i]),
                    "f1": float(f1_mat[r_i, c_i]),
                    "matched_cid": int(cid),
                }
                matched_signal_mask |= (pred_clusters == cid)

    # 3. Signal (Truck U Drone) & Noise Rejection metrics
    true_sig = true_labels > 0
    true_noise = true_labels == LABEL_INCORRECT
    if matched_signal_mask.any():
        sig_inter = float(np.logical_and(true_sig, matched_signal_mask).sum())
        sig_prec = sig_inter / float(matched_signal_mask.sum())
        sig_rec = sig_inter / max(1.0, float(true_sig.sum()))
        sig_f1 = (2.0 * sig_prec * sig_rec / (sig_prec + sig_rec)) if (sig_prec + sig_rec) > 0.0 else 0.0
    else:
        sig_prec = sig_rec = sig_f1 = 0.0

    noise_mask_pred = pred_clusters == -1
    noise_rejection_raw = float(np.logical_and(true_noise, noise_mask_pred).sum()) / max(1.0, float(true_noise.sum()))
    noise_rejection_matched = float(np.logical_and(true_noise, ~matched_signal_mask).sum()) / max(1.0, float(true_noise.sum()))

    # 4. Unsupervised clustering quality metrics (ARI, NMI, non-noise Cluster Purity)
    ari = float(adjusted_rand_score(true_labels, pred_clusters))
    nmi = float(normalized_mutual_info_score(true_labels, pred_clusters))

    if counts_by_class is not None:
        purity = float(counts_by_class.max(axis=0).sum()) / float(raw_non_noise.sum())
    else:
        purity = 0.0

    # Overall pointwise matched accuracy across all M=992 edges (Noise=unmatched, Truck, Drone)
    pred_mapped = np.zeros_like(true_labels)
    for cls_id in true_classes:
        cid = best_stats[cls_id]["matched_cid"]
        if cid >= 0:
            pred_mapped[pred_clusters == cid] = cls_id
    overall_acc = float((pred_mapped == true_labels).mean())

    return {
        "double_majority": float(dm_overall),
        "dm_truck": float(dm_hits[LABEL_TRUCK]),
        "dm_drone": float(dm_hits[LABEL_DRONE]),
        "truck_precision": best_stats[LABEL_TRUCK]["precision"],
        "truck_recall": best_stats[LABEL_TRUCK]["recall"],
        "truck_f1": best_stats[LABEL_TRUCK]["f1"],
        "drone_precision": best_stats[LABEL_DRONE]["precision"],
        "drone_recall": best_stats[LABEL_DRONE]["recall"],
        "drone_f1": best_stats[LABEL_DRONE]["f1"],
        "signal_precision": float(sig_prec),
        "signal_recall": float(sig_rec),
        "signal_f1": float(sig_f1),
        "noise_rejection_raw": float(noise_rejection_raw),
        "noise_rejection_matched": float(noise_rejection_matched),
        "ari": float(ari),
        "nmi": float(nmi),
        "purity": float(purity),
        "overall_edge_acc": float(overall_acc),
        "num_clusters_found": float(len(non_noise_ids)),
        "truck_cid": best_stats[LABEL_TRUCK]["matched_cid"],
        "drone_cid": best_stats[LABEL_DRONE]["matched_cid"],
    }


def compute_latent_separation_auroc(
    mu: np.ndarray,
    log_sigma: np.ndarray,
    true_labels: np.ndarray,
    k_nn: int = 8,
) -> Dict[str, float]:
    """
    Computes unsupervised latent-space signal-vs-noise separability:
      1. k-NN density score (-mean dist to k nearest points in R^8) AUROC vs true signal {1, 2}.
      2. Negative mean Gaussian uncertainty (-mean sigma) AUROC vs true signal {1, 2}.
      3. Ground-truth symmetric Jeffreys KL distance between Incorrect points and nearest True cluster center.
    """
    y_bin = (true_labels > 0).astype(np.int64)
    dists = pairwise_distances(mu.astype(np.float32), metric="euclidean")
    np.fill_diagonal(dists, np.inf)
    k_eff = min(k_nn, mu.shape[0] - 1)
    kth_dists = np.partition(dists, k_eff, axis=1)[:, :k_eff].mean(axis=1)
    knn_score = -kth_dists  # Higher local density = closer neighbors = positive signal

    sig = np.exp(log_sigma)
    neg_sigma_score = -sig.mean(axis=-1)  # Tighter variance = positive signal

    try:
        auroc_knn = float(roc_auc_score(y_bin, knn_score))
    except ValueError:
        auroc_knn = 0.5
    try:
        auroc_sigma = float(roc_auc_score(y_bin, neg_sigma_score))
    except ValueError:
        auroc_sigma = 0.5

    # Exact symmetric Jeffreys KL separation (diagnostics only)
    var = np.exp(2.0 * log_sigma)
    centers = []
    for cls_id in (LABEL_TRUCK, LABEL_DRONE):
        m = true_labels == cls_id
        if np.any(m):
            centers.append((mu[m].mean(axis=0), np.maximum(var[m].mean(axis=0), 1e-4)))

    if centers and np.any(true_labels == LABEL_INCORRECT):
        m_n = true_labels == LABEL_INCORRECT
        mu_n, var_n = mu[m_n], var[m_n]
        kls_n = []
        for mc, vc in centers:
            diff2 = (mu_n - mc[None, :]) ** 2
            dj = 0.25 * np.sum((var_n + diff2) / vc[None, :] + (vc[None, :] + diff2) / var_n - 2.0, axis=-1)
            kls_n.append(dj)
        min_kl_incorrect = float(np.min(np.stack(kls_n, axis=-1), axis=-1).mean())
    else:
        min_kl_incorrect = 0.0

    # Intra-cluster Euclidean radius for positive clusters
    radii = []
    for cls_id in (LABEL_TRUCK, LABEL_DRONE):
        m = true_labels == cls_id
        if np.sum(m) > 1:
            c = mu[m].mean(axis=0, keepdims=True)
            radii.append(float(np.linalg.norm(mu[m] - c, axis=-1).mean()))
    intra_radius = float(np.mean(radii)) if radii else 0.0

    # Inter-cluster Euclidean center distance between Truck and Drone clusters
    if len(centers) == 2:
        inter_dist = float(np.linalg.norm(centers[0][0] - centers[1][0]))
    else:
        inter_dist = 0.0

    return {
        "auroc_knn_density": auroc_knn,
        "auroc_neg_sigma": auroc_sigma,
        "mean_kl_c2i": min_kl_incorrect,
        "intra_cluster_radius": intra_radius,
        "inter_cluster_dist": inter_dist,
    }


def evaluate_suite_dbscan(
    mu_all: np.ndarray,
    log_sigma_all: np.ndarray,
    labels_all: np.ndarray,
    eps: float,
    min_samples: int,
    compute_latent: bool = True,
    precomputed_dists: Optional[Sequence[np.ndarray]] = None,
) -> Dict[str, Any]:
    """Evaluates DBSCAN clustering and (optionally) latent geometry across all graphs in a split."""
    per_graph = []
    all_preds = []
    for g in range(mu_all.shape[0]):
        if precomputed_dists is not None:
            preds = DBSCAN(eps=float(eps), min_samples=int(min_samples), metric="precomputed").fit_predict(
                precomputed_dists[g]
            )
        else:
            preds = run_dbscan_single(mu_all[g], eps=eps, min_samples=min_samples)
        all_preds.append(preds)
        m_cl = evaluate_graph_clustering(preds, labels_all[g])
        if compute_latent:
            m_lat = compute_latent_separation_auroc(mu_all[g], log_sigma_all[g], labels_all[g])
            m_cl.update(m_lat)
        per_graph.append(m_cl)

    agg: Dict[str, Any] = {"eps": float(eps), "min_samples": int(min_samples)}
    keys = [
        k for k in per_graph[0].keys()
        if k not in ("truck_cid", "drone_cid")
    ]
    for k in keys:
        vals = [d[k] for d in per_graph]
        agg[f"{k}_mean"] = float(np.mean(vals))
        agg[f"{k}_std"] = float(np.std(vals))
    agg["per_graph_pred_clusters"] = np.stack(all_preds, axis=0)
    return agg


def tune_dbscan_on_val(
    mu_val: np.ndarray,
    log_sigma_val: np.ndarray,
    labels_val: np.ndarray,
    eps_grid: Sequence[float] = (0.15, 0.20, 0.25, 0.30, 0.35, 0.45, 0.60, 0.80, 1.05),
    min_samples_grid: Sequence[int] = (3, 4, 5, 6, 8),
) -> Tuple[float, int, Dict[str, Any]]:
    """
    Selects DBSCAN `(eps, min_samples)` strictly on the train-validation split (zero test leakage).
    Uses direct Euclidean KD-tree DBSCAN (`precomputed_dists=None`) to avoid O(G * M^2) RAM explosion at large N.
    """
    best_key = (-1.0, -1.0, -1.0)
    best_eps, best_ms = float(eps_grid[0]), int(min_samples_grid[0])

    for eps in eps_grid:
        for ms in min_samples_grid:
            res = evaluate_suite_dbscan(
                mu_val,
                log_sigma_val,
                labels_val,
                eps=eps,
                min_samples=ms,
                compute_latent=False,
                precomputed_dists=None,
            )
            mean_f1 = 0.5 * (res["truck_f1_mean"] + res["drone_f1_mean"])
            score_key = (
                round(res["double_majority_mean"], 6),
                round(mean_f1, 6),
                round(res["ari_mean"], 6),
            )
            if score_key > best_key:
                best_key = score_key
                best_eps = float(eps)
                best_ms = int(ms)

    best_res = evaluate_suite_dbscan(
        mu_val,
        log_sigma_val,
        labels_val,
        eps=best_eps,
        min_samples=best_ms,
        compute_latent=True,
        precomputed_dists=None,
    )
    return best_eps, best_ms, best_res


def compute_anchor_kl_ranking_metrics(
    mu_all: np.ndarray,
    log_sigma_all: np.ndarray,
    labels_all: np.ndarray,
    sigma_sol: float = 0.40,
) -> Dict[str, float]:
    """
    Computes per-class latent KL ranking AUROC and PR-AUC against the learned Gaussian
    Truck & Drone solution distributions (independent of DBSCAN epsilon).
    """
    a_t = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)[None, :]
    a_d = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)[None, :]
    v_sol = sigma_sol ** 2
    ls_sol = float(np.log(sigma_sol))

    au_t, ap_t, au_d, ap_d, au_s, ap_s = [], [], [], [], [], []
    for g in range(mu_all.shape[0]):
        mu = mu_all[g].astype(np.float64)
        ls = log_sigma_all[g].astype(np.float64)
        var_q = np.maximum(np.exp(2.0 * ls), 1e-6)
        lbl = labels_all[g]

        kl_t = 0.5 * np.sum((var_q + (a_t - mu) ** 2) / v_sol - 1.0 + 2.0 * (ls_sol - ls), axis=-1)
        kl_d = 0.5 * np.sum((var_q + (a_d - mu) ** 2) / v_sol - 1.0 + 2.0 * (ls_sol - ls), axis=-1)
        sc_t = -kl_t
        sc_d = -kl_d
        sc_sig = -np.minimum(kl_t, kl_d)

        yt = (lbl == LABEL_TRUCK).astype(np.int64)
        yd = (lbl == LABEL_DRONE).astype(np.int64)
        ys = (lbl > 0).astype(np.int64)
        if 0 < yt.sum() < len(yt):
            au_t.append(float(roc_auc_score(yt, sc_t)))
            ap_t.append(float(average_precision_score(yt, sc_t)))
        if 0 < yd.sum() < len(yd):
            au_d.append(float(roc_auc_score(yd, sc_d)))
            ap_d.append(float(average_precision_score(yd, sc_d)))
        if 0 < ys.sum() < len(ys):
            au_s.append(float(roc_auc_score(ys, sc_sig)))
            ap_s.append(float(average_precision_score(ys, sc_sig)))

    return {
        "anchor_kl_truck_auroc": float(np.mean(au_t)) if au_t else 0.5,
        "anchor_kl_truck_prauc": float(np.mean(ap_t)) if ap_t else 0.0,
        "anchor_kl_drone_auroc": float(np.mean(au_d)) if au_d else 0.5,
        "anchor_kl_drone_prauc": float(np.mean(ap_d)) if ap_d else 0.0,
        "anchor_kl_signal_auroc": float(np.mean(au_s)) if au_s else 0.5,
        "anchor_kl_signal_prauc": float(np.mean(ap_s)) if ap_s else 0.0,
    }
