"""
Multi-Scale ARGUS-Global Dataset Loader, Unified Causal Physics Decoders,
and Warm-Start ALNS Trajectory Evaluator for MD-VRP v3 (exp_29).

Fixes the physics parity gap between legacy `af3ddim` schedulers and `mdvrp_v3`
by routing all downstream decoding through `mdvrp_simulator.evaluate_schedule`
and `AirtightMultiDroneScheduler` (exact 0.00000m ground-truth match).
"""

import gc
import os
import math
import time
from typing import Dict, Any, List, Tuple, Optional, Sequence
import numpy as np
import torch

from src.edge_cloud_dataset import (
    EdgeCloudMOVRPDataset,
)
from src.mdvrp_simulator import (
    MOVRPInstance,
    AirtightMultiDroneScheduler,
    TrueALNSSolver,
    evaluate_schedule,
    remove_nodes_and_cascade_sorties,
    random_removal,
    worst_cost_removal,
    shaw_relatedness_removal,
    greedy_repair,
    regret_2_repair,
    apply_2opt_preserve_sorties,
)


ALL_TRAIN_SCALES: Tuple[int, ...] = (12, 20, 32, 50, 75, 100)
ALL_OOD_SCALES: Tuple[int, ...] = (32, 50)

# Safe per-scale GPU batch sizes calibrated for 16 GB VRAM under Global FlashAttention SDPA
DEFAULT_TRAIN_BATCH_SIZES: Dict[int, int] = {
    12: 64,
    20: 32,
    32: 32,
    50: 16,
    75: 8,
    100: 4,
}


def resolve_data_root(data_dir: str) -> str:
    """Resolves `<dir>`, `<dir>/mdvrp_v3` or the legacy `<dir>/elsevier_v3` dataset root."""
    cand_direct = os.path.abspath(data_dir)
    if os.path.exists(os.path.join(cand_direct, "train", "scale_n32_train.pt")):
        return cand_direct
    # `elsevier_v3` is the folder name used before the IEEE restructure; keep it working,
    # including when the default `data/mdvrp_v3` is requested but only `data/elsevier_v3` exists.
    if os.path.basename(cand_direct) == "mdvrp_v3":
        legacy = os.path.join(os.path.dirname(cand_direct), "elsevier_v3")
        if os.path.exists(os.path.join(legacy, "train", "scale_n32_train.pt")):
            return legacy
    for sub in ("mdvrp_v3", "elsevier_v3"):
        cand_nested = os.path.join(cand_direct, sub)
        if os.path.exists(os.path.join(cand_nested, "train", "scale_n32_train.pt")):
            return cand_nested
    raise FileNotFoundError(
        f"Could not find `train/scale_n32_train.pt` under {cand_direct}, "
        f"{os.path.join(cand_direct, 'mdvrp_v3')} or {os.path.join(cand_direct, 'elsevier_v3')}"
    )


def split_pt_path(root: str, split_name: str, scale_n: int) -> str:
    """Returns canonical `.pt` bundle path for a split and customer count `N`."""
    return os.path.join(root, split_name, f"scale_n{scale_n}_{split_name}.pt")


def compute_pooled_feature_stats(
    root: str,
    scales: Sequence[int] = ALL_TRAIN_SCALES,
    max_per_scale: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Streams each training scale one at a time to compute exact global feature mean and std
    over all directed edge points (`26` features), keeping peak setup RAM < 2.2 GB.
    """
    sum_x = torch.zeros(26, dtype=torch.float64)
    sum_x2 = torch.zeros(26, dtype=torch.float64)
    total_pts = 0

    for scale_n in scales:
        pt_path = split_pt_path(root, "train", scale_n)
        idx = None
        if max_per_scale is not None:
            raw_hdr = torch.load(pt_path, map_location="cpu", weights_only=False)
            g_avail = int(raw_hdr["node_f"].shape[0])
            del raw_hdr
            idx = np.arange(min(g_avail, max_per_scale))
        ds = EdgeCloudMOVRPDataset(pt_path, indices=idx)
        flat = ds.features.reshape(-1, 26)
        ds_std = ds.feat_std.double()
        ds_mean = ds.feat_mean.double()
        n_rows = int(flat.shape[0])
        chunk_rows = 500_000
        for start in range(0, n_rows, chunk_rows):
            rf = flat[start : start + chunk_rows].double() * ds_std + ds_mean
            sum_x += rf.sum(dim=0)
            sum_x2 += (rf * rf).sum(dim=0)
            del rf
        total_pts += n_rows
        del ds, flat
        gc.collect()

    mean = sum_x / float(max(1, total_pts))
    var = (sum_x2 / float(max(1, total_pts))) - mean.pow(2)
    std = torch.sqrt(var.clamp(min=1e-10))
    return mean.float(), std.float()


def load_multiscale_tensors(
    root: str,
    split_name: str,
    scales: Sequence[int],
    feat_mean: torch.Tensor,
    feat_std: torch.Tensor,
    keep_routing_metadata: bool = False,
    max_per_scale: Optional[int] = None,
) -> Dict[int, Dict[str, Any]]:
    """
    Loads and normalizes all scales for a split cleanly.
    When `keep_routing_metadata=False` (training), stores only compact `features` (float32)
    and `labels` (uint8) so all 15,000 train graphs occupy ~4.0 GB CPU RAM.
    """
    data: Dict[int, Dict[str, Any]] = {}
    for scale_n in scales:
        pt_path = split_pt_path(root, split_name, scale_n)
        raw = None
        idx = None
        if keep_routing_metadata or max_per_scale is not None:
            raw = torch.load(pt_path, map_location="cpu", weights_only=False)
            g_avail = int(raw["node_f"].shape[0])
            idx = np.arange(min(g_avail, max_per_scale)) if max_per_scale is not None else None
            if not keep_routing_metadata:
                del raw
                raw = None
        ds = EdgeCloudMOVRPDataset(pt_path, indices=idx, feat_mean=feat_mean, feat_std=feat_std)

        entry: Dict[str, Any] = {
            "features": ds.features.contiguous(),
            "labels": ds.labels.to(torch.uint8).contiguous(),
            "num_nodes": int(ds.num_nodes),
            "num_edges": int(ds.num_edges),
            "num_graphs": int(len(ds)),
        }
        if keep_routing_metadata and raw is not None:
            lim = len(ds)
            entry["node_f"] = ds.node_f.numpy()
            entry["pair_f"] = ds.pair_f.numpy()
            entry["makespans"] = ds.makespans.numpy().astype(np.float64)
            entry["truck_2opt_min"] = raw["truck_2opt_min"][:lim].numpy().astype(np.float64)
            entry["alns_latency_ms"] = raw["alns_latency_ms"][:lim].numpy().astype(np.float64)
            entry["truck_tours"] = raw["truck_tours"][:lim]
            entry["drone_sorties"] = raw["drone_sorties"][:lim]
            entry["edge_u"] = ds.edge_u.numpy()
            entry["edge_v"] = ds.edge_v.numpy()
            if "checkpoint_curves" in raw:
                entry["checkpoint_curves"] = {
                    int(k): {
                        "makespans": v["makespans_min"][:lim].numpy().astype(np.float64),
                        "latency_ms": v["latency_ms"][:lim].numpy().astype(np.float64),
                        "sorties": v["sorties"][:lim].numpy().astype(np.int64),
                    }
                    for k, v in raw["checkpoint_curves"].items()
                }
        data[int(scale_n)] = entry
        del raw, ds
        gc.collect()
    return data


@torch.no_grad()
def encode_scale_embeddings(
    model: torch.nn.Module,
    features: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Runs batched bfloat16/FP32 inference on CUDA and returns `(mu, log_sigma)` as float32 numpy arrays."""
    model.eval()
    mus, lvs = [], []
    use_amp = device.type == "cuda"
    for i in range(0, int(features.shape[0]), batch_size):
        xb = features[i : i + batch_size].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            mu, lv = model(xb)
        mus.append(mu.float().cpu().numpy())
        lvs.append(lv.float().cpu().numpy())
    if device.type == "cuda":
        torch.cuda.synchronize()
    return np.concatenate(mus, axis=0), np.concatenate(lvs, axis=0)


def reconstruct_instance(
    node_f: np.ndarray,
    pair_f: np.ndarray,
    idx: int = 0,
    name_prefix: str = "mdvrp",
) -> MOVRPInstance:
    """Reconstructs exact `mdvrp_simulator.MOVRPInstance` matching saved dataset physics to 0.00000m."""
    N = int(node_f.shape[0])
    return MOVRPInstance(
        name=f"{name_prefix}_n{N}_{idx}",
        num_nodes=N,
        coords=(node_f[:, 0:2] * 10000.0).astype(np.float32),
        demands_kg=(node_f[:, 2] * 5.0).astype(np.float32),
        drone_eligible=(node_f[:, 3] > 0.5).astype(bool),
        truck_travel_matrix=(pair_f[:, :, 1] * 3600.0).astype(np.float32),
        drone_travel_matrix=(pair_f[:, :, 2] * 3600.0).astype(np.float32),
        depot_idx=0,
        end_depot_idx=N - 1,
    )


def compute_kl_edge_posteriors(
    mu: np.ndarray,
    log_sigma: np.ndarray,
    sigma_sol: float = 0.40,
    tau: float = 4.0,
    bg_logit: float = -3.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes exact KL divergences and softmax edge class probabilities `(p_noise, p_truck, p_drone)`
    matching `ProbabilisticKLClusterLoss` for a single graph's `(M, 8)` Gaussian embeddings.
    """
    mu64 = mu.astype(np.float64)
    ls64 = log_sigma.astype(np.float64)
    var_q = np.maximum(np.exp(2.0 * ls64), 1e-6)
    v_sol = sigma_sol ** 2
    ls_sol = math.log(sigma_sol)

    a_t = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)[None, :]
    a_d = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)[None, :]

    kl_t = 0.5 * np.sum((var_q + (a_t - mu64) ** 2) / v_sol - 1.0 + 2.0 * (ls_sol - ls64), axis=-1)
    kl_d = 0.5 * np.sum((var_q + (a_d - mu64) ** 2) / v_sol - 1.0 + 2.0 * (ls_sol - ls64), axis=-1)

    logits = np.stack([np.full_like(kl_t, bg_logit), -kl_t / tau, -kl_d / tau], axis=-1)
    logits -= logits.max(axis=-1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=-1, keepdims=True)
    return probs[:, 0], probs[:, 1], probs[:, 2]


def _run_2opt_on_tour(tour: List[int], dist: List[List[float]], max_passes: int = 120) -> List[int]:
    """Standard fast Euclidean 2-Opt polish preserving depot endpoints."""
    tour = list(tour)
    improved = True
    it = 0
    while improved and it < max_passes:
        improved = False
        it += 1
        for i in range(1, len(tour) - 2):
            u0, u1 = tour[i - 1], tour[i]
            for j in range(i + 1, len(tour) - 1):
                v0, v1 = tour[j], tour[j + 1]
                if (dist[u0][v0] + dist[u1][v1]) < (dist[u0][u1] + dist[v0][v1]) - 1e-4:
                    tour[i : j + 1] = reversed(tour[i : j + 1])
                    improved = True
                    break
            if improved:
                break
    return tour


def _build_tour_and_promote(
    inst: MOVRPInstance,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    truck_edge_scores: np.ndarray,
    drone_edge_scores: np.ndarray,
    scheduler: AirtightMultiDroneScheduler,
    drone_thresh: float,
    apply_2opt: bool,
    algo_name: str,
    backbone_2opt: bool = False,
) -> Dict[str, Any]:
    """Constructs a feasible truck tour + drone sortie schedule from directed edge affinities."""
    N = inst.num_nodes
    depot = int(inst.depot_idx)
    end_depot = int(inst.end_depot_idx)
    dist = inst.get_dist_list()

    truck_mat = np.zeros((N, N), dtype=np.float64)
    drone_mat = np.zeros((N, N), dtype=np.float64)
    truck_mat[edge_u, edge_v] = truck_edge_scores
    drone_mat[edge_u, edge_v] = drone_edge_scores

    cust_drone_score = np.zeros(N, dtype=np.float64)
    for c in range(1, N - 1):
        if bool(inst.drone_eligible[c]) and float(inst.demands_kg[c]) <= scheduler.drone_cfg.max_payload_kg:
            in_sc = float(drone_mat[:, c].max())
            out_sc = float(drone_mat[c, :].max())
            cust_drone_score[c] = 0.5 * (in_sc + out_sc) + 0.5 * min(in_sc, out_sc)

    backbone_set = {c for c in range(1, N - 1) if cust_drone_score[c] < drone_thresh}
    if not backbone_set:
        backbone_set = set(range(1, N - 1))

    tour = [depot]
    unvis = set(backbone_set)
    curr = depot
    while unvis:
        nxt = max(unvis, key=lambda v: float(truck_mat[curr, v]) * 100.0 - float(dist[curr][v]) / 10000.0)
        tour.append(nxt)
        unvis.remove(nxt)
        curr = nxt
    tour.append(end_depot)

    if backbone_2opt:
        tour = _run_2opt_on_tour(tour, dist, max_passes=80)

    # Insert drone-flagged customers at cheapest detour spot before AirtightMultiDroneScheduler promotion
    drone_sorted = sorted(
        [c for c in range(1, N - 1) if c not in tour],
        key=lambda c: cust_drone_score[c],
        reverse=True,
    )
    for c in drone_sorted:
        best_pos = 1
        best_delta = float("inf")
        for pos in range(1, len(tour)):
            u, v = tour[pos - 1], tour[pos]
            delta = float(dist[u][c] + dist[c][v] - dist[u][v])
            if delta < best_delta:
                best_delta = delta
                best_pos = pos
        tour.insert(best_pos, c)

    if apply_2opt and not backbone_2opt:
        tour = _run_2opt_on_tour(tour, dist)

    ranked = []
    for pos in range(1, len(tour) - 1):
        c = tour[pos]
        if bool(inst.drone_eligible[c]) and float(inst.demands_kg[c]) <= scheduler.drone_cfg.max_payload_kg:
            u, v = tour[pos - 1], tour[pos + 1]
            d_save = float(dist[u][c] + dist[c][v] - dist[u][v]) / 10000.0
            ranked.append((cust_drone_score[c] * 10.0 + d_save, c))
    ranked.sort(reverse=True)
    return scheduler.promote_candidates(inst, tour, [c for _, c in ranked], algo_name=algo_name)


def decode_dbscan(
    inst: MOVRPInstance,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    pred_clusters: np.ndarray,
    scheduler: AirtightMultiDroneScheduler,
    apply_2opt: bool = False,
) -> Dict[str, Any]:
    """
    100% unsupervised DBSCAN cluster -> physical route decoder under `mdvrp_simulator` physics.
    Tests both role assignments over top-2 largest non-noise clusters using physical makespan.
    """
    non_noise = [int(c) for c in pred_clusters if int(c) >= 0]

    def _run_roles(tr_cid: int, dr_cid: int) -> Dict[str, Any]:
        t_sc = np.where(pred_clusters == tr_cid, 1.0, np.where(pred_clusters >= 0, 0.25, 0.0)) if tr_cid >= 0 else np.zeros_like(pred_clusters, dtype=np.float64)
        d_sc = np.where(pred_clusters == dr_cid, 1.0, 0.0) if dr_cid >= 0 else np.zeros_like(pred_clusters, dtype=np.float64)
        return _build_tour_and_promote(
            inst, edge_u, edge_v, t_sc, d_sc, scheduler,
            drone_thresh=0.75, apply_2opt=apply_2opt,
            algo_name="ARGUS-DBSCAN+2Opt" if apply_2opt else "ARGUS-DBSCAN",
        )

    if not non_noise:
        return _run_roles(-1, -1)

    vals, counts = np.unique(non_noise, return_counts=True)
    order = np.argsort(-counts)
    top_cids = [int(vals[i]) for i in order[:2]]
    if len(top_cids) == 1:
        return _run_roles(top_cids[0], -1)

    sol_a = _run_roles(top_cids[0], top_cids[1])
    sol_b = _run_roles(top_cids[1], top_cids[0])
    return sol_a if float(sol_a["makespan_sec"]) <= float(sol_b["makespan_sec"]) else sol_b


def decode_kl_guided(
    inst: MOVRPInstance,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    mu: np.ndarray,
    log_sigma: np.ndarray,
    scheduler: AirtightMultiDroneScheduler,
    apply_2opt: bool = True,
) -> Dict[str, Any]:
    """
    Fast 1-shot neural construction directly from calibrated KL anchor posteriors `(p_truck, p_drone)`.
    Preserves the ARGUS-separated Truck Backbone via `backbone_2opt=True` while also testing full 2-Opt.
    """
    _, p_truck, p_drone = compute_kl_edge_posteriors(mu, log_sigma)
    tag = "ARGUS-KL+2Opt" if apply_2opt else "ARGUS-KL"
    cands = [
        _build_tour_and_promote(
            inst, edge_u, edge_v, p_truck, p_drone, scheduler,
            drone_thresh=0.45, apply_2opt=apply_2opt, algo_name=tag, backbone_2opt=False,
        ),
        _build_tour_and_promote(
            inst, edge_u, edge_v, p_truck, p_drone, scheduler,
            drone_thresh=0.40, apply_2opt=apply_2opt, algo_name=tag, backbone_2opt=apply_2opt,
        ),
        _build_tour_and_promote(
            inst, edge_u, edge_v, p_truck, p_drone, scheduler,
            drone_thresh=0.60, apply_2opt=apply_2opt, algo_name=tag, backbone_2opt=apply_2opt,
        ),
    ]
    return min(cands, key=lambda s: float(s["makespan_sec"]))


def extract_launch_ordered_sorties(raw_sorties: Sequence[Any]) -> List[Dict[str, int]]:
    """
    Extracts `{cust_id, launch_id, rend_id}` dicts preserving true launch FIFO order (`t_launch_sec`).
    `evaluate_schedule` appends `ScheduledSortie` in rendezvous landing order, so re-sorting by
    `(t_launch_sec, l_idx, r_idx)` guarantees identical FIFO battery/hover scheduling upon replay.
    """
    items = list(raw_sorties)
    if items and not isinstance(items[0], dict) and hasattr(items[0], "t_launch_sec"):
        items.sort(key=lambda s: (float(s.t_launch_sec), int(s.l_idx), int(s.r_idx), int(s.cust_id)))
    return [
        {
            "cust_id": int(s["cust_id"] if isinstance(s, dict) else s.cust_id),
            "launch_id": int(s["launch_id"] if isinstance(s, dict) else s.launch_id),
            "rend_id": int(s["rend_id"] if isinstance(s, dict) else s.rend_id),
        }
        for s in items
    ]


def _current_removal_costs(
    instance: MOVRPInstance, tour: List[int], sorties: List[Dict[str, int]]
) -> Dict[int, float]:
    """Removal cost of every served customer in the current solution (same measure as worst-cost removal)."""
    dist = instance.get_dist_list()
    cost: Dict[int, float] = {}
    for idx in range(1, len(tour) - 1):
        c, u, v = tour[idx], tour[idx - 1], tour[idx + 1]
        cost[c] = max(1.0, dist[u][c] + dist[c][v] - dist[u][v])
    for s in sorties:
        c = int(s["cust_id"])
        cost[c] = max(1.0, 0.5 * (dist[int(s["launch_id"])][c] + dist[c][int(s["rend_id"])]))
    return cost


def kl_uncertainty_removal(
    instance: MOVRPInstance,
    tour: List[int],
    sorties: List[Dict[str, int]],
    num_remove: int,
    rng: np.random.Generator,
    p_tr: np.ndarray,
    p_dr: np.ndarray,
    sig_m: np.ndarray,
    power_p: float = 3.0,
    prior_weight: float = 1.0,
) -> Tuple[List[int], List[Dict[str, int]], List[int]]:
    """
    Uncertainty Prune Destroy Operator: targets customers on low-KL-confidence or high
    epistemic-uncertainty (`sigma_e`) incident edges before unpruned physical ALNS repair.

    `prior_weight` in [0, 1] blends the static encoder risk with the customer's removal cost in
    the *current* solution (detour saving for truck customers, half the sortie length for drone
    customers, normalized to [0, 1]). `prior_weight=1.0` reproduces the original static operator
    exactly, including its random-number consumption.
    """
    node_risk: List[Tuple[int, float]] = []
    for idx in range(1, len(tour) - 1):
        c, u, v = tour[idx], tour[idx - 1], tour[idx + 1]
        conf = 0.5 * (float(p_tr[u, c]) + float(p_tr[c, v]))
        unc = 0.5 * (float(sig_m[u, c]) + float(sig_m[c, v]))
        node_risk.append((c, (1.0 - conf) + 0.35 * unc))
    for s in sorties:
        c, l_id, r_id = int(s["cust_id"]), int(s["launch_id"]), int(s["rend_id"])
        conf = 0.5 * (float(p_dr[l_id, c]) + float(p_dr[c, r_id]))
        unc = 0.5 * (float(sig_m[l_id, c]) + float(sig_m[c, r_id]))
        node_risk.append((c, (1.0 - conf) + 0.35 * unc))
    if prior_weight < 1.0 and node_risk:
        cost = _current_removal_costs(instance, tour, sorties)
        c_max = max(cost.values()) if cost else 1.0
        r_max = max(r for _, r in node_risk) or 1.0
        w = float(np.clip(prior_weight, 0.0, 1.0))
        node_risk = [(c, w * (r / r_max) + (1.0 - w) * (cost.get(c, 0.0) / c_max)) for c, r in node_risk]
    node_risk.sort(key=lambda x: x[1], reverse=True)
    chosen, avail = [], [x[0] for x in node_risk]
    q = min(num_remove, len(avail))
    while len(chosen) < q and avail:
        idx = min(int((rng.random() ** power_p) * len(avail)), len(avail) - 1)
        chosen.append(avail.pop(idx))
    return remove_nodes_and_cascade_sorties(tour, sorties, chosen)


def _run_alns_loop(
    instance: MOVRPInstance,
    init_sol: Dict[str, Any],
    checkpoint_iterations: Sequence[int],
    seed: int,
    init_overhead_ms: float,
    uncert_fields: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    algo_prefix: str = "ARGUS+ALNS",
    guidance_tau: Optional[float] = None,
) -> Dict[int, Dict[str, Any]]:
    """
    Shared warm-start ALNS engine optionally augmented with ARGUS KL+sigma uncertainty destroy.

    `guidance_tau=None` keeps the static guidance used in the paper. With a value, the weight of
    the encoder prior in the uncertainty operator decays as exp(-it / guidance_tau), so the
    operator moves from the iteration-0 encoder scores toward current-solution removal costs.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(int(seed))
    solver = TrueALNSSolver(num_drones=3, iterations=max(checkpoint_iterations))

    curr_tour = [int(x) for x in init_sol["truck_tour"]]
    curr_sorties = extract_launch_ordered_sorties(init_sol["drone_sorties"])
    curr_sol = evaluate_schedule(
        instance, curr_tour, curr_sorties, solver.num_drones, solver.drone_cfg, solver.truck_cfg,
        algo_name=f"{algo_prefix}(0)", fast_eval=False,
    )
    curr_ms = float(curr_sol["makespan_sec"])
    best_tour, best_sorties, best_sol, best_ms = list(curr_tour), [dict(s) for s in curr_sorties], curr_sol, curr_ms

    target_set = set(int(x) for x in checkpoint_iterations)
    snapshots: Dict[int, Dict[str, Any]] = {}
    if 0 in target_set:
        s0 = dict(best_sol)
        s0["iterations"] = 0
        s0["total_latency_ms"] = init_overhead_ms + (time.perf_counter() - t0) * 1000.0
        snapshots[0] = s0

    max_iter = max(target_set) if target_set else 0
    if max_iter <= 0:
        return snapshots

    n_destroy = 4 if uncert_fields is not None else len(solver.DESTROY_NAMES)
    d_weights = np.array([1.0, 1.0, 1.0, 1.2], dtype=np.float64) if uncert_fields is not None else np.ones(n_destroy, dtype=np.float64)
    r_weights = np.ones(len(solver.REPAIR_NAMES), dtype=np.float64)
    d_scores, r_scores = np.zeros_like(d_weights), np.zeros_like(r_weights)
    d_counts, r_counts = np.zeros_like(d_weights), np.zeros_like(r_weights)
    temp = max(10.0, curr_ms * solver.start_temp_ratio)
    cooling_rate = (0.005) ** (1.0 / max(1, max_iter))
    n_cust = max(1, instance.num_customers)
    seen_hashes = set()

    for it in range(1, max_iter + 1):
        d_idx = int(rng.choice(n_destroy, p=d_weights / np.sum(d_weights)))
        r_idx = int(rng.choice(len(solver.REPAIR_NAMES), p=r_weights / np.sum(r_weights)))
        q_min = max(2, min(6, int(math.ceil(0.10 * n_cust))))
        q_max = max(q_min, min(12, int(math.ceil(0.25 * n_cust))))
        q = int(rng.integers(q_min, q_max + 1))

        if d_idx == 0:
            p_tour, p_sorties, removed = random_removal(instance, curr_tour, curr_sorties, q, rng)
        elif d_idx == 1:
            p_tour, p_sorties, removed = worst_cost_removal(instance, curr_tour, curr_sorties, q, rng)
        elif d_idx == 2:
            p_tour, p_sorties, removed = shaw_relatedness_removal(instance, curr_tour, curr_sorties, q, rng)
        else:
            p_tr, p_dr, sig_m = uncert_fields  # type: ignore[misc]
            w_prior = 1.0 if guidance_tau is None else math.exp(-float(it) / max(1e-6, float(guidance_tau)))
            p_tour, p_sorties, removed = kl_uncertainty_removal(
                instance, curr_tour, curr_sorties, q, rng, p_tr, p_dr, sig_m, prior_weight=w_prior
            )

        if r_idx == 0:
            new_tour, new_sorties = greedy_repair(instance, p_tour, p_sorties, removed, rng, solver.num_drones, solver.drone_cfg, solver.truck_cfg)
        else:
            new_tour, new_sorties = regret_2_repair(instance, p_tour, p_sorties, removed, rng, solver.num_drones, solver.drone_cfg, solver.truck_cfg)

        new_sol = evaluate_schedule(instance, new_tour, new_sorties, solver.num_drones, solver.drone_cfg, solver.truck_cfg, fast_eval=True)
        score = 0.0
        if new_sol["is_feasible"]:
            new_ms = float(new_sol["makespan_sec"])
            if new_ms < best_ms * 1.04:
                p_t, p_s = apply_2opt_preserve_sorties(instance, new_tour, new_sorties, solver.num_drones, solver.drone_cfg, solver.truck_cfg)
                if p_s["is_feasible"] and p_s["makespan_sec"] < new_ms:
                    new_tour = p_t
                    new_ms = float(p_s["makespan_sec"])

            sol_hash = (tuple(new_tour), tuple(sorted((s["cust_id"], s["launch_id"], s["rend_id"]) for s in new_sorties)))
            delta = new_ms - curr_ms
            if new_ms < best_ms - 1e-3:
                best_ms = new_ms
                best_tour = list(new_tour)
                best_sorties = [dict(s) for s in new_sorties]
                best_sol = evaluate_schedule(
                    instance, best_tour, best_sorties, solver.num_drones, solver.drone_cfg, solver.truck_cfg,
                    algo_name=f"{algo_prefix}(I={it})", fast_eval=False,
                )
                curr_ms, curr_tour, curr_sorties = new_ms, best_tour, best_sorties
                score = 33.0
            elif delta < -1e-3:
                curr_ms, curr_tour, curr_sorties = new_ms, list(new_tour), [dict(s) for s in new_sorties]
                score = 9.0 if sol_hash not in seen_hashes else 3.0
            elif temp > 1e-4 and rng.random() < math.exp(-delta / temp):
                curr_ms, curr_tour, curr_sorties = new_ms, list(new_tour), [dict(s) for s in new_sorties]
                score = 1.0 if sol_hash not in seen_hashes else 0.0
            seen_hashes.add(sol_hash)

        d_scores[d_idx] += score
        r_scores[r_idx] += score
        d_counts[d_idx] += 1
        r_counts[r_idx] += 1

        if it % solver.segment_len == 0:
            rho = solver.reaction_factor
            for k in range(len(d_weights)):
                if d_counts[k] > 0:
                    d_weights[k] = (1.0 - rho) * d_weights[k] + rho * (d_scores[k] / d_counts[k])
            for k in range(len(r_weights)):
                if r_counts[k] > 0:
                    r_weights[k] = (1.0 - rho) * r_weights[k] + rho * (r_scores[k] / r_counts[k])
            d_weights = np.maximum(d_weights, 0.1)
            r_weights = np.maximum(r_weights, 0.1)
            d_scores.fill(0.0)
            r_scores.fill(0.0)
            d_counts.fill(0.0)
            r_counts.fill(0.0)

        temp *= cooling_rate
        if it in target_set:
            snap = dict(best_sol)
            snap["iterations"] = it
            snap["total_latency_ms"] = init_overhead_ms + (time.perf_counter() - t0) * 1000.0
            snapshots[it] = snap

    return snapshots


def run_warmstart_alns_trajectory(
    instance: MOVRPInstance,
    init_sol: Dict[str, Any],
    checkpoint_iterations: Sequence[int] = (0, 50, 200, 300),
    seed: int = 42,
    init_overhead_ms: float = 0.0,
) -> Dict[int, Dict[str, Any]]:
    """Runs vanilla `TrueALNSSolver` warm-started from `init_sol` (isolating initialization benefit)."""
    return _run_alns_loop(
        instance, init_sol, checkpoint_iterations, seed, init_overhead_ms,
        uncert_fields=None, algo_prefix="ARGUS+PlainALNS",
    )


def run_argus_guided_alns(
    instance: MOVRPInstance,
    init_sol: Dict[str, Any],
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    mu: np.ndarray,
    log_sigma: np.ndarray,
    checkpoint_iterations: Sequence[int] = (0, 50, 100, 150, 200),
    seed: int = 42,
    init_overhead_ms: float = 0.0,
    guidance_tau: Optional[float] = None,
) -> Dict[int, Dict[str, Any]]:
    """
    Runs ARGUS-Guided ALNS: warm-started from Backbone-2Opt KL constructor + 4th probabilistic
    `kl_uncertainty_removal` destroy operator driven by Gaussian `(p_truck, p_drone, sigma_e)`.

    `guidance_tau` (iterations) enables adaptive guidance; see `_run_alns_loop`. None = static.
    """
    N = instance.num_nodes
    _, pt_v, pd_v = compute_kl_edge_posteriors(mu, log_sigma)
    sig_v = np.exp(log_sigma).mean(axis=-1)
    p_tr = np.zeros((N, N), dtype=np.float64)
    p_dr = np.zeros((N, N), dtype=np.float64)
    sig_m = np.zeros((N, N), dtype=np.float64)
    p_tr[edge_u, edge_v] = pt_v
    p_dr[edge_u, edge_v] = pd_v
    sig_m[edge_u, edge_v] = sig_v
    return _run_alns_loop(
        instance, init_sol, checkpoint_iterations, seed, init_overhead_ms,
        uncert_fields=(p_tr, p_dr, sig_m), algo_prefix="ARGUS-GuidedALNS", guidance_tau=guidance_tau,
    )
