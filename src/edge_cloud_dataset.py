"""
Edge Point-Cloud Dataset & Exact Ground-Truth Solution Label Extractor for Exp 29 (ARGUS-MOVRP).

Converts each N-node MOVRP instance (exp_18 format) into an unordered point cloud of all
M = N*(N - 1) directed candidate transitions (u -> v), labeled as:
  - 0: Incorrect / Noise Edge (~95.2% of cloud, "pile-up noise")
  - 1: True Truck Spine Edge (~1.5% of cloud)
  - 2: True Drone Flight Edge (l -> c or c -> r) (~3.3% of cloud)
"""

import os
from typing import Dict, Tuple, List, Optional, Set
import numpy as np
import torch
from torch.utils.data import Dataset


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_TRAIN_PT = os.path.join(REPO_ROOT, "data", "mdvrp_v3", "train", "scale_n32_train.pt")
DEFAULT_UNSEEN_PT = os.path.join(REPO_ROOT, "data", "mdvrp_v3", "test_unseen", "scale_n32_test_unseen.pt")

LABEL_INCORRECT = 0
LABEL_TRUCK = 1
LABEL_DRONE = 2


def extract_solution_edges_from_y0(y_0: np.ndarray) -> Tuple[List[int], List[Tuple[int, int, int]], Set[Tuple[int, int]], Set[Tuple[int, int]]]:
    """
    Reconstructs exact ground-truth truck tour, (launch, cust, rend) sorties,
    directed truck edge set, and directed drone edge set from exp_18's y_0 tensor (N, 3).
    """
    N = int(y_0.shape[0])
    truck_nodes = sorted([i for i in range(N) if float(y_0[i, 1]) < 0.5], key=lambda i: float(y_0[i, 0]))
    truck_edges: Set[Tuple[int, int]] = set(
        (int(truck_nodes[k]), int(truck_nodes[k + 1])) for k in range(len(truck_nodes) - 1)
    )

    drone_nodes = [i for i in range(N) if float(y_0[i, 1]) >= 0.5]
    sorties: List[Tuple[int, int, int]] = []
    drone_edges: Set[Tuple[int, int]] = set()
    for c in drone_nodes:
        r = int(round(float(y_0[c, 2]) * N))
        t_l = 2.0 * float(y_0[c, 0]) - float(y_0[r, 0])
        l = min(truck_nodes, key=lambda u: abs(float(y_0[u, 0]) - t_l))
        sorties.append((int(l), int(c), int(r)))
        drone_edges.add((int(l), int(c)))
        drone_edges.add((int(c), int(r)))

    overlap = truck_edges & drone_edges
    if overlap:
        raise ValueError(f"Unexpected overlap between truck and drone edges: {overlap}")
    return truck_nodes, sorties, truck_edges, drone_edges


def build_directed_edge_pairs(num_nodes: int) -> Tuple[np.ndarray, np.ndarray, Dict[Tuple[int, int], int]]:
    """Builds canonical directed edge index arrays (u, v) for all u != v."""
    us, vs = [], []
    pair_to_idx: Dict[Tuple[int, int], int] = {}
    idx = 0
    for u in range(num_nodes):
        for v in range(num_nodes):
            if u == v:
                continue
            us.append(u)
            vs.append(v)
            pair_to_idx[(u, v)] = idx
            idx += 1
    return np.asarray(us, dtype=np.int64), np.asarray(vs, dtype=np.int64), pair_to_idx


def extract_edge_cloud_tensors(
    node_all: torch.Tensor,
    pair_all: torch.Tensor,
    y0_all: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes raw 26-D invariant edge point clouds, 2D midpoints, and optional labels from batched tensors."""
    G, N, _ = node_all.shape
    u_arr, v_arr, pair_to_idx = build_directed_edge_pairs(N)
    u_t = torch.from_numpy(u_arr)
    v_t = torch.from_numpy(v_arr)
    M = len(u_arr)

    u_node = node_all[:, u_t, :]                # (G, M, 4)
    v_node = node_all[:, v_t, :]                # (G, M, 4)
    uv_pair = pair_all[:, u_t, v_t, :]          # (G, M, 5)

    depot_flags = torch.zeros((M, 4), dtype=torch.float32)
    depot_flags[:, 0] = (u_t == 0).float()
    depot_flags[:, 1] = (u_t == (N - 1)).float()
    depot_flags[:, 2] = (v_t == 0).float()
    depot_flags[:, 3] = (v_t == (N - 1)).float()
    depot_b = depot_flags.unsqueeze(0).expand(G, -1, -1)

    dist = pair_all[:, :, :, 0]  # (G, N, N)
    dist_ns = dist + torch.eye(N, dtype=torch.float32).unsqueeze(0) * 1e6
    min_out = dist_ns.min(dim=-1, keepdim=True).values.clamp(min=1e-4)
    min_in = dist_ns.min(dim=-2, keepdim=True).values.clamp(min=1e-4)
    rank_grid = torch.arange(N, dtype=torch.float32) / float(max(1, N - 1))
    out_rank = torch.zeros_like(dist).scatter_(
        -1, torch.argsort(dist_ns, dim=-1), rank_grid.view(1, 1, N).expand_as(dist)
    )
    in_rank = torch.zeros_like(dist).scatter_(
        -2, torch.argsort(dist_ns, dim=-2), rank_grid.view(1, N, 1).expand_as(dist)
    )
    depot_axis = node_all[:, -1, :2] - node_all[:, 0, :2]
    depot_axis = depot_axis / depot_axis.norm(dim=-1, keepdim=True).clamp(min=1e-4)
    flow_proj = ((v_node[:, :, :2] - u_node[:, :, :2]) * depot_axis.unsqueeze(1)).sum(dim=-1, keepdim=True)

    geom_extra = torch.cat(
        [
            out_rank[:, u_t, v_t].unsqueeze(-1),
            in_rank[:, u_t, v_t].unsqueeze(-1),
            (dist / min_out)[:, u_t, v_t].clamp(max=5.0).unsqueeze(-1),
            (dist / min_in)[:, u_t, v_t].clamp(max=5.0).unsqueeze(-1),
            flow_proj,
            dist[:, 0, u_t].unsqueeze(-1),
            dist[:, v_t, -1].unsqueeze(-1),
            (v_node[:, :, 3] > 0.5).float().unsqueeze(-1),
            (uv_pair[:, :, 2] <= 0.25).float().unsqueeze(-1),
        ],
        dim=-1,
    )  # (G, M, 9)

    raw_feats = torch.cat([u_node, v_node, uv_pair, depot_b, geom_extra], dim=-1)  # (G, M, 26)
    midpoints = 0.5 * (u_node[:, :, :2] + v_node[:, :, :2])  # (G, M, 2)

    labels = torch.zeros((G, M), dtype=torch.long)
    if y0_all is not None:
        for g in range(G):
            _, _, truck_edges, drone_edges = extract_solution_edges_from_y0(y0_all[g].numpy())
            for e_uv in truck_edges:
                labels[g, pair_to_idx[e_uv]] = LABEL_TRUCK
            for e_uv in drone_edges:
                labels[g, pair_to_idx[e_uv]] = LABEL_DRONE

    return raw_feats, midpoints, labels, u_t, v_t


def build_edge_point_cloud(
    node_f: np.ndarray,
    pair_f: np.ndarray,
    y_0: Optional[np.ndarray] = None,
    _u_arr: Optional[np.ndarray] = None,
    _v_arr: Optional[np.ndarray] = None,
    _pair_to_idx: Optional[Dict[Tuple[int, int], int]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single-instance NumPy wrapper around `extract_edge_cloud_tensors`."""
    n_t = torch.as_tensor(node_f, dtype=torch.float32).unsqueeze(0)
    p_t = torch.as_tensor(pair_f, dtype=torch.float32).unsqueeze(0)
    y_t = torch.as_tensor(y_0, dtype=torch.float32).unsqueeze(0) if y_0 is not None else None
    feats, mids, lbls, _, _ = extract_edge_cloud_tensors(n_t, p_t, y_t)
    return feats[0].numpy(), mids[0].numpy(), lbls[0].numpy()


class EdgeCloudMOVRPDataset(Dataset):
    """
    Precomputes normalized (M, 26) directed-edge point clouds, 2D midpoints (for sparse ablation),
    and 3-class labels (0=Incorrect, 1=Truck, 2=Drone) across all instances in a split.
    """

    def __init__(
        self,
        pt_path: str,
        indices: Optional[np.ndarray] = None,
        feat_mean: Optional[torch.Tensor] = None,
        feat_std: Optional[torch.Tensor] = None,
    ):
        raw = torch.load(pt_path, map_location="cpu", weights_only=False)
        node_all = raw["node_f"].float()   # (G, N, 4)
        pair_all = raw["pair_f"].float()   # (G, N, N, 5)
        y0_all = raw["y_0"].float()        # (G, N, 3)
        makespans = raw["makespans"].float()
        sortie_counts = raw["sorties"].int()

        if indices is not None:
            idx_t = torch.as_tensor(indices, dtype=torch.long)
            node_all = node_all[idx_t]
            pair_all = pair_all[idx_t]
            y0_all = y0_all[idx_t]
            makespans = makespans[idx_t]
            sortie_counts = sortie_counts[idx_t]

        _, N, _ = node_all.shape
        raw_feats, self.midpoints, labels, u_t, v_t = extract_edge_cloud_tensors(node_all, pair_all, y0_all)
        M = raw_feats.shape[1]

        if feat_mean is None or feat_std is None:
            flat = raw_feats.reshape(-1, raw_feats.shape[-1])
            self.feat_mean = flat.mean(dim=0)
            self.feat_std = flat.std(dim=0).clamp(min=1e-5)
            del flat
        else:
            self.feat_mean = feat_mean.clone()
            self.feat_std = feat_std.clone()

        raw_feats -= self.feat_mean
        raw_feats /= self.feat_std
        self.features = raw_feats
        self.labels = labels
        self.node_f = node_all
        self.pair_f = pair_all
        self.y_0 = y0_all
        self.makespans = makespans
        self.sortie_counts = sortie_counts
        self.edge_u = u_t
        self.edge_v = v_t
        self.num_nodes = N
        self.num_edges = M

    def __len__(self) -> int:
        return int(self.features.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "features": self.features[idx],
            "midpoints": self.midpoints[idx],
            "labels": self.labels[idx],
            "makespan": self.makespans[idx],
        }
