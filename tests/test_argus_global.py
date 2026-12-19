"""Unit tests for ARGUS-Global Encoder, KL Loss, DBSCAN Metrics & Causal MOVRP Decoders."""

import os
import sys
import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.edge_cloud_dataset import (
    build_directed_edge_pairs,
    build_edge_point_cloud,
    LABEL_INCORRECT,
    LABEL_TRUCK,
    LABEL_DRONE,
)
from src.argus_global_encoder import ARGUSPointCloudEncoder
from src.external_baselines import EdgeMLPClassifier, EdgeGATNet
from src.kl_loss import ProbabilisticKLClusterLoss, kl_diag_gaussian, sym_jeffreys_kl
from src.dbscan_eval import evaluate_graph_clustering, compute_latent_separation_auroc
from src.elsevier_dataset_gen import AirtightMultiDroneScheduler, solve_instance_worker
from src.elsevier_argus_pipeline import reconstruct_elsevier_instance, decode_dbscan_elsevier


def test_edge_point_cloud_schema_and_labels():
    rec = solve_instance_worker((0, 32, 12345, "uniform", 3, (20,)))
    u_arr, v_arr, p2i = build_directed_edge_pairs(32)
    feats, mids, labels = build_edge_point_cloud(rec["node_f"], rec["pair_f"], rec["y_0"], u_arr, v_arr, p2i)
    assert feats.shape == (992, 26)
    assert mids.shape == (992, 2)
    assert labels.shape == (992,)

    n_t = int((labels == LABEL_TRUCK).sum())
    n_d = int((labels == LABEL_DRONE).sum())
    n_0 = int((labels == LABEL_INCORRECT).sum())
    assert n_t >= 5 and n_d >= 2 and n_t + n_d + n_0 == 992


def test_global_vs_sparse_encoders_and_kl_loss():
    torch.manual_seed(7)
    B, M, Fin = 2, 64, 26
    feats = torch.randn(B, M, Fin)
    mids = torch.rand(B, M, 2)
    labels = torch.zeros(B, M, dtype=torch.long)
    labels[:, :6] = LABEL_TRUCK
    labels[:, 6:16] = LABEL_DRONE

    enc_global = ARGUSPointCloudEncoder(in_dim=Fin, d_model=32, nhead=4, num_layers=2, dim_feedforward=64, attention_mode="global")
    enc_sparse = ARGUSPointCloudEncoder(in_dim=Fin, d_model=32, nhead=4, num_layers=2, dim_feedforward=64, attention_mode="sparse", sparse_radius=0.15)
    enc_sparse.load_state_dict(enc_global.state_dict())

    enc_global.eval()
    enc_sparse.eval()
    mu_g, ls_g = enc_global(feats)
    mu_s, ls_s = enc_sparse(feats, midpoints=mids)
    assert mu_g.shape == (B, M, 8) and ls_g.shape == (B, M, 8)
    assert torch.all(ls_g >= -4.0 - 1e-6) and torch.all(ls_g <= 2.0 + 1e-6)
    assert not torch.allclose(mu_g, mu_s, atol=1e-4)

    z = torch.randn(4, 8)
    ls = torch.zeros(4, 8)
    assert torch.allclose(kl_diag_gaussian(z, ls, z, ls), torch.zeros(4), atol=1e-6)
    z2 = torch.randn(4, 8)
    assert torch.allclose(sym_jeffreys_kl(z, ls, z2, ls), sym_jeffreys_kl(z2, ls, z, ls), atol=1e-5)

    mu_cheat = torch.zeros(1, M, 8)
    ls_cheat = torch.zeros(1, M, 8)
    loss_fn = ProbabilisticKLClusterLoss()
    out_cheat = loss_fn(mu_cheat, ls_cheat, labels[:1])
    assert float(out_cheat["l_ce"]) > 0.5 and float(out_cheat["l_disp"]) > 0.2

    enc_global.train()
    mu_tr, ls_tr = enc_global(feats)
    out = loss_fn(mu_tr, ls_tr, labels)
    out["loss"].backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in enc_global.parameters())


def test_dbscan_metrics_and_causal_decoder():
    M = 120
    rng = np.random.default_rng(11)
    true_labels = np.zeros(M, dtype=np.int64)
    true_labels[:10] = LABEL_TRUCK
    true_labels[10:25] = LABEL_DRONE

    pred = np.full(M, -1, dtype=np.int64)
    pred[:10] = 5
    pred[10:25] = 2
    m = evaluate_graph_clustering(pred, true_labels)
    assert m["double_majority"] == 1.0
    assert m["truck_f1"] == 1.0 and m["drone_f1"] == 1.0
    assert m["noise_rejection_raw"] == 1.0
    assert abs(m["ari"] - 1.0) < 1e-6

    mu_syn = rng.normal(0.0, 2.0, size=(M, 8))
    mu_syn[:10] = rng.normal([3.0] * 8, 0.05, size=(10, 8))
    mu_syn[10:25] = rng.normal([-3.0] * 8, 0.05, size=(15, 8))
    ls_syn = np.zeros((M, 8))
    ls_syn[:25] = -1.6
    lat = compute_latent_separation_auroc(mu_syn, ls_syn, true_labels)
    assert lat["auroc_knn_density"] > 0.95

    rec = solve_instance_worker((0, 20, 4242, "uniform", 3, (20,)))
    u_arr, v_arr, p2i = build_directed_edge_pairs(20)
    _, _, labels_gt = build_edge_point_cloud(rec["node_f"], rec["pair_f"], rec["y_0"], u_arr, v_arr, p2i)
    inst = reconstruct_elsevier_instance(rec["node_f"], rec["pair_f"], idx=0)
    scheduler = AirtightMultiDroneScheduler(num_drones=3)
    oracle_pred = np.where(labels_gt == 1, 0, np.where(labels_gt == 2, 1, -1))
    sol = decode_dbscan_elsevier(inst, u_arr, v_arr, oracle_pred, scheduler, apply_2opt=False)
    assert sol["is_feasible"] and sol["makespan_min"] > 0.0


def test_external_baselines_forward_and_backward():
    torch.manual_seed(17)
    B, N = 2, 12
    M = N * (N - 1)
    feats = torch.randn(B, M, 26)
    labels = torch.zeros(B, M, dtype=torch.long)
    labels[:, :5] = LABEL_TRUCK
    labels[:, 5:12] = LABEL_DRONE

    for model in (
        EdgeMLPClassifier(in_dim=26, d_model=64, num_layers=2, mlp_ratio=2),
        EdgeGATNet(in_dim=26, d_model=32, nhead=4, num_layers=2),
    ):
        logits = model(feats)
        assert logits.shape == (B, M, 3)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 3), labels.reshape(-1))
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
