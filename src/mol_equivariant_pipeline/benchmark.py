"""Symmetry audit and aligned-vs-rotated generalization benchmark for EGNN vs CoordGNN."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Batch, Data

from mol_equivariant_pipeline.graphs import apply_rigid_transform, random_orthogonal_matrix
from mol_equivariant_pipeline.models import CoordinateGNNBaseline, MolecularEGNN


def set_deterministic_seed(seed: int) -> None:
    """Fix PyTorch and NumPy RNG states for reproducible CPU runs."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def audit_e3_symmetry(
    model: nn.Module,
    graphs: list[Data],
    num_transforms: int = 8,
    seed: int = 123,
    include_reflections: bool = True,
) -> dict[str, float]:
    """Measure max scalar invariance error and vector equivariance error under E(3).

    Tests random proper rotations R in SO(3), optional improper reflections R in O(3)
    with det(R) = -1, and random translations t in R^3.
    """
    model.eval()
    rng = np.random.default_rng(seed)
    base_batch = Batch.from_data_list(graphs)

    with torch.no_grad():
        base_energy, base_dipole = model(base_batch)

    energy_errs: list[float] = []
    dipole_errs: list[float] = []

    for step in range(num_transforms):
        proper = not (include_reflections and (step % 2 == 1))
        rot = random_orthogonal_matrix(rng, proper=proper)
        trans = rng.uniform(-25.0, 25.0, size=(3,))

        transformed_graphs = [apply_rigid_transform(g, rot, trans) for g in graphs]
        rot_batch = Batch.from_data_list(transformed_graphs)
        rot_t = torch.tensor(rot, dtype=torch.float32)

        with torch.no_grad():
            rot_energy, rot_dipole = model(rot_batch)

        expected_dipole = base_dipole @ rot_t.T
        e_err = float(torch.max(torch.abs(rot_energy - base_energy)).item())
        d_err = float(torch.max(torch.abs(rot_dipole - expected_dipole)).item())
        energy_errs.append(e_err)
        dipole_errs.append(d_err)

    return {
        "energy_invariance_max_err": float(max(energy_errs)),
        "energy_invariance_mean_err": float(np.mean(energy_errs)),
        "dipole_equivariance_max_err": float(max(dipole_errs)),
        "dipole_equivariance_mean_err": float(np.mean(dipole_errs)),
    }


def _train_model(
    model: nn.Module,
    train_graphs: list[Data],
    epochs: int = 160,
    lr: float = 3e-3,
    batch_size: int = 16,
    seed: int = 42,
) -> None:
    """Train a molecular model on canonical (unrotated) training conformers."""
    set_deterministic_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.SmoothL1Loss(beta=0.5)

    # Compute target scales so scalar energy and 3D dipole contribute comparably
    energies = torch.cat([g.y_energy for g in train_graphs], dim=0)
    dipoles = torch.cat([g.y_dipole for g in train_graphs], dim=0)
    energy_scale = float(energies.std().clamp_min(1e-3).item())
    dipole_scale = float(dipoles.std().clamp_min(1e-3).item())

    rng = np.random.default_rng(seed)
    n = len(train_graphs)
    model.train()

    for _ in range(epochs):
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            batch = Batch.from_data_list([train_graphs[int(i)] for i in idx])
            optimizer.zero_grad()
            pred_e, pred_d = model(batch)
            loss_e = loss_fn(pred_e / energy_scale, batch.y_energy / energy_scale)
            loss_d = loss_fn(pred_d / dipole_scale, batch.y_dipole / dipole_scale)
            loss = loss_e + loss_d
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
        scheduler.step()


def _evaluate_model(model: nn.Module, graphs: list[Data]) -> dict[str, float]:
    """Evaluate energy MAE, dipole component MAE, and dipole vector L2 error."""
    model.eval()
    batch = Batch.from_data_list(graphs)
    with torch.no_grad():
        pred_e, pred_d = model(batch)
    energy_mae = float(torch.mean(torch.abs(pred_e - batch.y_energy)).item())
    dipole_mae = float(torch.mean(torch.abs(pred_d - batch.y_dipole)).item())
    dipole_l2 = float(torch.mean(torch.linalg.norm(pred_d - batch.y_dipole, dim=-1)).item())
    return {
        "energy_mae": energy_mae,
        "dipole_mae": dipole_mae,
        "dipole_l2": dipole_l2,
    }


def run_egnn_benchmark(
    graphs: list[Data],
    epochs: int = 160,
    hidden_dim: int = 64,
    num_layers: int = 3,
    seed: int = 2026,
) -> dict[str, Any]:
    """Train EGNN and CoordGNN on aligned split; audit symmetry and rotated held-out test MAE."""
    set_deterministic_seed(seed)
    rng = np.random.default_rng(seed)

    # Stratified-like deterministic split by index permutation (75% train, 25% test)
    indices = rng.permutation(len(graphs))
    split = int(0.75 * len(graphs))
    train_graphs = [graphs[int(i)] for i in indices[:split]]
    test_graphs = [graphs[int(i)] for i in indices[split:]]

    node_dim = int(graphs[0].x.size(-1))
    edge_dim = int(graphs[0].edge_attr.size(-1))

    set_deterministic_seed(seed)
    egnn = MolecularEGNN(
        node_in_dim=node_dim,
        edge_in_dim=edge_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
    )
    set_deterministic_seed(seed)
    coord_gnn = CoordinateGNNBaseline(
        node_in_dim=node_dim,
        edge_in_dim=edge_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
    )

    _train_model(egnn, train_graphs, epochs=epochs, seed=seed)
    _train_model(coord_gnn, train_graphs, epochs=epochs, seed=seed)

    # Exact symmetry audit on held-out test graphs (SO(3), O(3) reflections, translations)
    egnn_sym = audit_e3_symmetry(egnn, test_graphs, num_transforms=10, seed=seed + 1)
    coord_sym = audit_e3_symmetry(coord_gnn, test_graphs, num_transforms=10, seed=seed + 1)

    # Evaluate on aligned held-out test graphs
    egnn_aligned = _evaluate_model(egnn, test_graphs)
    coord_aligned = _evaluate_model(coord_gnn, test_graphs)

    # Evaluate on randomly rotated + translated held-out test conformers (averaged over 5 draws)
    rot_rng = np.random.default_rng(seed + 99)
    egnn_rot_runs: list[dict[str, float]] = []
    coord_rot_runs: list[dict[str, float]] = []
    for _ in range(5):
        rotated_test = [
            apply_rigid_transform(
                g,
                rotation=random_orthogonal_matrix(rot_rng, proper=True),
                translation=rot_rng.uniform(-10.0, 10.0, size=(3,)),
            )
            for g in test_graphs
        ]
        egnn_rot_runs.append(_evaluate_model(egnn, rotated_test))
        coord_rot_runs.append(_evaluate_model(coord_gnn, rotated_test))

    egnn_rot = {
        k: float(np.mean([r[k] for r in egnn_rot_runs])) for k in egnn_rot_runs[0]
    }
    coord_rot = {
        k: float(np.mean([r[k] for r in coord_rot_runs])) for k in coord_rot_runs[0]
    }

    egnn_params = sum(p.numel() for p in egnn.parameters())
    coord_params = sum(p.numel() for p in coord_gnn.parameters())

    return {
        "config": {
            "num_train": len(train_graphs),
            "num_test": len(test_graphs),
            "epochs": epochs,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "egnn_parameters": int(egnn_params),
            "coord_gnn_parameters": int(coord_params),
            "seed": seed,
        },
        "egnn_symmetry": {
            "egnn_energy_invariance_max_err": egnn_sym["energy_invariance_max_err"],
            "egnn_dipole_equivariance_max_err": egnn_sym["dipole_equivariance_max_err"],
            "coord_gnn_energy_invariance_max_err": coord_sym["energy_invariance_max_err"],
            "coord_gnn_dipole_equivariance_max_err": coord_sym["dipole_equivariance_max_err"],
        },
        "egnn_rotation_benchmark": {
            "egnn_aligned_energy_mae": round(egnn_aligned["energy_mae"], 6),
            "egnn_rotated_energy_mae": round(egnn_rot["energy_mae"], 6),
            "egnn_aligned_dipole_l2": round(egnn_aligned["dipole_l2"], 6),
            "egnn_rotated_dipole_l2": round(egnn_rot["dipole_l2"], 6),
            "egnn_aligned_dipole_mae": round(egnn_aligned["dipole_mae"], 6),
            "egnn_rotated_dipole_mae": round(egnn_rot["dipole_mae"], 6),
            "coord_gnn_aligned_energy_mae": round(coord_aligned["energy_mae"], 6),
            "coord_gnn_rotated_energy_mae": round(coord_rot["energy_mae"], 6),
            "coord_gnn_aligned_dipole_l2": round(coord_aligned["dipole_l2"], 6),
            "coord_gnn_rotated_dipole_l2": round(coord_rot["dipole_l2"], 6),
            "coord_gnn_aligned_dipole_mae": round(coord_aligned["dipole_mae"], 6),
            "coord_gnn_rotated_dipole_mae": round(coord_rot["dipole_mae"], 6),
            "coord_gnn_energy_degradation_ratio": round(
                coord_rot["energy_mae"] / max(coord_aligned["energy_mae"], 1e-8), 3
            ),
            "coord_gnn_dipole_l2_degradation_ratio": round(
                coord_rot["dipole_l2"] / max(coord_aligned["dipole_l2"], 1e-8), 3
            ),
        },
    }
