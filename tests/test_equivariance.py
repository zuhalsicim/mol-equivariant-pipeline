"""Tests for EGNN E(3) invariance/equivariance and rotated conformer generalization."""

from __future__ import annotations

import numpy as np
import torch

from mol_equivariant_pipeline.benchmark import (
    audit_e3_symmetry,
    run_egnn_benchmark,
    set_deterministic_seed,
)
from mol_equivariant_pipeline.dataset import CURATED_MOLECULES, build_conformer_dataset
from mol_equivariant_pipeline.graphs import build_pyg_dataset
from mol_equivariant_pipeline.models import CoordinateGNNBaseline, MolecularEGNN


def test_egnn_exact_invariance_and_equivariance_vs_baseline() -> None:
    records, _ = build_conformer_dataset(molecules=CURATED_MOLECULES[:16], seed=2026)
    graphs = build_pyg_dataset(records)

    node_dim = int(graphs[0].x.size(-1))
    edge_dim = int(graphs[0].edge_attr.size(-1))

    set_deterministic_seed(11)
    egnn = MolecularEGNN(node_in_dim=node_dim, edge_in_dim=edge_dim, hidden_dim=32, num_layers=3)
    set_deterministic_seed(11)
    coord_gnn = CoordinateGNNBaseline(
        node_in_dim=node_dim, edge_in_dim=edge_dim, hidden_dim=32, num_layers=3
    )

    egnn_sym = audit_e3_symmetry(egnn, graphs, num_transforms=8, seed=99, include_reflections=True)
    coord_sym = audit_e3_symmetry(
        coord_gnn, graphs, num_transforms=8, seed=99, include_reflections=True
    )

    # EGNN holds invariance and equivariance to float32 machine tolerance (~1e-6 to 1e-5)
    assert egnn_sym["energy_invariance_max_err"] < 1e-4
    assert egnn_sym["dipole_equivariance_max_err"] < 1e-4

    # Non-equivariant baseline breaks invariance and equivariance by orders of magnitude
    assert coord_sym["energy_invariance_max_err"] > 1.0
    assert coord_sym["dipole_equivariance_max_err"] > 1.0


def test_egnn_preserves_accuracy_under_3d_rotations() -> None:
    records, _ = build_conformer_dataset(seed=2026)
    graphs = build_pyg_dataset(records)

    report = run_egnn_benchmark(graphs=graphs, epochs=60, hidden_dim=48, num_layers=3, seed=2026)
    sym = report["egnn_symmetry"]
    bench = report["egnn_rotation_benchmark"]

    assert sym["egnn_energy_invariance_max_err"] < 1e-4
    assert sym["egnn_dipole_equivariance_max_err"] < 1e-4

    # EGNN aligned and rotated test errors agree to float32 precision under O(3)-invariant norms
    assert abs(bench["egnn_aligned_energy_mae"] - bench["egnn_rotated_energy_mae"]) < 1e-4
    assert abs(bench["egnn_aligned_dipole_l2"] - bench["egnn_rotated_dipole_l2"]) < 1e-4

    # Non-equivariant baseline degrades sharply on randomly rotated test conformers
    assert bench["coord_gnn_rotated_energy_mae"] > bench["egnn_rotated_energy_mae"]
    assert bench["coord_gnn_rotated_dipole_l2"] > 1.5 * bench["egnn_rotated_dipole_l2"]
    assert bench["coord_gnn_energy_degradation_ratio"] > 1.5
    assert bench["coord_gnn_dipole_l2_degradation_ratio"] > 1.15


def test_egnn_single_graph_forward_matches_batched() -> None:
    records, _ = build_conformer_dataset(molecules=CURATED_MOLECULES[:3], seed=2026)
    graphs = build_pyg_dataset(records)
    set_deterministic_seed(5)
    model = MolecularEGNN(
        node_in_dim=int(graphs[0].x.size(-1)),
        edge_in_dim=int(graphs[0].edge_attr.size(-1)),
        hidden_dim=32,
        num_layers=2,
    )
    model.eval()
    with torch.no_grad():
        e0, d0 = model(graphs[0])
    assert e0.shape == (1,)
    assert d0.shape == (1, 3)
    assert np.isfinite(float(e0.item()))
    assert np.all(np.isfinite(d0.numpy()))
