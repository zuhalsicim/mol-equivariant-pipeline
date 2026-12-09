"""PyTorch Geometric graph builders and SE(3)/O(3) rigid transformation utilities."""

from __future__ import annotations

import numpy as np
import torch
from torch_geometric.data import Data

from mol_equivariant_pipeline.dataset import MoleculeRecord


def _bond_order_one_hot(bond_order: float) -> list[float]:
    """Encode edge bond type as [non_bonded, single, double, triple, aromatic]."""
    if bond_order == 0.0:
        return [1.0, 0.0, 0.0, 0.0, 0.0]
    if bond_order == 1.0:
        return [0.0, 1.0, 0.0, 0.0, 0.0]
    if bond_order == 2.0:
        return [0.0, 0.0, 1.0, 0.0, 0.0]
    if bond_order == 3.0:
        return [0.0, 0.0, 0.0, 1.0, 0.0]
    # 1.5 aromatic bond order in RDKit
    return [0.0, 0.0, 0.0, 0.0, 1.0]


def molecule_to_pyg_data(record: MoleculeRecord) -> Data:
    """Convert a MoleculeRecord into a complete directed PyTorch Geometric Data graph.

    Every ordered atom pair (i != j) carries covalent bond type and topological
    distance features so message passing sees both bonded structure and all
    non-bonded geometric pairs.
    """
    n = record.num_atoms
    src: list[int] = []
    dst: list[int] = []
    edge_feats: list[list[float]] = []

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            src.append(i)
            dst.append(j)
            bo = float(record.bond_orders[i, j])
            topo = float(record.topological_distances[i, j])
            is_12 = 1.0 if topo == 1.0 else 0.0
            is_13 = 1.0 if topo == 2.0 else 0.0
            is_14_plus = 1.0 if topo >= 3.0 else 0.0
            edge_feats.append(
                _bond_order_one_hot(bo) + [is_12, is_13, is_14_plus, 1.0 / max(topo, 1.0)]
            )

    edge_index = torch.tensor([src, dst], dtype=torch.long)
    edge_attr = torch.tensor(edge_feats, dtype=torch.float32)

    return Data(
        x=torch.tensor(record.atom_features, dtype=torch.float32),
        pos=torch.tensor(record.positions, dtype=torch.float32),
        edge_index=edge_index,
        edge_attr=edge_attr,
        y_energy=torch.tensor([record.interaction_energy], dtype=torch.float32),
        y_dipole=torch.tensor(record.dipole_vector, dtype=torch.float32).unsqueeze(0),
        name=record.name,
        family=record.family,
        canonical_smiles=record.canonical_smiles,
    )


def build_pyg_dataset(records: list[MoleculeRecord]) -> list[Data]:
    """Convert all MoleculeRecords into PyTorch Geometric Data graphs."""
    return [molecule_to_pyg_data(r) for r in records]


def random_orthogonal_matrix(
    rng: np.random.Generator,
    proper: bool = True,
) -> np.ndarray:
    """Sample a uniform Haar-distributed rotation R in SO(3) or reflection in O(3)."""
    mat = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(mat)
    # Enforce uniform Haar distribution via diagonal sign fix
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    q = q * signs
    det = np.linalg.det(q)
    if (proper and det < 0.0) or (not proper and det > 0.0):
        q[:, 0] *= -1.0
    return q.astype(np.float64)


def apply_rigid_transform(
    data: Data,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> Data:
    """Return a cloned PyG Data graph transformed by x' = x R^T + t and mu' = mu R^T."""
    rot_t = torch.tensor(rotation, dtype=torch.float32)
    trans_t = torch.tensor(translation, dtype=torch.float32)
    transformed = data.clone()
    transformed.pos = data.pos @ rot_t.T + trans_t
    if hasattr(data, "y_dipole") and data.y_dipole is not None:
        transformed.y_dipole = data.y_dipole @ rot_t.T
    return transformed
