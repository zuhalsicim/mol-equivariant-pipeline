"""E(n)-Equivariant Graph Neural Network (EGNN) and non-equivariant baseline GNN."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.data import Batch, Data


def _segment_sum(src: torch.Tensor, index: torch.Tensor, num_segments: int) -> torch.Tensor:
    """Deterministic pure-PyTorch segment sum along dimension 0."""
    out = torch.zeros((num_segments, src.size(-1)), dtype=src.dtype, device=src.device)
    out.index_add_(0, index, src)
    return out


def _segment_mean(src: torch.Tensor, index: torch.Tensor, num_segments: int) -> torch.Tensor:
    """Deterministic pure-PyTorch segment mean along dimension 0."""
    sums = _segment_sum(src, index, num_segments)
    counts = torch.zeros((num_segments, 1), dtype=src.dtype, device=src.device)
    ones = torch.ones((index.size(0), 1), dtype=src.dtype, device=src.device)
    counts.index_add_(0, index, ones)
    return sums / counts.clamp_min(1.0)


def _get_batch_index(data: Data | Batch) -> tuple[torch.Tensor, int]:
    """Return per-node graph batch index tensor and number of graphs."""
    if hasattr(data, "batch") and data.batch is not None:
        batch = data.batch
        num_graphs = int(batch.max().item()) + 1
        return batch, num_graphs
    batch = torch.zeros(data.x.size(0), dtype=torch.long, device=data.x.device)
    return batch, 1


class EGNNLayer(nn.Module):
    """Single E(n)-Equivariant Graph Neural Network layer (Satorras et al., 2021)."""

    def __init__(self, hidden_dim: int, edge_dim: int) -> None:
        super().__init__()
        # Edge model takes [h_i, h_j, ||x_i - x_j||^2, 1/(||x_i - x_j|| + 1), edge_attr]
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim + 2 + edge_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        # Equivariant coordinate weight phi_x(m_ij) bounded by tanh for numerical stability
        self.coord_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1, bias=False),
        )
        # Initialize final coordinate projection near zero for smooth start
        nn.init.xavier_uniform_(self.coord_mlp[-1].weight, gain=0.01)

        # Invariant node update with residual connection
        self.node_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        h: torch.Tensor,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        src, dst = edge_index[0], edge_index[1]
        rel_x = x[dst] - x[src]  # [E, 3]
        dist_sq = torch.sum(rel_x * rel_x, dim=-1, keepdim=True)  # [E, 1]
        dist = torch.sqrt(dist_sq + 1e-12)
        inv_dist = 1.0 / (dist + 1.0)

        edge_input = torch.cat([h[dst], h[src], dist_sq, inv_dist, edge_attr], dim=-1)
        m_ij = self.edge_mlp(edge_input)

        # Equivariant coordinate update: x_i <- x_i + mean_j (x_i - x_j)/(d_ij + 1) * phi_x(m_ij)
        coord_weight = 0.5 * torch.tanh(self.coord_mlp(m_ij))
        coord_delta_ij = (rel_x / (dist + 1.0)) * coord_weight
        coord_delta = _segment_mean(coord_delta_ij, dst, x.size(0))
        x_next = x + coord_delta

        # Invariant node feature update
        agg_m = _segment_sum(m_ij, dst, h.size(0))
        h_next = self.norm(h + self.node_mlp(torch.cat([h, agg_m], dim=-1)))
        return h_next, x_next


class MolecularEGNN(nn.Module):
    """E(3)-invariant scalar energy and O(3)-equivariant 3D dipole predictor.

    Scalar readout: sum_i phi_E(h_i^(L)) (strictly E(3)-invariant).
    Vector readout: sum_i [tilde_q_i * (x_i^(0) - x_bar^(0)) + (x_i^(L) - x_i^(0))]
    where tilde_q_i are zero-sum invariant learned charges and (x_i^(L) - x_i^(0))
    are equivariant atomic polarization displacements.
    """

    def __init__(
        self,
        node_in_dim: int,
        edge_in_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 3,
    ) -> None:
        super().__init__()
        self.node_embed = nn.Sequential(
            nn.Linear(node_in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.layers = nn.ModuleList(
            [EGNNLayer(hidden_dim=hidden_dim, edge_dim=edge_in_dim) for _ in range(num_layers)]
        )
        self.energy_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.charge_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, data: Data | Batch) -> tuple[torch.Tensor, torch.Tensor]:
        batch, num_graphs = _get_batch_index(data)

        # Center coordinates per molecule: x_i - x_bar is strictly O(3)-equivariant
        # and eliminates float32 precision loss under large translations.
        centroids = _segment_mean(data.pos, batch, num_graphs)
        x0 = data.pos - centroids[batch]

        h = self.node_embed(data.x)
        x = x0
        for layer in self.layers:
            h, x = layer(h, x, data.edge_index, data.edge_attr)

        # Invariant scalar energy readout
        atom_energies = self.energy_head(h)
        energy = _segment_sum(atom_energies, batch, num_graphs).squeeze(-1)

        # Equivariant dipole readout: monopole (zero-sum learned charges) + induced dipole
        raw_q = self.charge_head(h)
        mean_q = _segment_mean(raw_q, batch, num_graphs)
        neutral_q = raw_q - mean_q[batch]
        atom_dipoles = neutral_q * x0 + (x - x0)
        dipole = _segment_sum(atom_dipoles, batch, num_graphs)
        return energy, dipole


class CoordinateGNNLayer(nn.Module):
    """Non-equivariant message passing layer using raw 3D coordinate vectors."""

    def __init__(self, hidden_dim: int, edge_dim: int) -> None:
        super().__init__()
        # Uses raw relative 3D coordinates (dx, dy, dz) directly instead of invariant distance
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim + 3 + edge_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        h: torch.Tensor,
        pos: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        rel_pos = pos[dst] - pos[src]
        m_ij = self.edge_mlp(torch.cat([h[dst], h[src], rel_pos, edge_attr], dim=-1))
        agg_m = _segment_sum(m_ij, dst, h.size(0))
        return self.norm(h + self.node_mlp(torch.cat([h, agg_m], dim=-1)))


class CoordinateGNNBaseline(nn.Module):
    """Non-equivariant raw-coordinate GNN baseline with matched capacity.

    Concatenates raw 3D coordinates into node embeddings and regresses scalar
    energy and 3D dipole components directly without geometric equivariance.
    """

    def __init__(
        self,
        node_in_dim: int,
        edge_in_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 3,
    ) -> None:
        super().__init__()
        self.node_embed = nn.Sequential(
            nn.Linear(node_in_dim + 3, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.layers = nn.ModuleList(
            [
                CoordinateGNNLayer(hidden_dim=hidden_dim, edge_dim=edge_in_dim)
                for _ in range(num_layers)
            ]
        )
        self.energy_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.dipole_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, data: Data | Batch) -> tuple[torch.Tensor, torch.Tensor]:
        batch, num_graphs = _get_batch_index(data)
        h = self.node_embed(torch.cat([data.x, data.pos], dim=-1))
        for layer in self.layers:
            h = layer(h, data.pos, data.edge_index, data.edge_attr)

        energy = _segment_sum(self.energy_head(h), batch, num_graphs).squeeze(-1)
        dipole = _segment_sum(self.dipole_head(h), batch, num_graphs)
        return energy, dipole
