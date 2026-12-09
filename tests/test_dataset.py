"""Tests for curated RDKit molecule parsing, 3D conformers, and physical targets."""

from __future__ import annotations

import numpy as np

from mol_equivariant_pipeline.dataset import (
    CURATED_MOLECULES,
    build_conformer_dataset,
    compute_physical_targets,
    records_to_dataframe,
)
from mol_equivariant_pipeline.graphs import random_orthogonal_matrix


def test_curated_dataset_sanitization_and_descriptors() -> None:
    records, summary = build_conformer_dataset(seed=2026)

    assert len(records) == len(CURATED_MOLECULES) == 72
    assert summary["sanitization_failures"] == 0
    assert summary["conformer_failures"] == 0
    assert summary["unique_canonical_smiles"] == 72
    assert summary["num_families"] == 7
    assert summary["lipinski_compliant_count"] == 72

    df = records_to_dataframe(records)
    assert len(df) == 72
    assert (df["mol_wt"] > 40.0).all()
    assert (df["morgan_fp_bits"] > 0).all()
    assert np.isfinite(df["interaction_energy"].to_numpy()).all()
    assert np.isfinite(df["dipole_norm_debye"].to_numpy()).all()


def test_analytical_targets_exact_e3_symmetry() -> None:
    records, _ = build_conformer_dataset(molecules=CURATED_MOLECULES[:12], seed=2026)
    rng = np.random.default_rng(7)

    for rec in records:
        # Exact neutrality of partial charges guarantees translation-invariant dipole
        assert abs(float(np.sum(rec.partial_charges))) < 1e-12

        for proper in (True, False):
            rot = random_orthogonal_matrix(rng, proper=proper)
            trans = rng.uniform(-50.0, 50.0, size=(3,))
            pos_transformed = rec.positions @ rot.T + trans

            energy_rot, dipole_rot = compute_physical_targets(
                positions=pos_transformed,
                atomic_numbers=rec.atomic_numbers,
                partial_charges=rec.partial_charges,
                topological_distances=rec.topological_distances,
            )

            expected_dipole = rec.dipole_vector @ rot.T
            assert abs(energy_rot - rec.interaction_energy) < 1e-10
            assert float(np.max(np.abs(dipole_rot - expected_dipole))) < 1e-10
