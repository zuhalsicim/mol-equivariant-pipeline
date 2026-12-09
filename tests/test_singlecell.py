"""Tests for AnnData single-cell perturbation QC, normalization, PCA, and .h5ad round-trip."""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np

from mol_equivariant_pipeline.singlecell import run_singlecell_qc_pipeline


def test_singlecell_qc_and_bit_exact_h5ad_roundtrip(tmp_path: Path) -> None:
    h5ad_path = tmp_path / "perturbation_qc.h5ad"
    filtered, summary = run_singlecell_qc_pipeline(output_h5ad=h5ad_path, seed=2026)

    assert h5ad_path.exists()
    assert summary["input_cells"] == 600
    assert summary["input_genes"] == 200
    assert summary["outlier_precision"] == 1.0
    assert summary["outlier_recall"] == 1.0
    assert summary["dead_gene_recall"] == 1.0
    assert summary["max_library_norm_error"] < 1e-8
    assert summary["perturbation_markers_in_hvg"] == summary["total_perturbation_markers"] == 15

    # Batch centering removes batch variance on PC1 while surfacing treatment signal
    assert summary["batch_r2_pc1_before_centering"] > 0.5
    assert summary["batch_r2_pc1_after_centering"] < 1e-6
    assert summary["treatment_r2_pc1_after_centering"] > 0.5

    # Bit-exact .h5ad round-trip check
    assert summary["h5ad_roundtrip_bit_exact"] is True
    reloaded = ad.read_h5ad(h5ad_path)
    assert np.array_equal(np.asarray(filtered.X), np.asarray(reloaded.X))
    assert np.array_equal(
        np.asarray(filtered.layers["raw_counts"]),
        np.asarray(reloaded.layers["raw_counts"]),
    )
    assert np.array_equal(
        np.asarray(filtered.obsm["X_pca"]),
        np.asarray(reloaded.obsm["X_pca"]),
    )
    assert filtered.obs.equals(reloaded.obs)
    assert filtered.var.equals(reloaded.var)
