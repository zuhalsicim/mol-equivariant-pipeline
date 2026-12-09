"""Reproducible AnnData (.h5ad) single-cell perturbation QC and normalization ledger."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from scipy import linalg


def simulate_perturbation_anndata(
    n_cells: int = 600,
    n_genes: int = 200,
    n_low_count_outliers: int = 36,
    n_high_mito_outliers: int = 30,
    n_dead_genes: int = 14,
    n_mito_genes: int = 12,
    n_marker_genes: int = 15,
    seed: int = 2026,
) -> ad.AnnData:
    """Create a synthetic single-cell perturbation count matrix with planted QC failures.

    The dataset models a chemical perturbation screen (vehicle, compound_low, compound_high)
    across two experimental batches (batch_A, batch_B), with exact ground-truth labels
    for low-count droplets, high-mitochondrial stressed cells, and unexpressed genes.
    """
    rng = np.random.default_rng(seed)

    n_bg_genes = n_genes - n_mito_genes - n_marker_genes - n_dead_genes
    if n_bg_genes <= 0:
        raise ValueError("n_genes must exceed sum of mito, marker, and dead gene counts.")

    gene_names = (
        [f"MT-{i + 1:02d}" for i in range(n_mito_genes)]
        + [f"PERT-{i + 1:02d}" for i in range(n_marker_genes)]
        + [f"DEAD-{i + 1:02d}" for i in range(n_dead_genes)]
        + [f"GENE-{i + 1:03d}" for i in range(n_bg_genes)]
    )

    is_mito = np.array([g.startswith("MT-") for g in gene_names], dtype=bool)
    is_marker = np.array([g.startswith("PERT-") for g in gene_names], dtype=bool)
    is_dead = np.array([g.startswith("DEAD-") for g in gene_names], dtype=bool)
    is_bg = ~(is_mito | is_marker | is_dead)

    cell_ids = [f"CELL_{i + 1:04d}" for i in range(n_cells)]
    batches = np.where(np.arange(n_cells) % 2 == 0, "batch_A", "batch_B")
    treatments = np.array(
        [["vehicle", "compound_low", "compound_high"][i % 3] for i in range(n_cells)]
    )

    # Plant deterministic outlier indices
    low_count_idx = np.arange(0, n_low_count_outliers)
    high_mito_idx = np.arange(n_low_count_outliers, n_low_count_outliers + n_high_mito_outliers)
    planted_outlier_type = np.full(n_cells, "pass", dtype=object)
    planted_outlier_type[low_count_idx] = "low_count"
    planted_outlier_type[high_mito_idx] = "high_mito"
    planted_qc_outlier = planted_outlier_type != "pass"

    # Base gene expression rates per cell
    base_rates = np.zeros(n_genes, dtype=np.float64)
    base_rates[is_mito] = rng.uniform(4.0, 7.0, size=n_mito_genes)
    base_rates[is_marker] = rng.uniform(5.0, 9.0, size=n_marker_genes)
    base_rates[is_dead] = 0.002
    base_rates[is_bg] = rng.lognormal(mean=2.0, sigma=0.35, size=n_bg_genes)

    # Cell library-size scaling factor
    lib_scale = rng.lognormal(mean=0.0, sigma=0.2, size=(n_cells, 1))
    rate_matrix = lib_scale * base_rates[None, :]

    # Batch shift on background genes for batch_B (models technical library/plate shift)
    bg_indices = np.where(is_bg)[0]
    half_bg = len(bg_indices) // 2
    batch_b_mask = batches == "batch_B"
    rate_matrix[np.ix_(batch_b_mask, bg_indices[:half_bg])] *= 2.80
    rate_matrix[np.ix_(batch_b_mask, bg_indices[half_bg:])] *= 0.35

    # Perturbation response on PERT-* marker genes
    rate_matrix[np.ix_(treatments == "compound_low", np.where(is_marker)[0])] *= 2.5
    rate_matrix[np.ix_(treatments == "compound_high", np.where(is_marker)[0])] *= 6.5

    # Plant low-count / empty-droplet cells
    rate_matrix[low_count_idx, :] *= 0.04

    # Plant high-mitochondrial stressed cells (~35% mitochondrial fraction)
    rate_matrix[np.ix_(high_mito_idx, np.where(is_mito)[0])] *= 14.0
    rate_matrix[np.ix_(high_mito_idx, np.where(is_bg)[0])] *= 0.75

    counts = rng.poisson(rate_matrix).astype(np.float32)

    # Guarantee dead genes have at most 2 expressing cells
    for g_idx in np.where(is_dead)[0]:
        counts[:, g_idx] = 0.0
        n_active = int(rng.integers(0, 3))
        if n_active > 0:
            active_cells = rng.choice(n_cells, size=n_active, replace=False)
            counts[active_cells, g_idx] = 1.0

    obs = pd.DataFrame(
        {
            "batch": pd.Categorical(batches),
            "treatment": pd.Categorical(treatments),
            "planted_outlier_type": pd.Categorical(planted_outlier_type),
            "planted_qc_outlier": planted_qc_outlier,
        },
        index=pd.Index(cell_ids, name="cell_id"),
    )
    var = pd.DataFrame(
        {
            "is_mito": is_mito,
            "is_marker": is_marker,
            "planted_dead_gene": is_dead,
        },
        index=pd.Index(gene_names, name="gene_id"),
    )
    return ad.AnnData(X=counts, obs=obs, var=var)


def _deterministic_pca(
    matrix: np.ndarray,
    n_components: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute centered SVD-based PCA with deterministic sign alignment."""
    centered = matrix - np.mean(matrix, axis=0, keepdims=True)
    u, s, vt = linalg.svd(centered, full_matrices=False)
    k = min(n_components, vt.shape[0])
    # Deterministic sign convention: largest absolute entry in each loading is positive
    for j in range(k):
        pivot = int(np.argmax(np.abs(vt[j])))
        if vt[j, pivot] < 0.0:
            vt[j] *= -1.0
            u[:, j] *= -1.0
    scores = (u[:, :k] * s[:k]).astype(np.float32)
    components = vt[:k].T.astype(np.float32)  # [n_features, k]
    total_var = float(np.sum(s * s))
    var_ratio = ((s[:k] ** 2) / max(total_var, 1e-12)).astype(np.float64)
    return scores, components, var_ratio


def _categorical_r2(values: np.ndarray, labels: np.ndarray) -> float:
    """Compute R^2 (fraction of variance explained by categorical group means)."""
    y = np.asarray(values, dtype=np.float64)
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    if ss_tot <= 1e-12:
        return 0.0
    ss_between = 0.0
    for grp in np.unique(labels):
        mask = labels == grp
        grp_mean = float(np.mean(y[mask]))
        ss_between += float(np.sum(mask)) * (grp_mean - float(np.mean(y))) ** 2
    return float(ss_between / ss_tot)


def run_singlecell_qc_pipeline(
    output_h5ad: Path,
    min_counts: float = 250.0,
    min_genes: int = 40,
    max_pct_mito: float = 15.0,
    min_cells_per_gene: int = 5,
    target_sum: float = 10_000.0,
    n_top_hvg: int = 50,
    n_pcs: int = 10,
    seed: int = 2026,
) -> tuple[ad.AnnData, dict[str, Any]]:
    """Run QC filtering, normalization, log1p, HVG, batch-centered PCA, and .h5ad audit."""
    adata = simulate_perturbation_anndata(seed=seed)
    counts = np.asarray(adata.X, dtype=np.float64)
    mito_mask = adata.var["is_mito"].to_numpy(dtype=bool)

    # 1. Per-cell and per-gene QC metrics
    total_counts = np.sum(counts, axis=1)
    n_genes_by_counts = np.sum(counts > 0.0, axis=1)
    total_counts_mt = np.sum(counts[:, mito_mask], axis=1)
    pct_counts_mt = 100.0 * total_counts_mt / np.maximum(total_counts, 1.0)

    adata.obs["total_counts"] = total_counts.astype(np.float32)
    adata.obs["n_genes_by_counts"] = n_genes_by_counts.astype(np.int32)
    adata.obs["total_counts_mt"] = total_counts_mt.astype(np.float32)
    adata.obs["pct_counts_mt"] = pct_counts_mt.astype(np.float32)

    n_cells_by_counts = np.sum(counts > 0.0, axis=0)
    adata.var["n_cells_by_counts"] = n_cells_by_counts.astype(np.int32)
    adata.var["total_counts"] = np.sum(counts, axis=0).astype(np.float32)

    # 2. QC filter masks and recovery verification against planted ground truth
    cell_pass = (
        (total_counts >= min_counts)
        & (n_genes_by_counts >= min_genes)
        & (pct_counts_mt <= max_pct_mito)
    )
    detected_outliers = ~cell_pass
    planted_outliers = adata.obs["planted_qc_outlier"].to_numpy(dtype=bool)
    tp_cells = int(np.sum(detected_outliers & planted_outliers))
    fp_cells = int(np.sum(detected_outliers & ~planted_outliers))
    fn_cells = int(np.sum(~detected_outliers & planted_outliers))
    outlier_precision = float(tp_cells / max(tp_cells + fp_cells, 1))
    outlier_recall = float(tp_cells / max(tp_cells + fn_cells, 1))

    gene_pass = n_cells_by_counts >= min_cells_per_gene
    detected_dead = ~gene_pass
    planted_dead = adata.var["planted_dead_gene"].to_numpy(dtype=bool)
    dead_gene_recall = float(np.sum(detected_dead & planted_dead) / max(np.sum(planted_dead), 1))

    filtered = adata[cell_pass, gene_pass].copy()
    filtered.layers["raw_counts"] = np.asarray(filtered.X, dtype=np.float32).copy()

    # 3. Library-size normalization to target_sum
    raw_f = np.asarray(filtered.layers["raw_counts"], dtype=np.float64)
    cell_totals = np.sum(raw_f, axis=1, keepdims=True)
    normalized = (raw_f / cell_totals) * target_sum
    norm_row_sums = np.sum(normalized, axis=1)
    max_norm_sum_err = float(np.max(np.abs(norm_row_sums - target_sum)))
    filtered.layers["normalized"] = normalized.astype(np.float32)

    # 4. log1p variance-stabilizing transform
    log1p_mat = np.log1p(normalized).astype(np.float32)
    filtered.layers["log1p"] = log1p_mat.copy()
    filtered.X = log1p_mat.copy()

    # 5. Highly Variable Gene (HVG) selection by dispersion (variance / mean on normalized counts)
    gene_means = np.mean(normalized, axis=0)
    gene_vars = np.var(normalized, axis=0)
    dispersions = gene_vars / np.maximum(gene_means, 1e-8)
    filtered.var["means"] = gene_means.astype(np.float32)
    filtered.var["dispersions"] = dispersions.astype(np.float32)

    hvg_rank = np.argsort(-dispersions)
    hvg_mask = np.zeros(filtered.n_vars, dtype=bool)
    hvg_mask[hvg_rank[: min(n_top_hvg, filtered.n_vars)]] = True
    filtered.var["highly_variable"] = hvg_mask

    marker_mask_f = filtered.var["is_marker"].to_numpy(dtype=bool)
    markers_in_hvg = int(np.sum(hvg_mask & marker_mask_f))
    total_markers = int(np.sum(marker_mask_f))

    # 6. PCA before and after within-batch mean-centering on HVGs
    hvg_log = np.asarray(filtered.X[:, hvg_mask], dtype=np.float64)
    batches_f = filtered.obs["batch"].to_numpy(dtype=str)
    treatments_f = filtered.obs["treatment"].to_numpy(dtype=str)

    scores_raw, _, _ = _deterministic_pca(hvg_log, n_components=n_pcs)
    batch_r2_pc1_before = _categorical_r2(scores_raw[:, 0], batches_f)

    hvg_batch_centered = hvg_log.copy()
    for batch_label in np.unique(batches_f):
        bmask = batches_f == batch_label
        hvg_batch_centered[bmask] -= np.mean(hvg_batch_centered[bmask], axis=0, keepdims=True)

    scores_corr, pcs_hvg, var_ratio = _deterministic_pca(hvg_batch_centered, n_components=n_pcs)
    batch_r2_pc1_after = _categorical_r2(scores_corr[:, 0], batches_f)
    treatment_r2_pc1_after = _categorical_r2(scores_corr[:, 0], treatments_f)

    # Store full-var aligned PC loadings (0 for non-HVG genes)
    pcs_full = np.zeros((filtered.n_vars, pcs_hvg.shape[1]), dtype=np.float32)
    pcs_full[hvg_mask, :] = pcs_hvg
    filtered.obsm["X_pca"] = scores_corr
    filtered.varm["PCs"] = pcs_full
    filtered.uns["pca"] = {"variance_ratio": var_ratio.tolist()}

    # 7. Write .h5ad and verify bit-exact round-trip
    output_h5ad.parent.mkdir(parents=True, exist_ok=True)
    filtered.write_h5ad(output_h5ad)
    reloaded = ad.read_h5ad(output_h5ad)

    x_equal = bool(np.array_equal(np.asarray(filtered.X), np.asarray(reloaded.X)))
    raw_equal = bool(
        np.array_equal(
            np.asarray(filtered.layers["raw_counts"]),
            np.asarray(reloaded.layers["raw_counts"]),
        )
    )
    norm_equal = bool(
        np.array_equal(
            np.asarray(filtered.layers["normalized"]),
            np.asarray(reloaded.layers["normalized"]),
        )
    )
    pca_equal = bool(
        np.array_equal(
            np.asarray(filtered.obsm["X_pca"]),
            np.asarray(reloaded.obsm["X_pca"]),
        )
    )
    obs_equal = bool(filtered.obs.equals(reloaded.obs))
    var_equal = bool(filtered.var.equals(reloaded.var))
    roundtrip_bit_exact = (
        x_equal and raw_equal and norm_equal and pca_equal and obs_equal and var_equal
    )

    sha256 = hashlib.sha256(output_h5ad.read_bytes()).hexdigest()

    summary: dict[str, Any] = {
        "input_cells": int(adata.n_obs),
        "input_genes": int(adata.n_vars),
        "filtered_cells": int(filtered.n_obs),
        "filtered_genes": int(filtered.n_vars),
        "removed_cells": int(adata.n_obs - filtered.n_obs),
        "removed_genes": int(adata.n_vars - filtered.n_vars),
        "outlier_precision": round(outlier_precision, 6),
        "outlier_recall": round(outlier_recall, 6),
        "dead_gene_recall": round(dead_gene_recall, 6),
        "target_library_sum": float(target_sum),
        "max_library_norm_error": max_norm_sum_err,
        "num_hvg": int(np.sum(hvg_mask)),
        "perturbation_markers_in_hvg": markers_in_hvg,
        "total_perturbation_markers": total_markers,
        "pc1_variance_ratio": round(float(var_ratio[0]), 6),
        "batch_r2_pc1_before_centering": round(batch_r2_pc1_before, 6),
        "batch_r2_pc1_after_centering": round(batch_r2_pc1_after, 6),
        "treatment_r2_pc1_after_centering": round(treatment_r2_pc1_after, 6),
        "h5ad_roundtrip_bit_exact": roundtrip_bit_exact,
        "h5ad_sha256_prefix": sha256[:16],
    }
    return filtered, summary
