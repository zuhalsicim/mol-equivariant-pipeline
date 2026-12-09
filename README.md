# mol-equivariant-pipeline

A reproducible scientific computing pipeline combining RDKit 3D conformer generation, an E(3)-equivariant graph neural network (EGNN) symmetry and rotation benchmark in PyTorch Geometric, an AnnData single-cell perturbation QC ledger, and a Snakemake workflow.

## What This Repository Tests

Molecular properties obey exact Euclidean symmetries in 3D space. Under any orthogonal rotation or reflection $R \in O(3)$ and translation $t \in \mathbb{R}^3$, a molecule's scalar interaction energy stays unchanged ($E(Rx + t) = E(x)$), and its electric dipole vector rotates with the coordinates ($\mu(Rx + t) = R \mu(x)$) when partial charges sum to zero.

When a neural network takes raw 3D coordinates directly into its message-passing layers, it can fit canonical conformer orientations well on a standard test split while failing badly as soon as held-out molecules are rotated or translated. This repository measures that failure mode directly and pairs the molecular benchmark with a reproducible AnnData single-cell perturbation QC pipeline chained inside Snakemake.

## Pipeline Architecture

The Snakemake DAG in [workflow/Snakefile](workflow/Snakefile) runs four stages to produce [results/verification_summary.json](results/verification_summary.json):

1. **Cheminformatics and 3D conformers (`build_conformers`)**
   - Parses 72 curated small organic molecules across 7 chemical families (alkanes, oxygenated compounds, acyl/amine scaffolds, aromatics, heterocycles, amino acids, and drug-like small molecules) in [src/mol_equivariant_pipeline/dataset.py](src/mol_equivariant_pipeline/dataset.py).
   - Verifies RDKit sanitization, canonical SMILES uniqueness, Lipinski descriptors (`MolWt`, `MolLogP`, `TPSA`, H-bond donors/acceptors, rotatable bonds), and 2048-bit radius-2 Morgan fingerprints.
   - Generates deterministic 3D conformers with `ETKDGv3` and optimizes geometries with `MMFF94`.
   - Computes exact analytical physical targets from zero-sum neutralized Gasteiger partial charges and MMFF-optimized 3D coordinates: a non-bonded screened Coulomb plus soft-core 12-6 Lennard-Jones interaction energy (E(3)-invariant scalar) and an electric dipole vector in Debye (O(3)-equivariant, translation-invariant 3D vector).

2. **E(3)-equivariant GNN audit (`audit_egnn`)**
   - Converts 3D conformers into complete directed PyTorch Geometric `Data` graphs in [src/mol_equivariant_pipeline/graphs.py](src/mol_equivariant_pipeline/graphs.py).
   - Compares `MolecularEGNN` (Satorras et al. radial distance message passing, equivariant coordinate updates, invariant energy readout, and neutral-charge plus induced-dipole vector readout) against `CoordinateGNNBaseline` (a capacity-matched GNN operating directly on raw 3D coordinates) in [src/mol_equivariant_pipeline/models.py](src/mol_equivariant_pipeline/models.py).
   - Audits both models under 10 random rigid transformations (proper rotations in $SO(3)$, reflections in $O(3)$, and translations in $[-25, 25]^3$) and compares aligned vs randomly rotated held-out test conformers in [src/mol_equivariant_pipeline/benchmark.py](src/mol_equivariant_pipeline/benchmark.py).

3. **Single-cell perturbation QC and `.h5ad` ledger (`run_singlecell_qc`)**
   - Generates a deterministic 600-cell by 200-gene synthetic single-cell perturbation count matrix across two experimental batches and three compound dose levels (`vehicle`, `compound_low`, `compound_high`) with planted empty-droplet cells, high-mitochondrial stressed cells, and unexpressed genes in [src/mol_equivariant_pipeline/singlecell.py](src/mol_equivariant_pipeline/singlecell.py).
   - Filters outliers, normalizes library sizes to 10,000 counts per cell, applies `log1p`, selects the top 50 highly variable genes by dispersion, performs within-batch centering and deterministic SVD PCA, and verifies bit-exact `.h5ad` round-trip serialization.

4. **Verification ledger (`summarize_verification`)**
   - Aggregates all stage reports into [results/verification_summary.json](results/verification_summary.json).

## Verified Results

All numbers below come directly from executing `snakemake --snakefile workflow/Snakefile --cores 1 --forceall` with seed `2026` (recorded in [results/verification_summary.json](results/verification_summary.json)).

### RDKit Conformer Dataset

| Metric | Verified Value |
| :--- | ---: |
| Curated molecules / unique canonical SMILES | 72 / 72 |
| Chemical families | 7 |
| Sanitization failures / conformer failures | 0 / 0 |
| MMFF94 converged conformers | 72 / 72 |
| Lipinski-compliant molecules | 72 / 72 |
| Mean atoms per conformer (explicit H) | 15.681 |
| Mean molecular weight (Da) / MolLogP / TPSA | 103.083 / 0.967 / 30.349 |
| Mean pairwise Morgan Tanimoto similarity | 0.0928 |
| Analytical energy range | -0.9285 to 1.5076 |
| Mean dipole magnitude (Debye) | 1.2660 |

### E(3) Symmetry Audit and Rotated Conformer Generalization

Trained for 120 epochs on 54 canonical training molecules (`hidden_dim=64`, `num_layers=3`) and evaluated on 18 held-out test molecules (averaged over 5 random $SO(3)$ rotation and translation draws):

| Metric | MolecularEGNN (103,426 params) | CoordinateGNNBaseline (91,268 params) |
| :--- | ---: | ---: |
| Energy invariance max error under $O(3)$ + translation | 2.98e-07 | 6.022175 |
| Dipole equivariance max error under $O(3)$ + translation | 2.62e-06 | 8.287882 |
| Aligned test energy MAE | 0.269628 | 0.177807 |
| Rotated + translated test energy MAE | 0.269628 | 1.433572 |
| Energy degradation ratio (rotated / aligned) | 1.000x | 8.063x |
| Aligned test dipole L2 error (Debye) | 0.718041 | 0.965076 |
| Rotated + translated test dipole L2 error (Debye) | 0.718042 | 4.402609 |
| Dipole L2 degradation ratio (rotated / aligned) | 1.000x | 4.562x |

On canonical aligned conformers, the raw-coordinate baseline reaches a lower energy MAE (`0.177807` vs `0.269628`), which can mask its lack of geometric symmetry. Under random 3D rotations and translations of the same held-out conformers, the baseline degrades by `8.063x` on energy MAE and `4.562x` on dipole L2 error, while the EGNN preserves identical accuracy to float32 precision.

### AnnData Single-Cell Perturbation QC Ledger

| Metric | Verified Value |
| :--- | ---: |
| Input matrix | 600 cells x 200 genes |
| Filtered matrix | 534 cells x 186 genes (66 cells, 14 genes removed) |
| Planted cell outlier precision / recall | 1.000000 / 1.000000 |
| Planted unexpressed gene recall | 1.000000 |
| Max library-size normalization error (target 10,000) | 3.64e-12 |
| Perturbation marker recovery in top 50 HVGs | 15 / 15 |
| Batch $R^2$ on PC1 before / after batch centering | 0.982800 / 0.000000 |
| Treatment $R^2$ on PC1 after batch centering | 0.985572 (PC1 variance ratio 0.440193) |
| Bit-exact `.h5ad` round-trip equality | `true` |

## Local Setup and Verification

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python .venv -e ".[dev]"

# Lint and unit tests
.venv/bin/ruff check src tests
.venv/bin/pytest -v

# Reproducible Snakemake workflow
snakemake --snakefile workflow/Snakefile --cores 1 --dry-run
snakemake --snakefile workflow/Snakefile --cores 1 --forceall
```

On Windows PowerShell, replace `.venv/bin/` with `.venv\Scripts\`.

## License

Apache License 2.0. See [LICENSE](LICENSE) and [CITATION.cff](CITATION.cff).
