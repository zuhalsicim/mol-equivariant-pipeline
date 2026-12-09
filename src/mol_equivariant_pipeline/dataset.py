"""Curated small organic molecule dataset, RDKit 3D conformers, and physical targets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import (
    AllChem,
    Crippen,
    Descriptors,
    Lipinski,
    rdFingerprintGenerator,
    rdMolDescriptors,
)

# Conversion factor from elementary-charge * Angstrom to Debye.
E_ANGSTROM_TO_DEBYE = 4.803204712570263

# Screened Coulomb coupling constant (reduced kcal/mol-scale units).
COULOMB_SCALE = 14.399645
COULOMB_SOFTENING_A = 0.50

# UFF-inspired atomic van der Waals radii (Angstrom) and well depths (kcal/mol).
VDW_PARAMS: dict[int, tuple[float, float]] = {
    1: (1.20, 0.044),   # H
    6: (1.70, 0.105),   # C
    7: (1.55, 0.069),   # N
    8: (1.52, 0.060),   # O
    9: (1.47, 0.050),   # F
    15: (1.80, 0.305),  # P
    16: (1.80, 0.274),  # S
    17: (1.75, 0.227),  # Cl
}

# 72 curated real small organic molecules spanning seven chemical families.
CURATED_MOLECULES: tuple[tuple[str, str, str], ...] = (
    # Alkanes and cycloalkanes (10)
    ("propane", "alkane", "CCC"),
    ("butane", "alkane", "CCCC"),
    ("isobutane", "alkane", "CC(C)C"),
    ("pentane", "alkane", "CCCCC"),
    ("neopentane", "alkane", "CC(C)(C)C"),
    ("hexane", "alkane", "CCCCCC"),
    ("cyclopentane", "alkane", "C1CCCC1"),
    ("cyclohexane", "alkane", "C1CCCCC1"),
    ("methylcyclohexane", "alkane", "CC1CCCCC1"),
    ("norbornane", "alkane", "C1CC2CCC1C2"),
    # Alcohols, ethers, aldehydes, and ketones (10)
    ("ethanol", "oxygenated", "CCO"),
    ("isopropanol", "oxygenated", "CC(C)O"),
    ("tert_butanol", "oxygenated", "CC(C)(C)O"),
    ("diethyl_ether", "oxygenated", "CCOCC"),
    ("tetrahydrofuran", "oxygenated", "C1CCOC1"),
    ("dioxane", "oxygenated", "C1COCCO1"),
    ("acetone", "oxygenated", "CC(=O)C"),
    ("butanone", "oxygenated", "CCC(=O)C"),
    ("cyclohexanone", "oxygenated", "O=C1CCCCC1"),
    ("benzaldehyde", "oxygenated", "O=Cc1ccccc1"),
    # Carboxylic acids, esters, amides, and amines (10)
    ("acetic_acid", "acyl_amine", "CC(=O)O"),
    ("propionic_acid", "acyl_amine", "CCC(=O)O"),
    ("butyric_acid", "acyl_amine", "CCCC(=O)O"),
    ("ethyl_acetate", "acyl_amine", "CCOC(=O)C"),
    ("methyl_benzoate", "acyl_amine", "COC(=O)c1ccccc1"),
    ("acetamide", "acyl_amine", "CC(=O)N"),
    ("n_methylacetamide", "acyl_amine", "CNC(=O)C"),
    ("dimethylformamide", "acyl_amine", "CN(C)C=O"),
    ("propylamine", "acyl_amine", "CCCN"),
    ("cyclohexylamine", "acyl_amine", "NC1CCCCC1"),
    # Aromatics, phenols, anilines, and aryl halides (10)
    ("benzene", "aromatic", "c1ccccc1"),
    ("toluene", "aromatic", "Cc1ccccc1"),
    ("p_xylene", "aromatic", "Cc1ccc(C)cc1"),
    ("phenol", "aromatic", "Oc1ccccc1"),
    ("catechol", "aromatic", "Oc1ccccc1O"),
    ("anisole", "aromatic", "COc1ccccc1"),
    ("aniline", "aromatic", "Nc1ccccc1"),
    ("benzoic_acid", "aromatic", "O=C(O)c1ccccc1"),
    ("chlorobenzene", "aromatic", "Clc1ccccc1"),
    ("fluorobenzene", "aromatic", "Fc1ccccc1"),
    # Heterocycles (10)
    ("pyridine", "heterocycle", "c1ccncc1"),
    ("pyrimidine", "heterocycle", "c1cncnc1"),
    ("pyrazine", "heterocycle", "c1cnccn1"),
    ("pyrrole", "heterocycle", "c1cc[nH]c1"),
    ("furan", "heterocycle", "c1ccoc1"),
    ("thiophene", "heterocycle", "c1ccsc1"),
    ("imidazole", "heterocycle", "c1c[nH]cn1"),
    ("oxazole", "heterocycle", "c1cocn1"),
    ("indole", "heterocycle", "c1ccc2[nH]ccc2c1"),
    ("benzimidazole", "heterocycle", "c1ccc2[nH]cnc2c1"),
    # Amino acids (12)
    ("glycine", "amino_acid", "NCC(=O)O"),
    ("l_alanine", "amino_acid", "C[C@H](N)C(=O)O"),
    ("l_valine", "amino_acid", "CC(C)[C@H](N)C(=O)O"),
    ("l_leucine", "amino_acid", "CC(C)C[C@H](N)C(=O)O"),
    ("l_isoleucine", "amino_acid", "CC[C@H](C)[C@H](N)C(=O)O"),
    ("l_serine", "amino_acid", "N[C@@H](CO)C(=O)O"),
    ("l_threonine", "amino_acid", "C[C@@H](O)[C@H](N)C(=O)O"),
    ("l_cysteine", "amino_acid", "N[C@@H](CS)C(=O)O"),
    ("l_proline", "amino_acid", "O=C(O)[C@@H]1CCCN1"),
    ("l_aspartic_acid", "amino_acid", "N[C@@H](CC(=O)O)C(=O)O"),
    ("l_phenylalanine", "amino_acid", "N[C@@H](Cc1ccccc1)C(=O)O"),
    ("l_tryptophan", "amino_acid", "N[C@@H](Cc1c[nH]c2ccccc12)C(=O)O"),
    # Drug-like and bioactive scaffolds (10)
    ("aspirin", "drug_like", "CC(=O)Oc1ccccc1C(=O)O"),
    ("ibuprofen", "drug_like", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"),
    ("acetaminophen", "drug_like", "CC(=O)Nc1ccc(O)cc1"),
    ("caffeine", "drug_like", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"),
    ("nicotinamide", "drug_like", "NC(=O)c1cccnc1"),
    ("salicylic_acid", "drug_like", "O=C(O)c1ccccc1O"),
    ("dopamine", "drug_like", "NCCc1ccc(O)c(O)c1"),
    ("melatonin", "drug_like", "COc1ccc2[nH]cc(CCNC(C)=O)c2c1"),
    ("benzocaine", "drug_like", "CCOC(=O)c1ccc(N)cc1"),
    ("naproxen", "drug_like", "COc1ccc2cc(C(C)C(=O)O)ccc2c1"),
)


@dataclass(frozen=True)
class MoleculeRecord:
    """Validated molecule with RDKit descriptors, 3D conformer, and physical targets."""

    name: str
    family: str
    input_smiles: str
    canonical_smiles: str
    num_heavy_atoms: int
    num_atoms: int
    mol_wt: float
    mol_logp: float
    tpsa: float
    hbd: int
    hba: int
    rotatable_bonds: int
    lipinski_compliant: bool
    morgan_fp_bits: int
    mmff_converged: bool
    atomic_numbers: np.ndarray  # [N] int64
    positions: np.ndarray  # [N, 3] float64 (Angstrom, centered)
    partial_charges: np.ndarray  # [N] float64 (zero-sum neutralized)
    bond_orders: np.ndarray  # [N, N] float32 symmetric matrix
    topological_distances: np.ndarray  # [N, N] int32 shortest path lengths
    atom_features: np.ndarray  # [N, F] float32
    interaction_energy: float  # exact E(3)-invariant scalar target
    dipole_vector: np.ndarray  # [3] float64 exact O(3)-equivariant vector target (Debye)
    dipole_norm: float


def compute_physical_targets(
    positions: np.ndarray,
    atomic_numbers: np.ndarray,
    partial_charges: np.ndarray,
    topological_distances: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Compute exact E(3)-invariant non-bonded energy and O(3)-equivariant dipole vector.

    Energy combines:
    - Softened Coulomb electrostatics over all non-1,2 pairs (topological distance >= 2).
    - Soft-core 12-6 Lennard-Jones dispersion/repulsion over 1,4+ pairs (topological distance >= 3).

    Dipole is mu = E_ANGSTROM_TO_DEBYE * sum_i q_i * r_i, which is strictly
    translation-invariant and O(3)-equivariant when sum_i q_i == 0.
    """
    pos = np.asarray(positions, dtype=np.float64)
    z = np.asarray(atomic_numbers, dtype=np.int64)
    q = np.asarray(partial_charges, dtype=np.float64)
    topo = np.asarray(topological_distances, dtype=np.int32)
    n = pos.shape[0]

    # Pairwise Euclidean distance matrix
    diff = pos[:, None, :] - pos[None, :, :]
    dist_sq = np.sum(diff * diff, axis=-1)

    i_idx, j_idx = np.triu_indices(n, k=1)
    pair_topo = topo[i_idx, j_idx]
    pair_dist_sq = dist_sq[i_idx, j_idx]

    # Non-1,2 Coulomb energy
    coulomb_mask = pair_topo >= 2
    if np.any(coulomb_mask):
        qi_qj = q[i_idx[coulomb_mask]] * q[j_idx[coulomb_mask]]
        r_soft = np.sqrt(pair_dist_sq[coulomb_mask] + COULOMB_SOFTENING_A**2)
        e_coulomb = float(np.sum(COULOMB_SCALE * qi_qj / r_soft))
    else:
        e_coulomb = 0.0

    # 1,4+ Lennard-Jones 12-6 soft-core energy (Lorentz-Berthelot combining rules)
    vdw_mask = pair_topo >= 3
    if np.any(vdw_mask):
        zi = z[i_idx[vdw_mask]]
        zj = z[j_idx[vdw_mask]]
        sig_i = np.array([VDW_PARAMS.get(int(a), (1.70, 0.10))[0] for a in zi])
        sig_j = np.array([VDW_PARAMS.get(int(a), (1.70, 0.10))[0] for a in zj])
        eps_i = np.array([VDW_PARAMS.get(int(a), (1.70, 0.10))[1] for a in zi])
        eps_j = np.array([VDW_PARAMS.get(int(a), (1.70, 0.10))[1] for a in zj])

        sigma_ij = 0.5 * (sig_i + sig_j)
        eps_ij = np.sqrt(eps_i * eps_j)
        # Soft-core distance avoids numerical blowups on close intramolecular contacts
        r_lj = np.sqrt(pair_dist_sq[vdw_mask] + 0.75**2)
        sr2 = (sigma_ij / r_lj) ** 2
        sr6 = sr2 * sr2 * sr2
        sr12 = sr6 * sr6
        e_vdw = float(np.sum(eps_ij * (sr12 - 2.0 * sr6)))
    else:
        e_vdw = 0.0

    energy = e_coulomb + e_vdw
    dipole = E_ANGSTROM_TO_DEBYE * np.sum(q[:, None] * pos, axis=0)
    return energy, dipole


def _extract_atom_features(mol_h: Chem.Mol) -> np.ndarray:
    """Build deterministic chemical atom feature matrix [N, 17]."""
    element_vocab = (1, 6, 7, 8, 9, 15, 16, 17)
    hyb_vocab = (
        Chem.rdchem.HybridizationType.S,
        Chem.rdchem.HybridizationType.SP,
        Chem.rdchem.HybridizationType.SP2,
        Chem.rdchem.HybridizationType.SP3,
    )
    rows: list[list[float]] = []
    for atom in mol_h.GetAtoms():
        z = atom.GetAtomicNum()
        elem_oh = [1.0 if z == e else 0.0 for e in element_vocab]
        hyb = atom.GetHybridization()
        hyb_oh = [1.0 if hyb == h else 0.0 for h in hyb_vocab]
        feat = elem_oh + hyb_oh + [
            float(atom.GetTotalDegree()) / 4.0,
            float(atom.GetFormalCharge()),
            1.0 if atom.GetIsAromatic() else 0.0,
            1.0 if atom.IsInRing() else 0.0,
            float(atom.GetMass()) / 35.45,
        ]
        rows.append(feat)
    return np.asarray(rows, dtype=np.float32)


def build_conformer_dataset(
    molecules: tuple[tuple[str, str, str], ...] = CURATED_MOLECULES,
    seed: int = 2026,
) -> tuple[list[MoleculeRecord], dict[str, Any]]:
    """Parse SMILES, sanitize, compute descriptors + 3D conformers, and verify targets."""
    morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    records: list[MoleculeRecord] = []
    sanitization_failures = 0
    conformer_failures = 0
    mmff_converged_count = 0
    fp_list = []

    for idx, (name, family, smiles) in enumerate(molecules):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            sanitization_failures += 1
            continue
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            sanitization_failures += 1
            continue

        canonical_smiles = Chem.MolToSmiles(mol, canonical=True)
        mol_wt = float(Descriptors.MolWt(mol))
        mol_logp = float(Crippen.MolLogP(mol))
        tpsa = float(rdMolDescriptors.CalcTPSA(mol))
        hbd = int(Lipinski.NumHDonors(mol))
        hba = int(Lipinski.NumHAcceptors(mol))
        rotatable_bonds = int(Lipinski.NumRotatableBonds(mol))
        lipinski_ok = bool(mol_wt <= 500.0 and mol_logp <= 5.0 and hbd <= 5 and hba <= 10)

        fp = morgan_gen.GetFingerprint(mol)
        fp_list.append(fp)
        morgan_bits = int(fp.GetNumOnBits())

        mol_h = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = seed + idx * 17
        embed_status = AllChem.EmbedMolecule(mol_h, params)
        if embed_status != 0:
            conformer_failures += 1
            continue

        mmff_status = AllChem.MMFFOptimizeMolecule(mol_h, maxIters=500)
        mmff_converged = mmff_status == 0
        if mmff_converged:
            mmff_converged_count += 1
        elif mmff_status == -1:
            AllChem.UFFOptimizeMolecule(mol_h, maxIters=500)

        AllChem.ComputeGasteigerCharges(mol_h)
        raw_charges = np.array(
            [float(atom.GetProp("_GasteigerCharge")) for atom in mol_h.GetAtoms()],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(raw_charges)):
            raw_charges = np.nan_to_num(raw_charges, nan=0.0, posinf=0.0, neginf=0.0)
        # Enforce exact neutrality (sum q_i = 0) so dipole moment is translation-invariant
        charges = raw_charges - np.mean(raw_charges)

        conf = mol_h.GetConformer()
        n_atoms = mol_h.GetNumAtoms()
        positions = np.array(
            [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
             for i in range(n_atoms)],
            dtype=np.float64,
        )
        positions = positions - np.mean(positions, axis=0, keepdims=True)

        atomic_numbers = np.array(
            [atom.GetAtomicNum() for atom in mol_h.GetAtoms()],
            dtype=np.int64,
        )
        bond_orders = np.zeros((n_atoms, n_atoms), dtype=np.float32)
        for bond in mol_h.GetBonds():
            u = bond.GetBeginAtomIdx()
            v = bond.GetEndAtomIdx()
            bo = float(bond.GetBondTypeAsDouble())
            bond_orders[u, v] = bo
            bond_orders[v, u] = bo

        topo_dist = Chem.GetDistanceMatrix(mol_h).astype(np.int32)
        atom_features = _extract_atom_features(mol_h)

        energy, dipole = compute_physical_targets(
            positions=positions,
            atomic_numbers=atomic_numbers,
            partial_charges=charges,
            topological_distances=topo_dist,
        )

        records.append(
            MoleculeRecord(
                name=name,
                family=family,
                input_smiles=smiles,
                canonical_smiles=canonical_smiles,
                num_heavy_atoms=mol.GetNumHeavyAtoms(),
                num_atoms=n_atoms,
                mol_wt=mol_wt,
                mol_logp=mol_logp,
                tpsa=tpsa,
                hbd=hbd,
                hba=hba,
                rotatable_bonds=rotatable_bonds,
                lipinski_compliant=lipinski_ok,
                morgan_fp_bits=morgan_bits,
                mmff_converged=mmff_converged,
                atomic_numbers=atomic_numbers,
                positions=positions,
                partial_charges=charges,
                bond_orders=bond_orders,
                topological_distances=topo_dist,
                atom_features=atom_features,
                interaction_energy=energy,
                dipole_vector=dipole,
                dipole_norm=float(np.linalg.norm(dipole)),
            )
        )

    # Mean pairwise Tanimoto diversity over Morgan fingerprints
    tanimoto_vals: list[float] = []
    for i in range(len(fp_list)):
        if i + 1 < len(fp_list):
            sims = DataStructs.BulkTanimotoSimilarity(fp_list[i], fp_list[i + 1 :])
            tanimoto_vals.extend(float(s) for s in sims)

    unique_canonical = len({r.canonical_smiles for r in records})
    families = sorted({r.family for r in records})
    summary = {
        "num_molecules": len(records),
        "unique_canonical_smiles": unique_canonical,
        "num_families": len(families),
        "families": families,
        "sanitization_failures": sanitization_failures,
        "conformer_failures": conformer_failures,
        "mmff_converged_count": mmff_converged_count,
        "lipinski_compliant_count": sum(1 for r in records if r.lipinski_compliant),
        "mean_num_atoms": round(float(np.mean([r.num_atoms for r in records])), 3),
        "mean_mol_wt": round(float(np.mean([r.mol_wt for r in records])), 3),
        "mean_mol_logp": round(float(np.mean([r.mol_logp for r in records])), 3),
        "mean_tpsa": round(float(np.mean([r.tpsa for r in records])), 3),
        "mean_pairwise_tanimoto": round(float(np.mean(tanimoto_vals)), 4),
        "energy_min": round(float(np.min([r.interaction_energy for r in records])), 4),
        "energy_max": round(float(np.max([r.interaction_energy for r in records])), 4),
        "mean_dipole_debye": round(float(np.mean([r.dipole_norm for r in records])), 4),
    }
    return records, summary


def records_to_dataframe(records: list[MoleculeRecord]) -> pd.DataFrame:
    """Convert molecule metadata and descriptors into a tidy DataFrame."""
    return pd.DataFrame(
        [
            {
                "name": r.name,
                "family": r.family,
                "canonical_smiles": r.canonical_smiles,
                "num_heavy_atoms": r.num_heavy_atoms,
                "num_atoms": r.num_atoms,
                "mol_wt": round(r.mol_wt, 4),
                "mol_logp": round(r.mol_logp, 4),
                "tpsa": round(r.tpsa, 4),
                "hbd": r.hbd,
                "hba": r.hba,
                "rotatable_bonds": r.rotatable_bonds,
                "lipinski_compliant": r.lipinski_compliant,
                "morgan_fp_bits": r.morgan_fp_bits,
                "mmff_converged": r.mmff_converged,
                "interaction_energy": round(r.interaction_energy, 6),
                "dipole_norm_debye": round(r.dipole_norm, 6),
            }
            for r in records
        ]
    )
