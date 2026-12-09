"""End-to-end tests for CLI subcommands and workflow outputs."""

from __future__ import annotations

import json
from pathlib import Path

from mol_equivariant_pipeline.cli import main


def test_cli_pipeline_end_to_end(tmp_path: Path) -> None:
    conf_json = tmp_path / "conformers.json"
    desc_csv = tmp_path / "descriptors.csv"
    egnn_json = tmp_path / "egnn.json"
    sc_h5ad = tmp_path / "sc.h5ad"
    sc_json = tmp_path / "sc.json"
    summary_json = tmp_path / "verification_summary.json"

    main(
        [
            "conformers",
            "--summary-json",
            str(conf_json),
            "--descriptors-csv",
            str(desc_csv),
            "--seed",
            "2026",
        ]
    )
    main(
        [
            "egnn-audit",
            "--output-json",
            str(egnn_json),
            "--epochs",
            "30",
            "--hidden-dim",
            "32",
            "--num-layers",
            "2",
            "--seed",
            "2026",
        ]
    )
    main(
        [
            "singlecell-qc",
            "--output-h5ad",
            str(sc_h5ad),
            "--summary-json",
            str(sc_json),
            "--seed",
            "2026",
        ]
    )
    main(
        [
            "summarize",
            "--conformers-json",
            str(conf_json),
            "--egnn-json",
            str(egnn_json),
            "--singlecell-json",
            str(sc_json),
            "--output-json",
            str(summary_json),
        ]
    )

    payload = json.loads(summary_json.read_text(encoding="utf-8"))
    assert payload["conformers"]["num_molecules"] == 72
    assert payload["egnn_symmetry"]["egnn_energy_invariance_max_err"] < 1e-4
    assert payload["egnn_symmetry"]["egnn_dipole_equivariance_max_err"] < 1e-4
    assert payload["singlecell_qc"]["h5ad_roundtrip_bit_exact"] is True
