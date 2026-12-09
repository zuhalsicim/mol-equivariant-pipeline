"""Command-line entrypoints for standalone and Snakemake workflow execution."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def cmd_conformers(args: argparse.Namespace) -> None:
    from mol_equivariant_pipeline.dataset import build_conformer_dataset, records_to_dataframe

    records, summary = build_conformer_dataset(seed=args.seed)
    df = records_to_dataframe(records)
    csv_path = Path(args.descriptors_csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False, lineterminator="\n")
    _write_json(Path(args.summary_json), summary)


def cmd_egnn_audit(args: argparse.Namespace) -> None:
    from mol_equivariant_pipeline.benchmark import run_egnn_benchmark
    from mol_equivariant_pipeline.dataset import build_conformer_dataset
    from mol_equivariant_pipeline.graphs import build_pyg_dataset

    records, _ = build_conformer_dataset(seed=args.seed)
    graphs = build_pyg_dataset(records)
    report = run_egnn_benchmark(
        graphs=graphs,
        epochs=args.epochs,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        seed=args.seed,
    )
    _write_json(Path(args.output_json), report)


def cmd_singlecell_qc(args: argparse.Namespace) -> None:
    from mol_equivariant_pipeline.singlecell import run_singlecell_qc_pipeline

    _, summary = run_singlecell_qc_pipeline(
        output_h5ad=Path(args.output_h5ad),
        seed=args.seed,
    )
    _write_json(Path(args.summary_json), summary)


def cmd_summarize(args: argparse.Namespace) -> None:
    conformers = json.loads(Path(args.conformers_json).read_text(encoding="utf-8"))
    egnn = json.loads(Path(args.egnn_json).read_text(encoding="utf-8"))
    singlecell = json.loads(Path(args.singlecell_json).read_text(encoding="utf-8"))
    combined = {
        "conformers": conformers,
        "egnn_config": egnn["config"],
        "egnn_symmetry": egnn["egnn_symmetry"],
        "egnn_rotation_benchmark": egnn["egnn_rotation_benchmark"],
        "singlecell_qc": singlecell,
    }
    _write_json(Path(args.output_json), combined)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mol-equivariant-pipeline",
        description="RDKit 3D conformers, E(3)-equivariant GNN audit, and AnnData single-cell QC.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_conf = sub.add_parser("conformers", help="Generate 3D conformers and molecular descriptors.")
    p_conf.add_argument("--summary-json", required=True)
    p_conf.add_argument("--descriptors-csv", required=True)
    p_conf.add_argument("--seed", type=int, default=2026)
    p_conf.set_defaults(func=cmd_conformers)

    p_egnn = sub.add_parser("egnn-audit", help="Run EGNN vs CoordGNN symmetry and rotation audit.")
    p_egnn.add_argument("--output-json", required=True)
    p_egnn.add_argument("--epochs", type=int, default=120)
    p_egnn.add_argument("--hidden-dim", type=int, default=64)
    p_egnn.add_argument("--num-layers", type=int, default=3)
    p_egnn.add_argument("--seed", type=int, default=2026)
    p_egnn.set_defaults(func=cmd_egnn_audit)

    p_sc = sub.add_parser("singlecell-qc", help="Run AnnData single-cell QC and .h5ad audit.")
    p_sc.add_argument("--output-h5ad", required=True)
    p_sc.add_argument("--summary-json", required=True)
    p_sc.add_argument("--seed", type=int, default=2026)
    p_sc.set_defaults(func=cmd_singlecell_qc)

    p_sum = sub.add_parser("summarize", help="Combine stage reports into verification summary.")
    p_sum.add_argument("--conformers-json", required=True)
    p_sum.add_argument("--egnn-json", required=True)
    p_sum.add_argument("--singlecell-json", required=True)
    p_sum.add_argument("--output-json", required=True)
    p_sum.set_defaults(func=cmd_summarize)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
