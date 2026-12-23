"""Command-line entry point."""

from __future__ import annotations

import argparse
import sys

from .md import MDConfig, molecule_from_sdf, molecule_from_smiles, run_md


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run isolated-molecule MMFF94 dynamics with ASE.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--smiles", help="SMILES to embed and minimize")
    source.add_argument("--sdf", help="Single 3D molecule with explicit hydrogen atoms")
    parser.add_argument("--output", required=True, help="New output directory")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--timestep-fs", type=float, default=0.5)
    parser.add_argument("--temperature-k", type=float, default=300.0)
    parser.add_argument("--friction-per-fs", type=float, default=0.01)
    parser.add_argument("--sample-interval", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    try:
        config = MDConfig(
            steps=args.steps,
            timestep_fs=args.timestep_fs,
            temperature_k=args.temperature_k,
            friction_per_fs=args.friction_per_fs,
            sample_interval=args.sample_interval,
            seed=args.seed,
        )
        mol = molecule_from_smiles(args.smiles, seed=args.seed) if args.smiles is not None else molecule_from_sdf(args.sdf)
        result = run_md(mol, args.output, config)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"ase-md: {exc}", file=sys.stderr)
        return 1
    print(f"Completed MD: {result.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
