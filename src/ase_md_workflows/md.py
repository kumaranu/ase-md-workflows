"""Isolated-molecule Langevin dynamics with RDKit MMFF94 and ASE."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import ase
import numpy as np
from ase import Atoms, units
from ase.calculators.calculator import Calculator, all_changes
from ase.io.trajectory import Trajectory
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import thermalize_momenta
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem


@dataclass(frozen=True)
class MDConfig:
    steps: int = 1000
    timestep_fs: float = 0.5
    temperature_k: float = 300.0
    friction_per_fs: float = 0.01
    sample_interval: int = 10
    seed: int = 42

    def __post_init__(self) -> None:
        for name in ("steps", "sample_interval", "seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")
        if self.steps < 1 or self.sample_interval < 1:
            raise ValueError("steps and sample_interval must be positive")
        if not 0 <= self.seed <= 2**31 - 1:
            raise ValueError("seed must be between 0 and 2**31 - 1")
        for name in ("timestep_fs", "temperature_k", "friction_per_fs"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a positive finite number")
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a positive finite number")


@dataclass(frozen=True)
class MDResult:
    output_dir: Path
    trajectory: Path
    energies: Path
    final_sdf: Path
    metadata: Path


def _validate_molecule(mol: Chem.Mol) -> None:
    if mol is None or mol.GetNumAtoms() < 2:
        raise ValueError("A molecule with at least two atoms is required")
    if len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError("Only a single connected molecule is supported")
    if mol.GetNumConformers() != 1 or not mol.GetConformer().Is3D():
        raise ValueError("Molecule must have exactly one 3D conformer")
    if any(atom.GetNumImplicitHs() or atom.GetNumExplicitHs() for atom in mol.GetAtoms()):
        raise ValueError("All hydrogens must be explicit atoms")
    if not np.isfinite(mol.GetConformer().GetPositions()).all():
        raise ValueError("Molecule coordinates must be finite")
    if not AllChem.MMFFHasAllMoleculeParams(mol):
        raise ValueError("MMFF94 parameters are unavailable for this molecule")


def molecule_from_smiles(smiles: str, seed: int = 42) -> Chem.Mol:
    """Generate and minimize one explicit-hydrogen 3D conformer."""
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 2**31 - 1:
        raise ValueError("seed must be an integer between 0 and 2**31 - 1")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Invalid SMILES")
    mol = Chem.AddHs(mol)
    if len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError("Only a single connected molecule is supported")
    if not AllChem.MMFFHasAllMoleculeParams(mol):
        raise ValueError("MMFF94 parameters are unavailable for this molecule")
    if AllChem.EmbedMolecule(mol, randomSeed=seed) != 0:
        raise ValueError("Could not generate a 3D conformer")
    if AllChem.MMFFOptimizeMolecule(mol, maxIters=1000) != 0:
        raise ValueError("MMFF94 initial minimization did not converge")
    _validate_molecule(mol)
    return mol


def molecule_from_sdf(path: str | Path) -> Chem.Mol:
    """Load one 3D SDF molecule with all hydrogens already explicit."""
    supplier = Chem.SDMolSupplier(str(path), removeHs=False)
    if len(supplier) != 1 or supplier[0] is None:
        raise ValueError("SDF must contain exactly one valid molecule")
    mol = supplier[0]
    _validate_molecule(mol)
    return mol


class _MMFFCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, mol: Chem.Mol) -> None:
        super().__init__()
        self.numbers = np.array([atom.GetAtomicNum() for atom in mol.GetAtoms()])
        properties = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94")
        self.forcefield = AllChem.MMFFGetMoleculeForceField(mol, properties)
        if self.forcefield is None:
            raise ValueError("Could not create the MMFF94 force field")

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        if not np.array_equal(atoms.numbers, self.numbers):
            raise ValueError("Atom order or elements do not match the MMFF molecule")
        positions = tuple(float(value) for value in atoms.positions.ravel())
        conversion = units.kcal / units.mol
        energy = self.forcefield.CalcEnergy(positions) * conversion
        forces = -np.asarray(self.forcefield.CalcGrad(positions)).reshape(-1, 3) * conversion
        if not math.isfinite(energy) or not np.isfinite(forces).all():
            raise RuntimeError("MMFF94 produced non-finite energy or forces")
        self.results = {"energy": energy, "forces": forces}


def run_md(molecule: Chem.Mol, output_dir: str | Path, config: MDConfig = MDConfig()) -> MDResult:
    """Run vacuum dynamics; create a new output directory and return its files.

    The input molecule is not modified. Exceptions propagate to the caller.
    """
    mol = Chem.Mol(molecule)
    _validate_molecule(mol)
    atoms = Atoms(
        numbers=[atom.GetAtomicNum() for atom in mol.GetAtoms()],
        positions=mol.GetConformer().GetPositions(),
    )
    atoms.calc = _MMFFCalculator(mol)
    rng = np.random.default_rng(config.seed)
    thermalize_momenta(atoms, temperature_K=config.temperature_k, rng=rng)
    dynamics = Langevin(
        atoms,
        timestep=config.timestep_fs * units.fs,
        temperature_K=config.temperature_k,
        friction=config.friction_per_fs / units.fs,
        rng=rng,
        fixcm=False,
    )

    directory = Path(output_dir)
    directory.mkdir()
    result = MDResult(
        output_dir=directory,
        trajectory=directory / "trajectory.traj",
        energies=directory / "energies.csv",
        final_sdf=directory / "final.sdf",
        metadata=directory / "metadata.json",
    )
    with Trajectory(str(result.trajectory), "w", atoms) as trajectory, result.energies.open(
        "w", newline="", encoding="utf-8"
    ) as energy_file:
        writer = csv.writer(energy_file)
        writer.writerow(["step", "time_fs", "potential_energy_ev", "kinetic_energy_ev", "temperature_k"])

        def record() -> None:
            trajectory.write()
            writer.writerow(
                [
                    dynamics.nsteps,
                    dynamics.nsteps * config.timestep_fs,
                    atoms.get_potential_energy(),
                    atoms.get_kinetic_energy(),
                    atoms.get_temperature(),
                ]
            )

        dynamics.attach(record, interval=config.sample_interval)
        dynamics.run(config.steps)
        if config.steps % config.sample_interval:
            record()

    conformer = mol.GetConformer()
    for index, position in enumerate(atoms.positions):
        conformer.SetAtomPosition(index, position)
    with Chem.SDWriter(str(result.final_sdf)) as writer:
        writer.write(mol)
    metadata = {
        "workflow": "isolated-molecule Langevin MD",
        "force_field": "MMFF94",
        "config": asdict(config),
        "rdkit_version": rdBase.rdkitVersion,
        "ase_version": ase.__version__,
        "numpy_version": np.__version__,
    }
    result.metadata.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return result
