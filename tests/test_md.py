import csv
import json
import subprocess
import sys

import numpy as np
import pytest
from ase.io import read
from rdkit import Chem
from rdkit.Chem import AllChem

from ase_md_workflows import MDConfig, molecule_from_sdf, molecule_from_smiles, run_md
from ase_md_workflows.md import _MMFFCalculator


def test_mmff_force_matches_energy_gradient():
    molecule = molecule_from_smiles("CCO")
    from ase import Atoms

    atoms = Atoms(
        numbers=[a.GetAtomicNum() for a in molecule.GetAtoms()],
        positions=molecule.GetConformer().GetPositions(),
    )
    atoms.calc = _MMFFCalculator(molecule)
    atoms.positions[0, 0] += 0.1
    from ase import units

    reference = AllChem.MMFFGetMoleculeForceField(
        molecule, AllChem.MMFFGetMoleculeProperties(molecule)
    )
    coordinates = tuple(atoms.positions.ravel())
    assert atoms.get_potential_energy() == pytest.approx(
        reference.CalcEnergy(coordinates) * units.kcal / units.mol
    )
    force = atoms.get_forces()[0, 0]
    delta = 1e-5
    atoms.positions[0, 0] += delta
    plus = atoms.get_potential_energy()
    atoms.positions[0, 0] -= 2 * delta
    minus = atoms.get_potential_energy()
    assert force == pytest.approx(-(plus - minus) / (2 * delta), rel=1e-5, abs=1e-7)


def test_md_outputs_and_reproducibility(tmp_path):
    molecule = molecule_from_smiles("CCO")
    initial = molecule.GetConformer().GetPositions().copy()
    config = MDConfig(steps=7, sample_interval=3, seed=3)
    first = run_md(molecule, tmp_path / "first", config)
    second = run_md(molecule, tmp_path / "second", config)
    with first.energies.open() as file:
        rows = list(csv.DictReader(file))
    assert [int(row["step"]) for row in rows] == [0, 3, 6, 7]
    assert len(read(first.trajectory, ":")) == 4
    assert np.allclose(read(first.trajectory, -1).positions, read(second.trajectory, -1).positions)
    assert np.allclose(molecule.GetConformer().GetPositions(), initial)
    final = molecule_from_sdf(first.final_sdf)
    assert np.allclose(final.GetConformer().GetPositions(), read(first.trajectory, -1).positions, atol=1e-4)
    assert json.loads(first.metadata.read_text())["config"]["steps"] == 7
    with pytest.raises(FileExistsError):
        run_md(molecule, tmp_path / "first", config)


def test_sdf_and_invalid_inputs(tmp_path):
    molecule = molecule_from_smiles("CCO")
    sdf = tmp_path / "molecule.sdf"
    with Chem.SDWriter(str(sdf)) as writer:
        writer.write(molecule)
    assert molecule_from_sdf(sdf).GetNumAtoms() == molecule.GetNumAtoms()
    with pytest.raises(ValueError, match="connected"):
        molecule_from_smiles("C.C")
    with pytest.raises(ValueError, match="Invalid SMILES"):
        molecule_from_smiles("not-a-smiles")
    with pytest.raises(ValueError, match="temperature"):
        MDConfig(temperature_k=float("nan"))
    with pytest.raises(ValueError, match="steps"):
        MDConfig(steps=0)
    with pytest.raises(ValueError, match="explicit"):
        run_md(Chem.RemoveHs(molecule), tmp_path / "missing-hydrogens", MDConfig(steps=1))
    with Chem.SDWriter(str(sdf)) as writer:
        writer.write(molecule)
        writer.write(molecule)
    with pytest.raises(ValueError, match="exactly one"):
        molecule_from_sdf(sdf)


def test_cli_runs_and_reports_errors(tmp_path):
    output = tmp_path / "cli"
    cmd = [sys.executable, "-m", "ase_md_workflows.cli", "--smiles", "CCO", "--output", str(output), "--steps", "2"]
    completed = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stderr
    assert (output / "metadata.json").is_file()
    failed = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert failed.returncode != 0
    assert "ase-md:" in failed.stderr
