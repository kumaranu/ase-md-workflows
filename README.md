# ASE MD Workflows

An importable Python package and command-line tool for **isolated small-molecule
MD**. ASE integrates Langevin dynamics; RDKit supplies the MMFF94 molecular
mechanics energies and forces. This repository contains no web application.

**Research use only.** This initial workflow simulates one molecule in vacuum.
It does not include solvent, a protein, periodic boundaries, or binding free
energies. MMFF94 does not support every molecule, charge state, or chemistry;
parameter availability does not establish scientific validity. Results are not
validated for drug-discovery decisions. FEP, QM, and TS/MEP are not implemented.

## Install

Python 3.10–3.12 is supported, matching MolecularDockingKit-App.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
```

## Command line

```bash
ase-md --smiles 'CCO' --output ethanol-md --steps 1000 --seed 42
ase-md --sdf molecule.sdf --output molecule-md --steps 1000
```

`--help` lists the temperature, integration timestep, friction, and sampling
options. SMILES are hydrogenated, embedded in 3D, and MMFF-minimized before
MD. An SDF must contain exactly one connected molecule, one 3D conformer and
all hydrogen atoms explicitly; its supplied coordinates are used as-is, with
no minimization. Molecules lacking MMFF94 parameters are rejected. Check
protonation, stereochemistry, geometry, and the suitability of parameters
before running. Existing output directories are never overwritten.

## Python API

```python
from ase_md_workflows import MDConfig, molecule_from_smiles, run_md

mol = molecule_from_smiles("CCO", seed=42)
result = run_md(mol, "ethanol-md", MDConfig(steps=1000, seed=42))
print(result.trajectory, result.final_sdf)
```

Use `molecule_from_sdf("molecule.sdf")` to start with existing coordinates.
The API also accepts a prepared RDKit molecule meeting the same requirements.
It copies the input molecule and raises errors instead of suppressing failures.
The docking app can import this API, but integration into the app is not yet
implemented. Use an isolated worker with resource limits if exposed on a website.

The new output directory contains:

* `trajectory.traj`: ASE trajectory, including the initial and final frames.
* `energies.csv`: sampled step, time (fs), potential and kinetic energies (eV),
  and instantaneous temperature (K).
* `final.sdf`: final coordinates with molecular bond topology.
* `metadata.json`: MD settings and dependency versions, written on success.

Samples are recorded at step 0, each sampling interval, and the final step.
Failures may leave a partial output directory; absence of `metadata.json`
indicates that the run did not complete. A seed controls conformer embedding
and/or the stochastic dynamics, but exact reproducibility across package
versions and platforms is not guaranteed. The defaults are examples, not
validated production simulation settings; timestep stability, equilibration,
sampling length, and convergence must be assessed for each system.

## Tests

```bash
python -m pytest
```
