# ConfigTools

[![Tests](https://github.com/zhucongx/ConfigTools/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/zhucongx/ConfigTools/actions/workflows/tests.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3F78B5)
[![License: MIT](https://img.shields.io/badge/license-MIT-7E858F)](LICENSE)

The Python side of [LatticeMonteCarlo](https://github.com/zhucongx/LatticeMonteCarlo): from DFT
calculations of vacancy jumps in fcc alloys to the coefficient file that the Monte Carlo program
reads, and back from a coefficient file to the physics it contains.

```
NEB results ──check──▶ consistent data ──ansys──▶ table of features ──fit──▶ coefficients ──▶ LatticeMonteCarlo
                                                                                   │
                                                              model: energies, barriers, binding energies
```

## Papers

The model that the package serves is described in three papers:

1. Z. Xi, M. Zhang, L. G. Hector Jr., A. Misra, L. Qi, *Mechanism of local lattice distortion effects on vacancy migration barriers in fcc alloys*, Physical Review Materials **6**, 073601 (2022).
2. Z. Xi, L. G. Hector Jr., A. Misra, L. Qi, *Kinetic Monte Carlo simulations of solute clustering during quenching and aging of Al–Mg–Zn alloys*, Acta Materialia **269**, 119795 (2024).
3. Z. Xi, L. G. Hector Jr., A. Misra, L. Qi, *Multiscale modeling of vacancy-cluster interactions and solute clustering kinetics in multicomponent alloys*, npj Computational Materials **11**, 365 (2025).

> [!NOTE]
> The papers are the place for the model, its derivation and its results.

## Install

```bash
pip install -e .            # in a clone of this repository
pip install -e ".[dev]"     # with pytest, ruff and ASE
```

The distribution is called `lmc-configtools` (the name `configtools` belongs to another project on
PyPI); the import name is `configtools`. Python 3.10 or newer, NumPy, pandas and tqdm are needed;
ASE only for the exchange of structures.

## What is in it

| Subpackage | What it does |
|---|---|
| `configtools.check` | Looks through a folder of NEB results before it is used: potentials and settings of every calculation, groups whose total energies share a zero, runs that were cut off, forces left on the path, structures that do not belong together |
| `configtools.ansys` | Encoders: cluster expansion of a configuration, symmetry-adapted one-hot encodings of the surroundings of a jump (point groups mmm and mm2), bond counts; `build_table` turns a folder of NEB results into a table |
| `configtools.fit` | Fits the coefficients to one or several tables; weights, filters and energy shifts as options; cross-validation by structure; errors by group |
| `configtools.model` | Applies a coefficient file: energy of a configuration, barrier of a jump, binding energies of solutes and the vacancy |
| `configtools.cfg` | Configurations as lists of atoms with neighbors; CFG and POSCAR files |
| `configtools.lattice` | Whole lattices as arrays: fcc, bcc and ordered structures (L1₀, L1₁, L1₂, B2, L2₁, …), one structure put into another, exchange with ASE |
| `configtools.vasp` | Input for the frequency calculations of a jump |

## A round through the work

```python
import pandas as pd
from configtools import ansys, check, fit
from configtools.model import Model

if __name__ == "__main__":
    # 1. Are the calculations fit to be used together?
    found = check.scan("data/raw/all_data_neb_AlMgZn", jobs=6)
    print(check.report(found))          # groups with other potentials or settings, and problems
    good = found.index[found["problems"] == ""]

    # 2. Features and DFT results in one table
    table = ansys.build_table({"Al", "Mg", "Zn"}, "data/raw/all_data_neb_AlMgZn", indices=good, jobs=6)

    # 3. How good is a fit on structures it has not seen?
    held_out = fit.cross_validate(table)
    print(fit.errors_by(held_out, "migration_atom"))

    # 4. The fit itself, and the file for LatticeMonteCarlo
    result = fit.fit_coefficients(table)
    print(result.summary())
    fit.write_coefficients(result.coefficients, "quartic_coefficients.json")

    # 5. What the coefficients say
    model = Model(result.coefficients)
    print(model.binding_table())        # eV, negative = attraction
```

Comparing two ways of fitting is two calls with other options:

```python
a = fit.cross_validate([table_1, table_2], repeats=[2, 10])
b = fit.cross_validate([table_1, table_2], repeats=[2, 10], path_length_range=(2, 6),
                       energy_shift=my_shift)   # a function: table -> eV per row
print(fit.errors_by(a, "source"), fit.errors_by(b, "source"))
```

`energy_shift` is the place to bring calculations with different pseudopotentials or settings to
one zero of energy; `check.batches` shows which calculations need it.

Tables of whole folders are built with `python scripts/build_database.py`. The folders under
`data/raw` are private submodules; `data/processed` holds the tables. Coefficient files are not
part of the repository.

## Structures

```python
from configtools.lattice import Config, Element, generate_fcc111, generate_l12, integrate_fcc111_from_fcc001

matrix = generate_fcc111(Element.Al, (8, 5, 3), 4.046)          # x [1-10], y [11-2], z [111]
particle = generate_l12(Element.Mg, Element.Zn, (2, 2, 2), 4.046)
alloy = integrate_fcc111_from_fcc001(matrix, particle)           # the particle takes the place of matrix atoms
atoms = Config.to_ase(alloy)                                     # write it with ASE
```

`examples/` has runnable scripts. Scripts written for the old name still work:
`from LMClib.cfg import ...` gives the same objects as `configtools.lattice`.

## Tests

```bash
pytest                                                   # 144 tests, half a minute
CONFIGTOOLS_DATA=data pytest tests/test_tables_local.py  # the stored tables against the NEB results
```

The tests compare the encoders with reference results written before the code became a package,
and check what must hold for any alloy: an encoding does not change when the alloy is turned,
mirrored or shifted, and the jump back is the mirror image of the jump. Five tests are marked as
expected failures; they describe known faults of `configtools.lattice` (neighbor lists in boxes
shorter than three cutoffs, a position wrapped to exactly 1, `from_ase` with a cell that is not
orthogonal, `reassign_lattice` after `delete_atom`, `atom_jump` not shown by `to_ase`).

`legacy/` keeps earlier code that is no longer used.

## License

[MIT](LICENSE)
