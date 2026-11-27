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
PyPI); the import name is `configtools`. Python 3.10 or newer, NumPy, SciPy, pandas and tqdm are needed;
ASE only for the exchange of structures.

## What is in it

The layout follows LatticeMonteCarlo: one class for a configuration, and predictors that turn a
configuration into an energy or a barrier.

| | What it does |
|---|---|
| `configtools.Config` | A configuration: cell, sites, the element on every site (`"X"` is the vacancy); neighbors of the first seven shells in cells of any size and shape; jumps; CFG and POSCAR files; ASE |
| `configtools.generate` | fcc, bcc and ordered structures (L1₀, L1₁, L1₂, B2, L2₁, …), random alloys, one structure put into another |
| `configtools.pred` | Features: cluster expansion of a configuration, encodings of the surroundings of a jump (point groups mmm and mm2), bond counts. Predictors: `EnergyPredictor` and `BarrierPredictor` apply a coefficient file and give the same numbers as LatticeMonteCarlo; binding energies of solutes and the vacancy |
| `configtools.neb` | Prepares the DFT work and gathers its results: relaxations of the two states of jumps in random alloys, climbing-image NEB runs between the relaxed states, and the collection of finished runs into a data folder with `barriers.txt` |
| `configtools.table` | Turns a folder of NEB results into a table of features and DFT results |
| `configtools.fit` | Fits the coefficients to one or several tables; weights, filters and energy shifts as options; cross-validation by structure; errors by group |
| `configtools.check` | Looks through a folder of NEB results before it is used: potentials and settings of every calculation, groups whose total energies share a zero, runs that were cut off, forces left on the path, structures that do not belong together |
| `configtools.vasp` | Input for the frequency calculations of a jump |

## A round through the work

```python
from configtools import check, fit, pred, table

if __name__ == "__main__":
    folder = "data/raw/all_data_neb_AlMgZn"

    # 1. Are the calculations fit to be used together?
    found = check.scan(folder, jobs=6)
    print(check.report(found))          # groups with other potentials or settings, and problems
    good = found.index[found["problems"] == ""]

    # 2. Features and DFT results in one table
    rows = table.build({"Al", "Mg", "Zn"}, folder, indices=good, jobs=6)

    # 3. How good is a fit on structures it has not seen?
    held_out = fit.cross_validate(rows)
    print(fit.errors_by(held_out, "migration_atom"))

    # 4. The fit itself, and the file for LatticeMonteCarlo
    result = fit.fit_coefficients(rows)
    print(result.summary())
    fit.write_coefficients(result.coefficients, "quartic_coefficients.json")

    # 5. What the coefficients say
    energy = pred.EnergyPredictor(result.coefficients)
    print(energy.binding_table())       # eV, negative = attraction
```

Comparing two ways of fitting is two calls with other options:

```python
a = fit.cross_validate([rows_1, rows_2], repeats=[2, 10])
b = fit.cross_validate([rows_1, rows_2], repeats=[2, 10], path_length_range=(2, 6),
                       energy_shift=my_shift)   # a function: table -> eV per row
print(fit.errors_by(a, "source"), fit.errors_by(b, "source"))
```

`energy_shift` is the place to bring calculations with different pseudopotentials or settings to
one zero of energy; `check.batches` shows which calculations need it.

Tables of whole folders are built with `python scripts/build_database.py`. The folders under
`data/raw` are private submodules; `data/processed` holds the tables. Coefficient files are not
part of the repository.

## New DFT data

```python
from configtools import generate, neb

# 1. relaxations of start and end states: runs/config<i>/s and runs/config<i>/e_<k>
cases = neb.random_cases("Al", {"Mg": 5, "Zn": 5}, configurations=20, jumps=5, seed=1)   # solid solutions
cases += neb.single_solute_cases("Al", ("Al", "Mg", "Zn"))                              # one solute next to a jump
cases += neb.solute_cluster_cases("Al", ("Al", "Mg", "Zn"), size=2)                     # a pair of solutes (3: a triplet)
cases += neb.neighborhood_cases("Al", {"Mg": 10, "Zn": 20}, configurations=20, seed=1)  # solutes around the vacancy
cases += neb.ordered_cluster_cases("Al", generate.l12("Mg", "Zn", (2, 2, 2), 4.046))    # an ordered structure in Al
neb.write_relaxations("runs", "/path/to/potpaw_PBE", cases, submit=open("submit.sh").read())
# ... run VASP in every folder ...
# 2. NEB runs between the relaxed states: runs/config<i>/NEB_<k>
neb.prepare_neb("runs/config0")
# ... run VASP with the VTST tools ...
# 3. the finished runs as a data folder for check.scan and table.build
neb.collect("runs", "data/raw/my_data")
```

The settings are those of the 2022 paper (cutoff 450 eV, Methfessel-Paxton smearing of 0.4 eV, five
images, forces below 0.05 eV/Å); `neb.INCAR_RELAX` and `neb.INCAR_NEB` hold them and can be changed.
Every folder gets a `potentials.txt` that names the POTCAR files that went in; use one set of
potentials and settings for all calculations of a data set, and let `check.scan` confirm it.

## Configurations, jumps and structures

```python
from configtools import Config, generate, pred

config = Config.read("start.cfg")                    # CFG or POSCAR
vacancy = config.vacancy
atom = config.neighbors(1)[vacancy][0]               # a first neighbor of the vacancy

barrier = pred.BarrierPredictor.from_file("quartic_coefficients.json")
print(barrier(config, vacancy, atom))                # barrier, energy difference, path length, curvature
config.jump(vacancy, atom)                           # the atom moves into the vacancy
config.write("end.cfg")

matrix = generate.fcc111("Al", (8, 5, 3), 4.046)     # x [1-10], y [11-2], z [111]
particle = generate.l12("Mg", "Zn", (2, 2, 2), 4.046)
generate.embed_fcc001_in_fcc111(matrix, particle)    # the particle takes the place of matrix atoms
alloy = generate.random_alloy("Al", {"Mg": 800, "Zn": 800}, (20, 20, 20), 4.046, vacancies=1, seed=1)
```

`examples/` has runnable scripts.

## Tests

```bash
pytest                                                   # half a minute
CONFIGTOOLS_DATA=data pytest tests/test_tables_local.py  # the stored tables against the NEB resultsLMC_EXE=/path/to/lmc.exe LMC_COEFFICIENTS=/path/to/coefficients.json pytest tests/test_lmc_local.py
```

The last line follows a kinetic Monte Carlo run of LatticeMonteCarlo jump by jump and compares every
barrier and energy change in its log with the predictors of this package.

The tests compare the features with reference results of the code as it was before the package,
and check what must hold for any alloy: an encoding does not change when the alloy is turned,
mirrored or shifted, and the jump back is the mirror image of the jump.

`legacy/` keeps earlier code that is no longer used.

## License

[MIT](LICENSE)
