<p align="center">
  <img src="docs/figures/banner.svg" width="760" alt="An atom jumps into a vacancy and back, and a point follows the energy along the path of the jump: the barrier, the energy change and the length of the path.">
</p>

<h1 align="center">ConfigTools</h1>

<p align="center">
  <b>From DFT calculations of vacancy jumps to the coefficient file of LatticeMonteCarlo</b><br>
  prepare the calculations · check the data · fit the model · read what it says
</p>

<p align="center">
  <a href="https://github.com/zhucongx/ConfigTools/actions/workflows/tests.yml"><img src="https://github.com/zhucongx/ConfigTools/actions/workflows/tests.yml/badge.svg?branch=main" alt="Tests"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3F78B5" alt="Python 3.10+">
  <a href="https://github.com/zhucongx/LatticeMonteCarlo"><img src="https://img.shields.io/badge/for-LatticeMonteCarlo-C8423B" alt="For LatticeMonteCarlo"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-7E858F" alt="License: MIT"></a>
</p>

<p align="center">
  <a href="#papers">Papers</a> ·
  <a href="#install">Install</a> ·
  <a href="#what-is-in-it">Modules</a> ·
  <a href="#the-features">Features</a> ·
  <a href="#a-round-through-the-work">A round through the work</a> ·
  <a href="#new-dft-data">New DFT data</a> ·
  <a href="#tests">Tests</a>
</p>

The Python side of [LatticeMonteCarlo](https://github.com/zhucongx/LatticeMonteCarlo), a Monte Carlo
program for substitutional fcc alloys. That program needs, for every jump of a vacancy, the energy
change and the barrier; it takes them from a model whose coefficients are fitted to DFT
calculations. This package does the work around that file: it writes the cells and the VASP input,
checks and tabulates the results, fits the coefficients, and applies a coefficient file to any
configuration with the same result as the Monte Carlo program.

<p align="center">
  <img src="docs/figures/workflow.svg" width="760" alt="The way of the work: generate and neb write cells and VASP input; VASP and the VTST tools run the relaxations and NEB calculations; neb.collect and check give consistent data; table gives features and DFT results; fit gives the coefficient file that LatticeMonteCarlo reads; pred applies the file and gives the same energies and barriers as LatticeMonteCarlo.">
</p>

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
| `configtools.generate` | fcc, bcc and ordered structures (L1₀, L1₁, L1₂, Z1, W2, CH, B2, L2₁, …), random alloys, one structure put into another |
| `configtools.pred` | Features: cluster expansion of a configuration, encodings of the surroundings of a jump (point groups mmm and mm2), bond counts. Predictors: `EnergyPredictor` and `BarrierPredictor` apply a coefficient file and give the same numbers as LatticeMonteCarlo; binding energies of solutes and the vacancy |
| `configtools.neb` | Prepares the DFT work and gathers its results: cells of several kinds with a vacancy and its jumps, relaxations of the two states of every jump, climbing-image NEB runs between the relaxed states, and the collection of finished runs into a data folder with `barriers.txt` |
| `configtools.table` | Turns a folder of NEB results into a table of features and DFT results |
| `configtools.fit` | Fits the coefficients to one or several tables; weights, filters and energy shifts as options; cross-validation by structure; errors by group |
| `configtools.check` | Looks through a folder of NEB results before it is used: potentials and settings of every calculation, groups whose total energies share a zero, runs that were cut off, forces left on the path, structures that do not belong together |
| `configtools.vasp` | Input for the frequency calculations of a jump |

## The features

A barrier depends on what surrounds the jump. The surroundings become a vector in four steps, shown
here with the numbers of a jump in a random Al-Mg-Zn alloy:

<p align="center">
  <img src="docs/figures/features_1.png" width="760" alt="Step 1: The 58 sites in the first three neighbor shells of the vacancy or of the atom that jumps, numbered in a frame that belongs to the jump.">
</p>

<p align="center">
  <img src="docs/figures/features_2.png" width="760" alt="Step 2: Sites that the two mirror planes through the jump map onto each other form a class, 20 in all; a class gives the fractions of its sites that hold each element.">
</p>

<p align="center">
  <img src="docs/figures/features_3.png" width="760" alt="Step 3: Pairs of sites up to third neighbors form classes in the same way, 155 in all; a class gives the fractions of its pairs that hold each pair of elements.">
</p>

<p align="center">
  <img src="docs/figures/features_4.png" width="760" alt="Step 4: All classes in a row are the vector, 1401 entries for three elements; it gives the sum of the curvatures, a second encoding of 711 entries gives the length of the path, and with the energy change they give the barrier.">
</p>

```python
from configtools.pred import jump_environment

curvatures = jump_environment("mm2").encode(config, vacancy, atom, ("Al", "Mg", "Zn"))   # 1401 entries
length = jump_environment("mmm").encode(config, vacancy, atom, ("Al", "Mg", "Zn"))       # 711 entries
```

The energy of a configuration has its own vector, the cluster expansion of `pred.cluster_features`:
the fractions of the sites, of the pairs up to third neighbors and of four kinds of triplets that
hold each combination of elements, the vacancy counted as one of them (95 entries for three elements).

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
`data/raw` are private submodules; the tables are written to `data/processed`. Neither the tables
nor coefficient files are part of the repository.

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

<p align="center">
  <img src="docs/figures/cells.webp" width="760" alt="Six turning cells of 256 sites, each with a vacancy and the atoms that jump into it: a random solid solution, one solute next to the jump, a pair of solutes, a triplet, solutes gathered around the vacancy, and an ordered structure inside the host.">
</p>

The cells that the functions above make, each with its vacancy and the jumps that are calculated. The host atoms
are drawn small.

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
CONFIGTOOLS_DATA=data pytest tests/test_tables_local.py  # the stored tables against the NEB results
LMC_EXE=/path/to/lmc.exe LMC_COEFFICIENTS=/path/to/coefficients.json pytest tests/test_lmc_local.py
```

The last line follows a kinetic Monte Carlo run of LatticeMonteCarlo jump by jump and compares every
barrier and energy change in its log with the predictors of this package.

The tests compare the features with reference results of the code as it was before the package,
and check what must hold for any alloy: an encoding does not change when the alloy is turned,
mirrored or shifted, and the jump back is the mirror image of the jump.

`legacy/` keeps earlier code that is no longer used. The figures of this page are made by the
scripts in [`docs/figures/src`](docs/figures/src).

## License

[MIT](LICENSE)
