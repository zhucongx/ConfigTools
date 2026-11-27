"""ConfigTools: atomic configurations of fcc alloys for lattice Monte Carlo.

The package prepares what a lattice Monte Carlo model of a substitutional
alloy is fitted to and started from:

``configtools.cfg``
    Configurations as lists of atoms with their neighbors; reading and writing
    of CFG and POSCAR files.
``configtools.ansys``
    Encoders that turn a configuration, or the surroundings of a vacancy jump,
    into features, and the builder of the tables of features and DFT results.
``configtools.lattice``
    Whole lattices as arrays: generators of fcc, bcc and ordered structures,
    and the exchange with ASE.
``configtools.vasp``
    Input files for the frequency calculations of a jump.
``configtools.fit``
    The fit of the coefficients of the energy and barrier model to a table,
    with cross-validation by structure.
``configtools.model``
    Energies, barriers and binding energies from a coefficient file.
``configtools.check``
    A look through the DFT calculations of a folder: potentials, settings,
    convergence and structures.
"""
__version__ = "0.1.0"

from configtools import ansys, cfg, check, fit, lattice, model, vasp

__all__ = ["ansys", "cfg", "check", "fit", "lattice", "model", "vasp"]
