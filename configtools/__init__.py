"""ConfigTools: the Python side of LatticeMonteCarlo.

From DFT calculations of vacancy jumps in fcc alloys to the coefficient file
that the Monte Carlo program reads, and from a coefficient file back to the
physics in it.  The layout follows LatticeMonteCarlo:

``configtools.Config``
    One class for a configuration: cell, sites, the element on every site,
    neighbors, CFG and POSCAR files, ASE.
``configtools.generate``
    fcc, bcc and ordered structures, random alloys, one structure put into
    another.
``configtools.pred``
    Features (cluster expansion, surroundings of a jump, bond counts) and the
    predictors of energy and barrier that use them.
``configtools.neb``
    Input for the relaxations and NEB runs of jumps in random alloys, and the
    collection of their results.
``configtools.table``
    From a folder of NEB results to a table of features and DFT results.
``configtools.fit``
    The fit of the coefficients to tables, with cross-validation by structure.
``configtools.check``
    A look through the DFT calculations of a folder: potentials, settings,
    convergence and structures.
``configtools.vasp``
    Input for the frequency calculations of a jump.
"""
__version__ = "0.2.0"

from configtools import check, fit, generate, neb, pred, table, vasp
from configtools.config import Config

__all__ = ["Config", "check", "fit", "generate", "neb", "pred", "table", "vasp"]
