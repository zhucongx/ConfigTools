"""Input files for the frequency calculations of a jump with VASP.

For the three states of a jump (start, end and saddle point) the atoms that
may move are freed step by step: first the atom that jumps alone, then with
the first, second and third neighbors of the jump, then all atoms.
"""
import typing

import numpy as np

from configtools.config import Config
from configtools.table import find_jump

__all__ = ["frequency_poscars", "write_incar", "INCAR"]

INCAR = """\
NWRITE = 2

PREC   = Accurate
ISYM   = 2
NELM   = 240
NELMIN = 4
ISIF   = 2

IBRION = 8

ISMEAR = 1
SIGMA  = 0.4

IALGO  = 38
LREAL  = .FALSE.
ENCUT  = 450.00
ENAUG  = 600.00
EDIFF  = 1e-8
ISPIN  = 1

LWAVE  = .FALSE.
LCHARG = .FALSE.
"""


def frequency_poscars(start_cfg, end_cfg, start_poscar, end_poscar,
                      relaxed: typing.Dict[str, typing.Any], prefix: typing.Dict[str, typing.Any]) -> None:
    """Write POSCARs with selective dynamics for the frequency calculations of one jump.

    ``start_cfg`` and ``end_cfg`` are the lattice states, ``start_poscar`` and
    ``end_poscar`` the structures that the relaxations started from (they
    tell which atom of the POSCAR order jumps).  ``relaxed`` maps a name of a
    state (for instance "initial", "final", "transition") to its relaxed
    structure, and ``prefix`` maps the same names to the file names to write:
    ``<prefix>``, ``<prefix>1``, ``<prefix>2``, ``<prefix>3`` and
    ``<prefix>all``.
    """
    start, end = Config.read_cfg(start_cfg), Config.read_cfg(end_cfg)
    first, last = Config.read_poscar(start_poscar), Config.read_poscar(end_poscar)
    moved = np.linalg.norm(first._minimum_image(last.positions - first.positions) @ first.basis, axis=1)
    free = {int(np.argmax(moved))}
    vacancy, atom = find_jump(start, end)
    structures = {name: Config.read_poscar(filename) for name, filename in relaxed.items()}

    def write(suffix, sites=None):
        for name, structure in structures.items():
            structure.write_poscar(str(prefix[name]) + suffix,
                                   free_sites=range(len(structure)) if sites is None else sites)

    write("", free)
    for shell in (1, 2, 3):
        around = {int(s) for end_site in (vacancy, atom) for s in start.neighbors(shell)[end_site]} - {vacancy}
        for site in around:
            # the atom of the POSCAR that sits on this lattice site
            delta = first._minimum_image(first.positions - start.positions[site])
            free.add(int(np.argmin(np.einsum("ij,ij->i", delta, delta))))
        write(str(shell), free)
    write("all")


def write_incar(filename) -> None:
    """Write the INCAR of a frequency calculation (finite differences, IBRION = 8)."""
    with open(filename, "w") as f:
        f.write(INCAR)
