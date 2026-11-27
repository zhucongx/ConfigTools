"""Generators of fcc, bcc and ordered structures, and of random alloys.

Every generator takes the elements as symbols, the number of unit cells of the
structure along x, y and z, and the lattice constant of the underlying fcc or
bcc lattice in Angstrom:

    from configtools import generate

    matrix = generate.fcc111("Al", (8, 5, 3), 4.046)       # x [1-10], y [11-2], z [111]
    particle = generate.l12("Mg", "Zn", (2, 2, 2), 4.046)
    generate.embed_fcc001_in_fcc111(matrix, particle)       # the particle replaces atoms of the matrix
    alloy = generate.random_alloy("Al", {"Mg": 800, "Zn": 800}, (20, 20, 20), 4.046, seed=1)
"""
import typing

import numpy as np

from configtools.config import VACANCY, Config

__all__ = ["fcc001", "fcc111", "bcc001", "bcc111", "l10", "l11", "l12", "l10star", "l12star", "z1", "w2", "ch", "b2",
           "l21", "l22", "embed_fcc001_in_fcc111", "random_alloy"]

Factor = typing.Tuple[int, int, int]


def _build(elements: typing.Sequence[str], factor: Factor, lattice_constant: float, cell: typing.Sequence[float],
           sites: typing.Sequence[typing.Sequence[typing.Tuple[float, float, float]]]) -> Config:
    """Repeat a unit, whose edges are ``cell`` lattice constants long, ``factor`` times."""
    nx, ny, nz = factor
    symbols, positions = [], []
    for x in range(nx):
        for y in range(ny):
            for z in range(nz):
                for element, element_sites in zip(elements, sites):
                    for dx, dy, dz in element_sites:
                        symbols.append(element)
                        positions.append([(x + dx) / nx, (y + dy) / ny, (z + dz) / nz])
    basis = np.diag(lattice_constant * np.array(factor) * np.array(cell, dtype=float))
    return Config(basis, positions, symbols)


def fcc001(element: str, factor: Factor, lattice_constant: float) -> Config:
    """fcc with x [100], y [010], z [001]."""
    sites = [(0, 0, 0), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5)]
    return _build([element], factor, lattice_constant, (1, 1, 1), [sites])


def fcc111(element: str, factor: Factor, lattice_constant: float) -> Config:
    """fcc with x [1-10], y [11-2], z [111]."""
    sites = [(0, 0, 0), (0, 2 / 3, 2 / 3), (0, 1 / 3, 1 / 3),
                      (0.5, 5 / 6, 1 / 3), (0.5, 1 / 6, 2 / 3), (0.5, 0.5, 0)]
    return _build([element], factor, lattice_constant, (np.sqrt(2) / 2, np.sqrt(6) / 2, np.sqrt(3)), [sites])


def bcc001(element: str, factor: Factor, lattice_constant: float) -> Config:
    """bcc with x [100], y [010], z [001]."""
    sites = [(0, 0, 0), (0.5, 0.5, 0.5)]
    return _build([element], factor, lattice_constant, (1, 1, 1), [sites])


def bcc111(element: str, factor: Factor, lattice_constant: float) -> Config:
    """bcc with x [1-10], y [11-2], z [111]."""
    sites = [(0, 0, 0), (0, 2 / 3, 2 / 3), (0, 1 / 3, 1 / 3),
                      (0.5, 5 / 6, 1 / 3), (0.5, 1 / 6, 2 / 3), (0.5, 0.5, 0)]
    return _build([element], factor, lattice_constant, (np.sqrt(2), np.sqrt(6), np.sqrt(3) / 2), [sites])


def l10(element1: str, element2: str, factor: Factor, lattice_constant: float) -> Config:
    """L1_0 on fcc: layers of the two elements alternate along z (1 : 1)."""
    sites1 = [(0, 0, 0), (0.5, 0.5, 0)]
    sites2 = [(0.5, 0, 0.5), (0, 0.5, 0.5)]
    return _build([element1, element2], factor, lattice_constant, (1, 1, 1), [sites1, sites2])


def l11(element1: str, element2: str, factor: Factor, lattice_constant: float) -> Config:
    """L1_1 on fcc: layers of the two elements alternate along [111] (1 : 1)."""
    sites1 = [(0.25, 0.25, 0.00), (0.25, 0.00, 0.25), (0.00, 0.25, 0.25),
                       (0.00, 0.00, 0.50), (0.00, 0.50, 0.00), (0.25, 0.75, 0.50),
                       (0.25, 0.50, 0.75), (0.00, 0.75, 0.75), (0.50, 0.00, 0.00),
                       (0.75, 0.25, 0.50), (0.75, 0.00, 0.75), (0.50, 0.25, 0.75),
                       (0.75, 0.75, 0.00), (0.75, 0.50, 0.25), (0.50, 0.75, 0.25),
                       (0.50, 0.50, 0.50)]
    sites2 = [(0.00, 0.00, 0.00), (0.25, 0.25, 0.50), (0.25, 0.00, 0.75),
                       (0.00, 0.25, 0.75), (0.25, 0.75, 0.00), (0.25, 0.50, 0.25),
                       (0.00, 0.75, 0.25), (0.00, 0.50, 0.50), (0.75, 0.25, 0.00),
                       (0.75, 0.00, 0.25), (0.50, 0.25, 0.25), (0.50, 0.00, 0.50),
                       (0.50, 0.50, 0.00), (0.75, 0.75, 0.50), (0.75, 0.50, 0.75),
                       (0.50, 0.75, 0.75)]
    return _build([element1, element2], factor, lattice_constant, (2, 2, 2), [sites1, sites2])


def l12(element1: str, element2: str, factor: Factor, lattice_constant: float) -> Config:
    """L1_2 on fcc: the first element on the corners, the second on the faces (1 : 3)."""
    sites1 = [(0, 0, 0)]
    sites2 = [(0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5)]
    return _build([element1, element2], factor, lattice_constant, (1, 1, 1), [sites1, sites2])


def l10star(element1: str, element2: str, factor: Factor, lattice_constant: float) -> Config:
    """L1_0* on fcc (1 : 1)."""
    sites1 = [(0, 0, 0), (0.5, 0, 0), (0.75, 0.5, 0), (0.25, 0, 0.5)]
    sites2 = [(0.25, 0.5, 0), (0.75, 0, 0.5), (0, 0.5, 0.5), (0.5, 0.5, 0.5)]
    return _build([element1, element2], factor, lattice_constant, (2, 1, 1), [sites1, sites2])


def l12star(element1: str, element2: str, factor: Factor, lattice_constant: float) -> Config:
    """L1_2* on fcc (1 : 3)."""
    sites1 = [(0.5, 0.5, 0.5), (0.0, 0.0, 0.0), (0.75, 0.0, 0.0), (0.25, 0.5, 0.5)]
    sites2 = [(0.125, 0.5, 0.0), (0.25, 0.0, 0.0), (0.375, 0.5, 0.0), (0.5, 0.0, 0.0),
                       (0.625, 0.5, 0.0), (0.875, 0.5, 0.0), (0.0, 0.5, 0.5), (0.125, 0.0, 0.5),
                       (0.375, 0.0, 0.5), (0.625, 0.0, 0.5), (0.75, 0.5, 0.5), (0.875, 0.0, 0.5)]
    return _build([element1, element2], factor, lattice_constant, (4, 1, 1), [sites1, sites2])


def z1(element1: str, element2: str, factor: Factor, lattice_constant: float) -> Config:
    """Z1 on fcc (1 : 3)."""
    sites1 = [(0.5, 0.5, 0.0), (0.0, 0.0, 0.0)]
    sites2 = [(0.0, 0.5, 0.25), (0.5, 0.0, 0.25), (0.0, 0.0, 0.5),
                       (0.5, 0.5, 0.5), (0.0, 0.5, 0.75), (0.5, 0.0, 0.75)]
    return _build([element1, element2], factor, lattice_constant, (1, 1, 2), [sites1, sites2])


def _layered(element1: str, element2: str, factor: Factor, lattice_constant: float,
             direction: typing.Tuple[int, int, int]) -> Config:
    """fcc with two layers of each element in turn along ``direction``."""
    config = fcc001(element1, factor, lattice_constant)
    grid = np.rint(2 * config.positions * np.array(factor)).astype(int)
    height = grid @ np.array(direction)
    if not np.any(height % 2):  # the planes of this direction contain only even heights
        height //= 2
    config.symbols[height % 4 >= 2] = element2
    return config


def w2(element1: str, element2: str, factor: Factor, lattice_constant: float) -> Config:
    """W2 on fcc: two layers of each element in turn along [113] (1 : 1).

    ``factor`` counts fcc cells.  The structure repeats after four cells along
    every axis; a smaller block is not periodic and is meant to be embedded.
    """
    return _layered(element1, element2, factor, lattice_constant, (1, 1, 3))


def ch(element1: str, element2: str, factor: Factor, lattice_constant: float) -> Config:
    """CH ("40", the chalcopyrite order) on fcc: two layers of each element in turn along [201] (1 : 1).

    ``factor`` counts fcc cells.  The structure repeats after one cell along x
    and y and two along z; a block with an odd number of cells along z is not
    periodic and is meant to be embedded.
    """
    return _layered(element1, element2, factor, lattice_constant, (2, 0, 1))


def b2(element1: str, element2: str, factor: Factor, lattice_constant: float) -> Config:
    """B2 on bcc: the first element on the corners, the second in the centers (1 : 1)."""
    sites1 = [(0.00, 0.00, 0.00)]
    sites2 = [(0.50, 0.50, 0.50)]
    return _build([element1, element2], factor, lattice_constant, (1, 1, 1), [sites1, sites2])


def l21(element1: str, element2: str, element3: str, factor: Factor, lattice_constant: float) -> Config:
    """L2_1 on bcc, the Heusler structure (1 : 1 : 2)."""
    sites1 = [(0.00, 0.00, 0.50), (0.00, 0.50, 0.00), (0.50, 0.00, 0.00),
                       (0.50, 0.50, 0.50)]
    sites2 = [(0.00, 0.00, 0.00), (0.00, 0.50, 0.50), (0.50, 0.00, 0.50),
                       (0.50, 0.50, 0.00)]
    sites3 = [(0.25, 0.25, 0.75), (0.25, 0.75, 0.75), (0.25, 0.75, 0.25),
                       (0.25, 0.25, 0.25), (0.75, 0.25, 0.25), (0.75, 0.75, 0.25),
                       (0.75, 0.75, 0.75), (0.75, 0.25, 0.75)]
    return _build([element1, element2, element3], factor, lattice_constant, (2, 2, 2), [sites1, sites2, sites3])


def l22(element1: str, element2: str, factor: Factor, lattice_constant: float) -> Config:
    """L2_2 on bcc (2 : 7)."""
    sites1 = [(0, 2 / 3, 0), (0, 1 / 3, 0), (1 / 3, 0, 0),
                       (0, 0, 2 / 3), (2 / 3, 0, 0), (0, 0, 1 / 3),
                       (1 / 2, 1 / 6, 1 / 2), (1 / 2, 5 / 6, 1 / 2), (5 / 6, 1 / 2, 1 / 2),
                       (1 / 2, 1 / 2, 1 / 6), (1 / 6, 1 / 2, 1 / 2), (1 / 2, 1 / 2, 5 / 6)]
    sites2 = [(1 / 6, 1 / 2, 1 / 6), (5 / 6, 1 / 2, 1 / 6), (5 / 6, 5 / 6, 1 / 6),
                       (1 / 3, 0, 1 / 3), (1 / 3, 1 / 3, 1 / 3), (5 / 6, 5 / 6, 1 / 2),
                       (1 / 6, 5 / 6, 5 / 6), (1 / 2, 5 / 6, 5 / 6), (1 / 3, 2 / 3, 2 / 3),
                       (1 / 2, 1 / 6, 1 / 6), (1 / 6, 1 / 6, 1 / 6), (1 / 6, 1 / 6, 1 / 2),
                       (1 / 3, 2 / 3, 0), (1 / 3, 2 / 3, 1 / 3), (1 / 6, 5 / 6, 1 / 6),
                       (0, 0, 0), (1 / 6, 5 / 6, 1 / 2), (1 / 6, 1 / 2, 5 / 6),
                       (0, 2 / 3, 1 / 3), (1 / 2, 5 / 6, 1 / 6), (2 / 3, 2 / 3, 1 / 3),
                       (2 / 3, 0, 2 / 3), (1 / 3, 0, 2 / 3), (1 / 3, 1 / 3, 2 / 3),
                       (5 / 6, 1 / 2, 5 / 6), (5 / 6, 5 / 6, 5 / 6), (1 / 3, 1 / 3, 0),
                       (2 / 3, 1 / 3, 1 / 3), (0, 1 / 3, 1 / 3), (5 / 6, 1 / 6, 1 / 6),
                       (0, 2 / 3, 2 / 3), (2 / 3, 2 / 3, 2 / 3), (2 / 3, 2 / 3, 0),
                       (5 / 6, 1 / 6, 1 / 2), (5 / 6, 1 / 6, 5 / 6), (2 / 3, 1 / 3, 2 / 3),
                       (1 / 2, 1 / 2, 1 / 2), (2 / 3, 1 / 3, 0), (2 / 3, 0, 1 / 3),
                       (1 / 2, 1 / 6, 5 / 6), (0, 1 / 3, 2 / 3), (1 / 6, 1 / 6, 5 / 6)]
    return _build([element1, element2], factor, lattice_constant, (3, 3, 3), [sites1, sites2])


def embed_fcc001_in_fcc111(matrix: Config, block: Config, overlap: float = 1.0) -> Config:
    """Put a structure with cubic axes into a matrix with axes [1-10], [11-2], [111].

    The block is turned into the orientation of the matrix and placed at its
    origin.  Its atoms take the place of the matrix atoms they fall on; the
    matrix is changed and returned.
    """
    rotation = np.array([[np.sqrt(2) / 2, -np.sqrt(2) / 2, 0],
                         [np.sqrt(6) / 6, np.sqrt(6) / 6, -np.sqrt(6) / 3],
                         [np.sqrt(3) / 3, np.sqrt(3) / 3, np.sqrt(3) / 3]])
    tiny = 10 * np.finfo(float).eps
    turned = Config(block.basis, block.cartesian @ rotation.T + tiny, block.symbols, cartesian=True)
    matrix.embed(turned, overlap)
    return matrix


def random_alloy(host: str, solutes: typing.Dict[str, int], factor: Factor, lattice_constant: float,
                 vacancies: int = 0, seed: typing.Optional[int] = None, orientation: str = "001") -> Config:
    """An fcc cell of the host with solute atoms, and vacancies if wanted, on random sites.

    ``solutes`` gives the number of atoms of every solute; ``orientation`` is
    ``"001"`` or ``"111"``.
    """
    config = (fcc001 if orientation == "001" else fcc111)(host, factor, lattice_constant)
    labels = [VACANCY] * vacancies + [symbol for symbol, number in solutes.items() for _ in range(number)]
    if len(labels) > len(config):
        raise ValueError(f"{len(labels)} atoms for {len(config)} sites")
    sites = np.random.default_rng(seed).permutation(len(config))[:len(labels)]
    config.symbols[sites] = labels
    return config
