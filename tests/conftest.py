"""Shared pieces of the tests: the input structures and the reference results."""
import functools
import gzip
import itertools
import json
from pathlib import Path

import numpy as np

from configtools import Config

DATA = Path(__file__).resolve().parent / "data"
REFERENCE = Path(__file__).resolve().parent / "reference"
LATTICE_CONSTANT = 4.046

#: name of a structure in tests/data and the elements it is encoded with
STRUCTURES = [
    ("forward", ("Al", "Mg", "Zn")),
    ("backward", ("Al", "Mg", "Zn")),
    ("random_AlMgZn", ("Al", "Mg", "Zn")),
    ("random_AlCuMgZn", ("Al", "Cu", "Mg", "Zn")),
]

#: neighbors of a site of an fcc lattice in the first seven shells
FCC_SHELL_SIZES = [12, 6, 24, 12, 24, 8, 48]


@functools.lru_cache(maxsize=None)
def load_reference(name):
    """Results of the code as it was before the package existed (commit fd24745).

    They were written with the encoders of that time; the present code has to
    give the same numbers.
    """
    with gzip.open(REFERENCE / f"{name}.json.gz", "rt") as f:
        return json.load(f)


@functools.lru_cache(maxsize=None)
def _read(name):
    return Config.read(DATA / f"{name}.cfg")


def read_structure(name) -> Config:
    """A structure of tests/data.  The tests must not change what they get here."""
    return _read(name)


def cubic_operations():
    """The 48 rotations and mirrors that map a cubic cell onto itself."""
    operations = []
    for permutation in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            matrix = np.zeros((3, 3))
            for row in range(3):
                matrix[row, permutation[row]] = signs[row]
            operations.append(matrix)
    return operations


def transformed(config: Config, matrix, shift, order=None) -> Config:
    """The same alloy turned or mirrored about the cell center, shifted, and with its sites renumbered."""
    positions = (config.positions - 0.5) @ matrix.T + 0.5 + shift
    result = Config(config.basis, positions, config.symbols)
    result.wrap()
    if order is not None:
        result.positions, result.symbols = result.positions[order], result.symbols[order]
    return result
