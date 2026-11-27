"""Shared pieces of the tests: the input structures and the reference results."""
import functools
import gzip
import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from configtools import cfg

DATA = Path(__file__).resolve().parent / "data"
REFERENCE = Path(__file__).resolve().parent / "reference"

#: name of a structure in tests/data and the elements it is encoded with
STRUCTURES = [
    ("forward", ("Al", "Mg", "Zn")),
    ("backward", ("Al", "Mg", "Zn")),
    ("random_AlMgZn", ("Al", "Mg", "Zn")),
    ("random_AlCuMgZn", ("Al", "Cu", "Mg", "Zn")),
]

#: neighbors of a site of an fcc lattice in the first seven shells
FCC_SHELL_SIZES = [12, 6, 24, 12, 24, 8, 48]
SHELLS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh")


@functools.lru_cache(maxsize=None)
def load_reference(name):
    """The results that the code of commit fd24745 gave; see tests/reference/make_reference.py."""
    with gzip.open(REFERENCE / f"{name}.json.gz", "rt") as f:
        return json.load(f)


@functools.lru_cache(maxsize=None)
def _read(name):
    return cfg.read_config(str(DATA / f"{name}.cfg"))


def read_structure(name):
    """A structure of tests/data.  The tests must not change what they get here."""
    return _read(name)


def neighbor_lists(config):
    return [[sorted(getattr(atom, f"{shell}_nearest_neighbor_list")) for shell in SHELLS]
            for atom in config.atom_list]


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


def transformed(config, matrix, shift):
    """The same alloy after a rotation or mirror about the cell center and a shift.

    Atom ids and elements stay, so a jump pair keeps its meaning; the neighbor
    lists are found anew, in another order.
    """
    atoms = []
    for atom in config.atom_list:
        position = (atom.fractional_position - 0.5) @ matrix.T + 0.5 + shift
        position = position - np.floor(position + 1e-9)
        position[position < 0] = 0.0
        atoms.append(cfg.Atom(atom.atom_id, atom.mass, atom.elem_type, *position))
    result = cfg.Config(config.basis.copy(), atoms)
    result.convert_fractional_to_cartesian()
    result.update_neighbors()
    return result


@pytest.fixture(scope="session")
def data_dir():
    return DATA
