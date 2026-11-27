"""From a folder of NEB results to a table of features and DFT results.

A folder holds ``barriers.txt`` with one line per calculation, and for line
``i`` a folder ``config<i>`` with the lattice states ``start.cfg`` and
``end.cfg`` and the relaxed structures ``CONTCAR_start`` and ``CONTCAR_end``.
Every calculation gives two rows of the table, one for the jump and one for
the jump back; :data:`COLUMNS` names their entries.

    from configtools import table

    if __name__ == "__main__":
        rows = table.build({"Al", "Mg", "Zn"}, "data/raw/all_data_neb_AlMgZn", jobs=6)
        rows.to_pickle("AlMgZn_compiled.pkl", compression="gzip")
"""
import os
import typing

import numpy as np
import pandas as pd
from tqdm import tqdm

from configtools.config import Config
from configtools.pred.features import bond_counts, cluster_features, jump_environment

__all__ = ["build", "write", "read", "find_jump", "COLUMNS"]

#: The columns of a table.  Energies in eV, distances in Angstrom.
COLUMNS = [
    "index",                        # number of the calculation
    "migration_atom",               # element that jumps
    "migration_system",             # elements of the cell, such as "Al-Mg-Zn"
    "migration_barriers",           # barrier of the jump
    "energy_difference",            # energy after the jump minus energy before
    "e0",                           # mean of the barriers of the jump and the jump back
    "energy_start", "energy_end",   # DFT energies of the two states
    "distance",                     # distance the atom travels between the relaxed states
    "high_dim_distance",            # distance of the two relaxed states in the space of all atoms
    "min_erg_distance",             # length of the path through the images
    "saddle_force",                 # force along the path at the highest image
    "one_hot_encode_forward_mmm", "one_hot_encode_backward_mmm",   # surroundings of the jump, mmm
    "one_hot_encode_forward_mm2", "one_hot_encode_backward_mm2",   # surroundings of the jump, mm2
    "bond_change_encode_forward", "bond_change_encode_backward",   # change of the bond counts
    "cluster_expansion_start", "cluster_expansion_end",            # cluster expansion of the two states
    "cluster_expansion_forward", "cluster_expansion_backward",     # and its change
    "distance_list", "energy_list",  # positions and energies of the images along the path
]


def find_jump(start: Config, end: Config) -> typing.Tuple[int, int]:
    """The vacancy and the atom that change places between two lattice states with the same numbering."""
    moved = np.linalg.norm(start._minimum_image(end.positions - start.positions), axis=1)
    first, second = np.argsort(-moved, kind="stable")[:2]
    return (int(first), int(second)) if start.symbols[first] == "X" else (int(second), int(first))


def _travel(start: Config, end: Config) -> float:
    """Distance of the atom that moves farthest between two relaxed states."""
    delta = start._minimum_image(end.positions - start.positions)
    atom = int(np.argsort(-np.einsum("ij,ij->i", delta, delta), kind="stable")[0])
    vector = delta[atom].dot(start.basis)
    return float(np.sqrt(np.inner(vector, vector)))


def _rows(elements, path, index, line):
    folder = os.path.join(path, f"config{index}")
    relaxed_start = Config.read_poscar(os.path.join(folder, "CONTCAR_start"))
    if not set(relaxed_start.elements) <= set(elements):
        return []
    distance = _travel(relaxed_start, Config.read_poscar(os.path.join(folder, "CONTCAR_end")))
    start = Config.read_cfg(os.path.join(folder, "start.cfg"))
    end = Config.read_cfg(os.path.join(folder, "end.cfg"))
    vacancy, atom = int(line["VacID"]), int(line["JumpID"])
    if (vacancy, atom) != find_jump(start, end):
        raise ValueError(f"config{index}: barriers.txt names the jump ({vacancy}, {atom}), "
                         f"the two states differ by {find_jump(start, end)}")
    forward, backward = float(line["ERGforward"]), float(line["ERGbackward"])
    images = [key for key in line if key.startswith("DIST") and key != "DIST"]
    distances = np.array([line[key] for key in images], dtype=float)
    energies = np.array([line["ERG" + key[4:]] for key in images], dtype=float)
    mmm, mm2 = jump_environment("mmm"), jump_environment("mm2")
    there = {"mmm": mmm.encode(start, vacancy, atom, elements).tolist(), "mm2": mm2.encode(start, vacancy, atom, elements).tolist()}
    back = {"mmm": mmm.encode(end, vacancy, atom, elements).tolist(), "mm2": mm2.encode(end, vacancy, atom, elements).tolist()}
    bonds_start, bonds_end = bond_counts(start, elements), bond_counts(end, elements)
    expansion_start, expansion_end = cluster_features(start, elements), cluster_features(end, elements)
    common = [index, start.symbols[atom], start.system]
    shared = [distance, float(line["DIST"])]
    force = line["FORCEsaddle"]
    return [
        common + [forward, forward - backward, 0.5 * (forward + backward), line["ERGstartshow"], line["ERGendshow"]]
        + shared + [distances[-1], force, there["mmm"], back["mmm"], there["mm2"], back["mm2"],
                    (bonds_end - bonds_start).tolist(), (bonds_start - bonds_end).tolist(),
                    expansion_start.tolist(), expansion_end.tolist(),
                    (expansion_end - expansion_start).tolist(), (expansion_start - expansion_end).tolist(),
                    distances, energies],
        common + [backward, backward - forward, 0.5 * (forward + backward), line["ERGendshow"], line["ERGstartshow"]]
        + shared + [(distances[-1] - distances)[::-1][-1], force, back["mmm"], there["mmm"], back["mm2"], there["mm2"],
                    (bonds_start - bonds_end).tolist(), (bonds_end - bonds_start).tolist(),
                    expansion_end.tolist(), expansion_start.tolist(),
                    (expansion_start - expansion_end).tolist(), (expansion_end - expansion_start).tolist(),
                    (distances[-1] - distances)[::-1], (energies - energies[-1])[::-1]],
    ]


def _part(arguments):
    elements, path, indices, lines = arguments
    return [row for index, line in zip(indices, lines) for row in _rows(elements, path, index, line)]


def build(elements: typing.Iterable[str], path, indices: typing.Optional[typing.Iterable[int]] = None,
          jobs: int = 1, progress: bool = True) -> pd.DataFrame:
    """Build the table of a folder of NEB results.

    A calculation with an element that is not in ``elements`` is left out.
    ``indices`` restricts the table to some calculations.  ``jobs`` processes
    share the work; a script that uses more than one has to guard its entry
    point with ``if __name__ == "__main__":``.
    """
    elements = tuple(sorted(elements))
    path = str(path)
    barriers = pd.read_csv(os.path.join(path, "barriers.txt"), sep="\t")
    indices = list(range(len(barriers)) if indices is None else indices)
    lines = [barriers.loc[i].to_dict() for i in indices]
    size = max(1, min(16, len(indices) // (4 * max(jobs, 1)) + 1))
    chunks = [(elements, path, indices[i:i + size], lines[i:i + size]) for i in range(0, len(indices), size)]
    if jobs > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(jobs) as pool:
            parts = list(tqdm(pool.map(_part, chunks), total=len(chunks), disable=not progress))
    else:
        parts = [_part(chunk) for chunk in tqdm(chunks, disable=not progress)]
    return pd.DataFrame([row for part in parts for row in part], columns=COLUMNS)


def write(rows: pd.DataFrame, filename) -> None:
    """Write a table as a gzipped pickle."""
    rows.to_pickle(filename, compression="gzip")


def read(filename) -> pd.DataFrame:
    """Read a table."""
    return pd.read_pickle(filename, compression="gzip")
