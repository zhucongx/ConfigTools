"""A configuration: a periodic cell, the sites of a lattice and the element on every site.

As in LatticeMonteCarlo there is one class for all uses.  The sites stay where
they are; what changes in a jump is which atom sits on which site.  ``"X"`` is
the vacancy.

    from configtools import Config

    config = Config.read("start.cfg")            # CFG or POSCAR, by its content
    config.symbols                                # element of every site
    config.neighbors(1)[config.vacancy]           # first neighbors of the vacancy
    config.jump(config.vacancy, site)             # the atom of the site moves into the vacancy
    config.write("end.cfg")
"""
from __future__ import annotations

import collections
import copy
import os
import typing

import numpy as np
from scipy.spatial import cKDTree

from configtools.atomic_mass import get_atomic_mass

__all__ = ["Config", "SHELL_CUTOFFS", "VACANCY"]

VACANCY = "X"

#: Upper limits (and for the second shell also a lower gap) of the distances of
#: the first seven neighbor shells, in Angstrom, for fcc with a lattice
#: constant near 4.05 A; the same numbers as in LatticeMonteCarlo.
SHELL_CUTOFFS = (3.5, 4.5, 5.3, 5.9, 6.5, 7.1, 7.6)
_SECOND_SHELL_GAP = 4.8  # nothing between 4.5 and 4.8 belongs to a shell


class Config:
    """A periodic cell with sites and the elements on them.

    Parameters
    ----------
    basis
        The three cell vectors as the rows of a 3 x 3 array, in Angstrom.
    positions
        Positions of the sites, one row per site: relative to the cell
        vectors, or Cartesian when ``cartesian`` is true.
    symbols
        Element of every site; ``"X"`` for a vacancy.
    pbc
        Whether the cell repeats along each of its vectors.
    """

    def __init__(self, basis, positions, symbols, cartesian: bool = False, pbc=(True, True, True)):
        self.basis = np.array(basis, dtype=float).reshape(3, 3)
        positions = np.array(positions, dtype=float).reshape(-1, 3)
        self.positions = np.linalg.solve(self.basis.T, positions.T).T if cartesian else positions
        self.symbols = np.array(list(symbols), dtype=object)
        if len(self.symbols) != len(self.positions):
            raise ValueError(f"{len(self.positions)} positions but {len(self.symbols)} symbols")
        self.pbc = tuple(bool(p) for p in pbc)
        #: number of the atom on every site; atoms keep their number when they jump
        self.atom_ids = np.arange(len(self.symbols))
        self._neighbors = None

    # ------------------------------------------------------------ basic facts
    def __len__(self) -> int:
        return len(self.symbols)

    def __repr__(self) -> str:
        counts = ", ".join(f"{n} {e}" for e, n in self.counts.items())
        return f"Config({len(self)} sites: {counts})"

    def copy(self) -> "Config":
        return copy.deepcopy(self)

    @property
    def cartesian(self) -> np.ndarray:
        """Cartesian positions of the sites, one row per site."""
        return self.positions @ self.basis

    @property
    def volume(self) -> float:
        return float(abs(np.linalg.det(self.basis)))

    @property
    def counts(self) -> typing.Dict[str, int]:
        """Number of sites of every element, in alphabetical order; the vacancy counts as ``"X"``."""
        return dict(sorted(collections.Counter(self.symbols.tolist()).items()))

    @property
    def elements(self) -> typing.List[str]:
        """The elements of the configuration without the vacancy, in alphabetical order."""
        return sorted(set(self.symbols.tolist()) - {VACANCY})

    @property
    def system(self) -> str:
        """The elements joined by hyphens, such as ``"Al-Mg-Zn"``."""
        return "-".join(self.elements)

    @property
    def masses(self) -> np.ndarray:
        return np.array([0.0 if s == VACANCY else get_atomic_mass(s) for s in self.symbols])

    @property
    def vacancy(self) -> int:
        """The site of the vacancy; an error if there is none or more than one."""
        sites = np.flatnonzero(self.symbols == VACANCY)
        if len(sites) != 1:
            raise ValueError(f"the configuration has {len(sites)} vacancies")
        return int(sites[0])

    def site_of_atom(self, atom_id: int) -> int:
        return int(np.flatnonzero(self.atom_ids == atom_id)[0])

    # --------------------------------------------------------------- geometry
    def vector(self, first: int, second: int) -> np.ndarray:
        """Cartesian vector from one site to another, the shortest one in a periodic cell."""
        return self._minimum_image(self.positions[second] - self.positions[first]) @ self.basis

    def distance(self, first: int, second: int) -> float:
        return float(np.linalg.norm(self.vector(first, second)))

    def _minimum_image(self, delta: np.ndarray) -> np.ndarray:
        delta = np.array(delta, dtype=float)
        for axis, periodic in enumerate(self.pbc):
            if periodic:
                delta[..., axis] -= np.floor(delta[..., axis] + 0.5)
        return delta

    def wrap(self) -> None:
        """Bring all sites into the cell along the periodic directions."""
        for axis, periodic in enumerate(self.pbc):
            if periodic:
                column = self.positions[:, axis] - np.floor(self.positions[:, axis])
                column[column >= 1.0] = 0.0
                self.positions[:, axis] = column
        self._neighbors = None

    # -------------------------------------------------------------- neighbors
    def neighbor_table(self, cutoffs: typing.Sequence[float]) -> typing.List[typing.List[np.ndarray]]:
        """For every cutoff a list with the neighbors of every site between the previous cutoff and this one.

        The cutoffs are distances in Angstrom in ascending order.  Every site
        of a periodic image counts, so a small cell gives the right numbers.
        """
        cutoffs = np.asarray(cutoffs, dtype=float)
        if np.any(np.diff(cutoffs) <= 0):
            raise ValueError("the cutoffs have to ascend")
        pairs, distances = self._pairs_within(float(cutoffs[-1]))
        shell = np.searchsorted(cutoffs, distances, side="left")
        table = []
        for number in range(len(cutoffs)):
            chosen = pairs[shell == number]
            order = np.lexsort((chosen[:, 1], chosen[:, 0]))
            chosen = chosen[order]
            starts = np.searchsorted(chosen[:, 0], np.arange(len(self) + 1))
            table.append([chosen[starts[i]:starts[i + 1], 1] for i in range(len(self))])
        return table

    def _pairs_within(self, cutoff: float):
        """All ordered pairs (site, neighbor) closer than the cutoff, with their distances."""
        cartesian = self.cartesian
        # the images of the cell that can hold a neighbor
        heights = self.volume / np.linalg.norm(np.cross(self.basis[[1, 2, 0]], self.basis[[2, 0, 1]]), axis=1)
        reach = [int(np.ceil(cutoff / h)) if periodic else 0 for h, periodic in zip(heights, self.pbc)]
        shifts = np.array([[i, j, k] for i in range(-reach[0], reach[0] + 1)
                           for j in range(-reach[1], reach[1] + 1) for k in range(-reach[2], reach[2] + 1)])
        tree = cKDTree(cartesian)
        first, second, lengths = [], [], []
        for shift in shifts:
            moved = cartesian + shift @ self.basis
            near = tree.query_ball_point(moved, cutoff)
            for site, found in enumerate(near):
                if not found:
                    continue
                found = np.asarray(found)
                d = np.linalg.norm(cartesian[found] - moved[site], axis=1)
                # everything but the site itself; two sites at one place are a pair
                keep = (found != site) | bool(np.any(shift != 0))
                # "site" of the moved image is a neighbor of the sites found
                first.append(found[keep])
                second.append(np.full(int(keep.sum()), site))
                lengths.append(d[keep])
        if not first:
            return np.zeros((0, 2), dtype=int), np.zeros(0)
        return np.column_stack((np.concatenate(first), np.concatenate(second))), np.concatenate(lengths)

    def neighbors(self, shell: int) -> typing.List[np.ndarray]:
        """Neighbors of every site in one of the first seven shells of fcc (1 is the nearest)."""
        if self._neighbors is None:
            cutoffs = [SHELL_CUTOFFS[0], SHELL_CUTOFFS[1], _SECOND_SHELL_GAP, *SHELL_CUTOFFS[2:]]
            table = self.neighbor_table(cutoffs)
            del table[2]  # the gap after the second shell
            self._neighbors = table
        return self._neighbors[shell - 1]

    def shell_of(self, first: int, second: int) -> int:
        """Which neighbor shell (1 to 7) two sites are in, or 0 if they are farther apart."""
        for shell in range(1, len(SHELL_CUTOFFS) + 1):
            if second in self.neighbors(shell)[first]:
                return shell
        return 0

    # ------------------------------------------------------------------ change
    def jump(self, first: int, second: int) -> None:
        """Exchange the atoms of two sites."""
        self.symbols[[first, second]] = self.symbols[[second, first]]
        self.atom_ids[[first, second]] = self.atom_ids[[second, first]]

    def jumped(self, first: int, second: int) -> "Config":
        """A copy in which the atoms of two sites have changed places."""
        other = Config(self.basis, self.positions, self.symbols, pbc=self.pbc)
        other.atom_ids = self.atom_ids.copy()
        other._neighbors = self._neighbors
        other.jump(first, second)
        return other

    def delete(self, sites: typing.Iterable[int]) -> None:
        keep = np.setdiff1d(np.arange(len(self)), np.asarray(list(sites), dtype=int))
        self.positions, self.symbols, self.atom_ids = self.positions[keep], self.symbols[keep], self.atom_ids[keep]
        self._neighbors = None

    def sort_sites(self) -> None:
        """Order the sites by x, then y, then z, as LatticeMonteCarlo does when it reads a structure."""
        rounded = np.round(self.positions, 9)
        order = np.lexsort((rounded[:, 2], rounded[:, 1], rounded[:, 0]))
        self.positions, self.symbols, self.atom_ids = self.positions[order], self.symbols[order], self.atom_ids[order]
        self._neighbors = None

    def embed(self, other: "Config", overlap: float = 1.0) -> None:
        """Put another structure into this one.

        The sites of ``other`` are placed at their Cartesian positions.  A
        site of this configuration that lies closer than ``overlap`` Angstrom
        to one of them takes its element; the other sites of ``other`` are
        added as new sites.
        """
        added = np.linalg.solve(self.basis.T, other.cartesian.T).T
        own = len(self)
        combined = Config(self.basis, np.vstack((self.positions, added)),
                          np.concatenate((self.symbols, other.symbols)), pbc=self.pbc)
        combined.wrap()
        pairs, _ = combined._pairs_within(overlap)
        replaced = {}
        for a, b in pairs:
            if a < own <= b:
                replaced[int(b)] = int(a)
        for new, old in replaced.items():
            combined.symbols[old] = combined.symbols[new]
        keep = np.setdiff1d(np.arange(len(combined)), list(replaced))
        self.positions, self.symbols = combined.positions[keep], combined.symbols[keep]
        self.atom_ids = np.arange(len(self.symbols))
        self._neighbors = None

    # ------------------------------------------------------------------- files
    @classmethod
    def read(cls, filename) -> "Config":
        """Read a CFG file (as LatticeMonteCarlo writes it) or a POSCAR; the content decides."""
        with open(filename) as f:
            first = f.readline()
        return cls.read_cfg(filename) if first.startswith("Number of particles") else cls.read_poscar(filename)

    @classmethod
    def read_cfg(cls, filename) -> "Config":
        with open(filename) as f:
            lines = f.read().split("\n")
        number = int(lines[0].split("=")[1])
        scale = float(lines[1].split()[2])
        basis = np.array([float(lines[2 + i].split()[2]) for i in range(9)]).reshape(3, 3) * scale
        start = next(i for i, line in enumerate(lines) if line.startswith("entry_count")) + 1
        symbols, positions = [], []
        for atom in range(number):
            symbols.append(lines[start + 3 * atom + 1].split()[0])
            positions.append([float(x) for x in lines[start + 3 * atom + 2].split()[:3]])
        config = cls(basis, positions, symbols)
        config.wrap()
        return config

    def write_cfg(self, filename) -> None:
        """Write a CFG file that LatticeMonteCarlo and OVITO read."""
        lines = [f"Number of particles = {len(self)}", "A = 1.0 Angstrom (basic length-scale)"]
        lines += [f"H0({i + 1},{j + 1}) = {self.basis[i, j]} A" for i in range(3) for j in range(3)]
        lines += [".NO_VELOCITY.", "entry_count = 3"]
        for mass, symbol, position in zip(self.masses, self.symbols, self.positions):
            lines += [str(mass), symbol, " ".join("%.16f" % x for x in position)]
        with open(filename, "w") as f:
            f.write("\n".join(lines) + "\n")

    @classmethod
    def read_poscar(cls, filename) -> "Config":
        with open(filename) as f:
            lines = f.read().split("\n")
        basis = np.array([line.split()[:3] for line in lines[2:5]], dtype=float) * float(lines[1])
        elements, numbers = lines[5].split(), [int(n) for n in lines[6].split()]
        row = 8 if lines[7].strip()[0] in "Ss" else 7
        direct = lines[row].strip()[0] in "Dd"
        total = sum(numbers)
        positions = np.array([line.split()[:3] for line in lines[row + 1:row + 1 + total]], dtype=float)
        symbols = [e for e, n in zip(elements, numbers) for _ in range(n)]
        config = cls(basis, positions, symbols, cartesian=not direct)
        config.wrap()
        return config

    def write_poscar(self, filename, free_sites: typing.Optional[typing.Iterable[int]] = None) -> None:
        """Write a POSCAR without the vacancies, the atoms grouped by element.

        With ``free_sites`` the file uses selective dynamics, and only the
        atoms of these sites may move.
        """
        free = None if free_sites is None else set(int(s) for s in free_sites)
        lines = ["#comment", "1.0"] + [" ".join(str(x) for x in row) for row in self.basis]
        groups = {e: np.flatnonzero(self.symbols == e) for e in self.elements}
        lines += [" ".join(groups), " ".join(str(len(sites)) for sites in groups.values())]
        if free is not None:
            lines.append("selective")
        lines.append("Direct")
        for sites in groups.values():
            for site in sites:
                flags = "" if free is None else (" T T T" if int(site) in free else " F F F")
                lines.append(" ".join("%.16f" % x for x in self.positions[site]) + flags)
        with open(filename, "w") as f:
            f.write("\n".join(lines) + "\n")

    def poscar_order(self) -> np.ndarray:
        """The sites in the order in which :meth:`write_poscar` writes their atoms."""
        return np.concatenate([np.flatnonzero(self.symbols == e) for e in self.elements])

    def write(self, filename) -> None:
        """Write a CFG file, or a POSCAR when the file name says POSCAR, CONTCAR or .vasp."""
        name = os.path.basename(str(filename))
        if "POSCAR" in name or "CONTCAR" in name or name.endswith(".vasp"):
            self.write_poscar(filename)
        else:
            self.write_cfg(filename)

    # --------------------------------------------------------------------- ASE
    @classmethod
    def from_ase(cls, atoms) -> "Config":
        return cls(np.array(atoms.get_cell()), atoms.get_scaled_positions(wrap=False),
                   atoms.get_chemical_symbols(), pbc=atoms.get_pbc())

    def to_ase(self):
        """An ASE Atoms object; vacancies are left out."""
        import ase

        keep = self.symbols != VACANCY
        return ase.Atoms(symbols=self.symbols[keep].tolist(), positions=self.cartesian[keep], cell=self.basis,
                         pbc=self.pbc)
