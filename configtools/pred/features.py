"""Features of a configuration and of the surroundings of a jump.

Three kinds, all for fcc lattices:

* :func:`cluster_features`: the cluster expansion of a whole configuration,
  the fractions of its sites, pairs and triplets of every kind.  The energy is
  linear in them.
* :class:`JumpEnvironment`: one-hot encodings of the sites around a vacancy
  and the atom that jumps into it, averaged over the sites and pairs that the
  symmetry of the jump makes equivalent.  ``"mmm"`` does not tell the two
  ends of the jump apart (used for the path length), ``"mm2"`` does (used for
  the curvatures).
* :func:`bond_counts` and :func:`bond_change`: numbers of bonds between the
  elements in the first seven shells.
"""
import functools
import itertools
import math
import typing

import numpy as np
from scipy import sparse

from configtools.config import VACANCY, Config

__all__ = ["cluster_feature_names", "cluster_features", "JumpEnvironment", "bond_counts", "bond_change"]

#: sizes of the first three shells of fcc
_SHELL_SIZES = (12, 6, 24)


def _dense_neighbors(config: Config, shell: int) -> np.ndarray:
    lists = config.neighbors(shell)
    if any(len(neighbors) != _SHELL_SIZES[shell - 1] for neighbors in lists):
        raise ValueError(f"not every site has the {_SHELL_SIZES[shell - 1]} neighbors of fcc in shell {shell}")
    return np.array(lists)


# ------------------------------------------------------------ cluster expansion
#: label of a cluster: 0 a site, 1 to 3 a pair of the first, second or third shell, 4 to 7 a triplet with
#: distances 1-1-1, 1-1-2, 1-1-3 or 1-2-3
_LABEL_SIZE = (1, 2, 2, 2, 3, 3, 3, 3)


@functools.lru_cache(maxsize=None)
def cluster_feature_names(elements: typing.Tuple[str, ...]) -> typing.Tuple[typing.Tuple[int, typing.Tuple[str, ...]], ...]:
    """The clusters behind the entries of :func:`cluster_features`: (label, elements).

    The vacancy "X" is one of the kinds; a cluster holds at most one.
    """
    kinds = sorted({*elements, VACANCY})
    names = []
    for label, size in enumerate(_LABEL_SIZE):
        for combination in itertools.combinations_with_replacement(kinds, size):
            if combination.count(VACANCY) <= (1 if size > 1 else 1):
                names.append((label, combination))
    return tuple(names)


def cluster_features(config: Config, elements: typing.Iterable[str]) -> np.ndarray:
    """Cluster expansion of a configuration.

    One entry for every cluster of :func:`cluster_feature_names`: the fraction
    of the clusters of its geometry that hold its elements.
    """
    elements = tuple(sorted(set(elements) - {VACANCY}))
    kinds = sorted({*elements, VACANCY})
    names = cluster_feature_names(elements)
    index = {name: i for i, name in enumerate(names)}
    number = len(kinds)
    code = {kind: i for i, kind in enumerate(kinds)}
    try:
        types = np.array([code[s] for s in config.symbols])
    except KeyError as error:
        raise ValueError(f"the configuration holds {error.args[0]}, which is not one of {list(elements)}") from None
    # position of a sorted combination of kinds in the features of a label
    lookup = {}
    for label, size in enumerate(_LABEL_SIZE):
        table = np.full(number ** size, -1)
        for combination in itertools.combinations_with_replacement(range(number), size):
            name = (label, tuple(kinds[k] for k in combination))
            if name in index:
                table[sum(k * number ** (size - 1 - p) for p, k in enumerate(combination))] = index[name]
        lookup[label] = table

    counts = np.zeros(len(names))
    totals = np.zeros(len(_LABEL_SIZE))

    def add(label, *members):
        ordered = np.sort(np.stack([types[m].ravel() for m in members]), axis=0)
        flat = sum(ordered[p] * number ** (len(members) - 1 - p) for p in range(len(members)))
        positions = lookup[label][flat]
        if np.any(positions < 0):
            raise ValueError("a cluster with two vacancies")
        counts[:] += np.bincount(positions, minlength=len(names))
        totals[label] += len(positions)

    sites = np.arange(len(config))
    first, second, third = (_dense_neighbors(config, shell) for shell in (1, 2, 3))
    add(0, sites)
    add(1, np.repeat(sites, 12), first)
    add(2, np.repeat(sites, 6), second)
    add(3, np.repeat(sites, 24), third)
    # the shell of any two sites
    rows = np.concatenate([np.repeat(sites, size) for size in _SHELL_SIZES])
    columns = np.concatenate([first.ravel(), second.ravel(), third.ravel()])
    values = np.concatenate([np.full(len(sites) * size, shell + 1) for shell, size in enumerate(_SHELL_SIZES)])
    shell_of = sparse.csr_matrix((values, (rows, columns)), shape=(len(sites), len(sites)))
    # triplets: site 1, a first neighbor 2 of it, and a neighbor 3 of that one
    one = np.repeat(sites, 12 * 12)
    two = np.repeat(first.ravel(), 12)
    three = first[first.ravel()].ravel()
    closing = np.asarray(shell_of[one, three]).ravel()
    for label, shell in ((4, 1), (5, 2), (6, 3)):
        chosen = closing == shell
        add(label, one[chosen], two[chosen], three[chosen])
    one = np.repeat(sites, 12 * 6)
    two = np.repeat(first.ravel(), 6)
    three = second[first.ravel()].ravel()
    chosen = np.asarray(shell_of[one, three]).ravel() == 3
    add(7, one[chosen], two[chosen], three[chosen])

    labels = np.array([label for label, _ in names])
    return counts / totals[labels]


# ------------------------------------------------------- surroundings of a jump
class JumpEnvironment:
    """The sites around a jump, and their encoding.

    The sites are those in the first three shells of the vacancy or of the
    atom that jumps.  They are put in a fixed order in a frame that belongs to
    the jump (x from the vacancy to the atom), so that the same site of the
    surroundings always has the same number.  Sites, and pairs of sites up to
    the third shell, that the symmetry maps onto each other form a class; the
    encoding holds, for every class, the fractions of its members with each
    element or pair of elements.

    ``symmetry`` is ``"mmm"`` or ``"mm2"``.
    """

    def __init__(self, symmetry: str):
        if symmetry not in ("mmm", "mm2"):
            raise ValueError('symmetry is "mmm" or "mm2"')
        self.symmetry = symmetry
        self.sites = self._canonical_sites()
        self._number_of = {tuple(site): i for i, site in enumerate(self.sites)}
        self.classes = self._classes()

    # coordinates are whole numbers: x (along the jump) and y in units of a sqrt(2) / 4, z in units of a / 2;
    # the vacancy is at x = -1 and the atom at x = 1
    @staticmethod
    def _norm2(site):
        return site[..., 0] ** 2 + site[..., 1] ** 2 + 2 * site[..., 2] ** 2

    def _site_key(self, site):
        """Sites with the same key are equivalent under the symmetry."""
        x = abs(site[0]) if self.symmetry == "mmm" else site[0]
        return (int(self._norm2(np.asarray(site))), int(x))

    def _canonical_sites(self) -> np.ndarray:
        ends = np.array([[-1, 0, 0], [1, 0, 0]])  # the vacancy and the atom
        points = np.array([[x, y, z] for x in range(-6, 7) for y in range(-6, 7) for z in range(-4, 5)])
        # seen from the vacancy, a site (i, j, k) a / 2 of fcc (i + j + k even) lies at x = i + j, y = i - j, z = k
        relative = points - ends[0]
        on_lattice = ((relative[:, 0] - relative[:, 1]) % 2 == 0) & ((relative[:, 0] - relative[:, 2]) % 2 == 0)
        points = points[on_lattice]
        near = np.zeros(len(points), dtype=bool)
        for end in ends:
            distance2 = self._norm2(points - end)
            near |= (distance2 > 0) & (distance2 <= 12)  # 4, 8, 12 are the first three shells
        is_end = (np.abs(points - ends[0]).sum(axis=1) == 0) | (np.abs(points - ends[1]).sum(axis=1) == 0)
        points = points[near & ~is_end]
        keys = sorted((self._norm2(p), abs(p[0]) if self.symmetry == "mmm" else 0, p[0], p[1], p[2]) for p in points)
        return np.array([key[2:] for key in keys])

    def _classes(self):
        """Classes of sites and of pairs: lists of (symmetric, members, offset, entries)."""
        keys = [self._site_key(site) for site in self.sites]
        groups = []
        singles = {}
        for number, key in enumerate(keys):
            singles.setdefault((key,), []).append((number,))
        groups.append(singles)
        for shell2 in (4, 8, 12):
            pairs = {}
            for i in range(len(self.sites)):
                for j in range(i + 1, len(self.sites)):
                    if self._norm2(self.sites[i] - self.sites[j]) == shell2:
                        pairs.setdefault((keys[i], keys[j]), []).append((i, j))
            groups.append(pairs)
        classes = []
        for group in groups:
            for key in sorted(group):
                members = np.array(group[key])
                symmetric = members.shape[1] == 2 and key[0] == key[1]
                classes.append((symmetric, members))
        return classes

    def length(self, number_of_elements: int) -> int:
        """Number of entries of the encoding."""
        return sum(self._entries(symmetric, members.shape[1], number_of_elements) for symmetric, members in self.classes)

    @staticmethod
    def _entries(symmetric, size, n):
        return math.comb(n + size - 1, size) if symmetric else n ** size

    def order(self, config: Config, vacancy: int, atom: int) -> np.ndarray:
        """The sites of the configuration that are sites 0, 1, ... of the surroundings of the jump."""
        jump = config.vector(vacancy, atom)
        unit = np.linalg.norm(jump) / 4  # half the unit of x and y
        x_axis = jump / np.linalg.norm(jump)
        first = config.neighbors(1)[vacancy]
        y_axis = None
        for neighbor in first:
            candidate = config.vector(vacancy, neighbor)
            if abs(candidate @ x_axis) < 1e-6 * np.linalg.norm(jump):
                y_axis = candidate / np.linalg.norm(candidate)
                break
        if y_axis is None:
            raise ValueError("the two sites are not first neighbors on an fcc lattice")
        frame = np.array([x_axis, y_axis, np.cross(x_axis, y_axis)])
        scale = np.array([2 * unit, 2 * unit, 2 * np.sqrt(2) * unit])
        result = np.full(len(self.sites), -1)
        for end, offset in ((vacancy, -jump / 2), (atom, jump / 2)):
            for shell in (1, 2, 3):
                for site in config.neighbors(shell)[end]:
                    if site in (vacancy, atom):
                        continue
                    position = (config.vector(end, site) + offset) @ frame.T / scale
                    key = tuple(int(v) for v in np.rint(position))
                    if np.abs(position - np.rint(position)).max() > 0.05 or key not in self._number_of:
                        raise ValueError("the surroundings of the jump are not those of an fcc lattice")
                    result[self._number_of[key]] = site
        if np.any(result < 0):
            raise ValueError("the surroundings of the jump are not complete")
        return result

    def encode_types(self, types: np.ndarray, number_of_elements: int) -> np.ndarray:
        """Encoding from the kinds (0, 1, ...) of the sites of the surroundings in their fixed order."""
        n = number_of_elements
        parts = []
        for symmetric, members in self.classes:
            kinds = types[members]
            if members.shape[1] == 1:
                position = kinds[:, 0]
            elif symmetric:
                low, high = kinds.min(axis=1), kinds.max(axis=1)
                position = low * n - low * (low - 1) // 2 + (high - low)
            else:
                position = kinds[:, 0] * n + kinds[:, 1]
            entries = self._entries(symmetric, members.shape[1], n)
            parts.append(np.bincount(position, minlength=entries) / float(len(members)))
        return np.concatenate(parts)

    def encode(self, config: Config, vacancy: int, atom: int, elements: typing.Iterable[str]) -> np.ndarray:
        """Encoding of the surroundings of the jump of ``atom`` into ``vacancy``.

        For the jump back, exchange the two: ``encode(config, atom, vacancy, elements)``
        describes the same surroundings seen from the other end.
        """
        kinds = {element: i for i, element in enumerate(sorted(set(elements) - {VACANCY}))}
        sites = self.order(config, vacancy, atom)
        try:
            types = np.array([kinds[s] for s in config.symbols[sites]])
        except KeyError as error:
            raise ValueError(f"{error.args[0]} next to the jump is not one of {list(kinds)}") from None
        return self.encode_types(types, len(kinds))


@functools.lru_cache(maxsize=None)
def jump_environment(symmetry: str) -> JumpEnvironment:
    return JumpEnvironment(symmetry)


# ----------------------------------------------------------------------- bonds
def _bond_index(first, second, n):
    low, high = np.minimum(first, second), np.maximum(first, second)
    return low * n - low * (low - 1) // 2 + (high - low)


def bond_counts(config: Config, elements: typing.Iterable[str]) -> np.ndarray:
    """Number of bonds between every two elements in each of the first seven shells.

    For every shell the pairs of elements in alphabetical order (Al-Al, Al-Mg,
    ..., Zn-Zn); bonds of a vacancy are not counted.
    """
    kinds = {element: i for i, element in enumerate(sorted(set(elements) - {VACANCY}))}
    n = len(kinds)
    types = np.array([kinds.get(s, -1) for s in config.symbols])
    per_shell = n * (n + 1) // 2
    result = np.zeros(7 * per_shell)
    for shell in range(1, 8):
        lists = config.neighbors(shell)
        first = np.repeat(np.arange(len(config)), [len(neighbors) for neighbors in lists])
        second = np.concatenate(lists) if len(first) else np.zeros(0, dtype=int)
        keep = (types[first] >= 0) & (types[second] >= 0)
        counted = np.bincount(_bond_index(types[first][keep], types[second][keep], n), minlength=per_shell)
        result[(shell - 1) * per_shell:shell * per_shell] = counted / 2
    return result


def bond_change(config: Config, vacancy: int, atom: int, elements: typing.Iterable[str]) -> np.ndarray:
    """Change of :func:`bond_counts` when ``atom`` jumps into ``vacancy``."""
    kinds = {element: i for i, element in enumerate(sorted(set(elements) - {VACANCY}))}
    n = len(kinds)
    per_shell = n * (n + 1) // 2
    result = np.zeros(7 * per_shell, dtype=int)
    moving = kinds[config.symbols[atom]]
    for shell in range(1, 8):
        for site, sign, other_end in ((vacancy, 1, atom), (atom, -1, vacancy)):
            neighbors = np.array([s for s in config.neighbors(shell)[site] if s != other_end], dtype=int)
            types = np.array([kinds.get(s, -1) for s in config.symbols[neighbors]], dtype=int)
            types = types[types >= 0]
            result[(shell - 1) * per_shell:shell * per_shell] += sign * np.bincount(
                _bond_index(np.full(len(types), moving), types, n), minlength=per_shell)
    return result
