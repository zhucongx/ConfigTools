"""Predictors: the energy of a configuration and the barrier of a jump from a coefficient file.

They correspond to ``EnergyPredictor`` and ``VacancyMigrationPredictorQuartic``
of LatticeMonteCarlo and give the same numbers.

    from configtools import Config, pred

    energy = pred.EnergyPredictor.from_file("quartic_coefficients.json")
    barrier = pred.BarrierPredictor.from_file("quartic_coefficients.json")
    config = Config.read("start.cfg")
    energy(config)                                   # eV
    barrier(config, config.vacancy, site)            # Jump(barrier, energy_difference, path_length, curvature)
    energy.binding_table()                           # eV, negative = attraction
"""
import dataclasses
import itertools
import json
import typing

import numpy as np
import pandas as pd

from configtools import generate
from configtools.config import VACANCY, Config
from configtools.pred.features import cluster_feature_names, cluster_features, jump_environment

__all__ = ["EnergyPredictor", "BarrierPredictor", "Jump", "quartic_barrier", "read_coefficients",
           "write_coefficients"]

#: sites of the cells that the coefficients of the energy are fitted to
SITES = 256


def read_coefficients(filename) -> dict:
    """Read a coefficient file."""
    with open(filename) as infile:
        return json.load(infile)


def write_coefficients(coefficients: dict, filename) -> None:
    """Write the coefficients as the JSON file that LatticeMonteCarlo reads."""
    with open(filename, "w") as outfile:
        json.dump(coefficients, outfile, indent=2)


def _elements(coefficients):
    return tuple(sorted(key for key in coefficients if key != "Base"))


def quartic_barrier(energy_difference, path_length, curvature):
    """Barrier of a jump from its energy difference, the path length ``D`` and the curvature sum ``Ks``.

    The quartic polynomial with minima a distance ``D`` apart, curvatures that
    add up to ``Ks`` and the given energy difference between the minima is
    unique; the barrier is the height of its maximum above the first minimum.
    Only ``Ks D^2`` and the energy difference enter.
    """
    b = 4 * energy_difference / path_length ** 3
    a = curvature / (4 * path_length ** 2)
    c = (9 * b ** 2 - 16 * a ** 2 * path_length ** 2) / (32 * a)
    x1 = (-3 * b - np.sqrt(9 * b ** 2 - 32 * a * c)) / (8 * a)
    return -(a * x1 ** 4 + b * x1 ** 3 + c * x1 ** 2)


class EnergyPredictor:
    """Energy of a configuration: its cluster expansion times the coefficients ``Base.theta``."""

    def __init__(self, coefficients: dict, lattice_constant: float = 4.046):
        self.elements = _elements(coefficients)
        self.theta = np.asarray(coefficients["Base"]["theta"], dtype=float)
        self.lattice_constant = lattice_constant
        expected = len(cluster_feature_names(self.elements))
        if len(self.theta) != expected:
            raise ValueError(f"the energy has {len(self.theta)} coefficients, "
                             f"but the elements {list(self.elements)} need {expected}")

    @classmethod
    def from_file(cls, filename, lattice_constant: float = 4.046) -> "EnergyPredictor":
        return cls(read_coefficients(filename), lattice_constant)

    def encode(self, config: Config) -> np.ndarray:
        return cluster_features(config, self.elements)

    def __call__(self, config: Config) -> float:
        """Energy in eV.  The coefficients belong to cells of 256 sites; other cells are scaled by their size."""
        return float(self.encode(config) @ self.theta) * len(config) / SITES

    def difference(self, config: Config, first: int, second: int) -> float:
        """Energy after the atoms of two sites have changed places minus the energy before."""
        return self(config.jumped(first, second)) - self(config)

    def coefficient_table(self) -> pd.DataFrame:
        """The coefficients with the clusters they belong to."""
        kinds = ("site", "pair 1", "pair 2", "pair 3", "triplet 1-1-1", "triplet 1-1-2", "triplet 1-1-3",
                 "triplet 1-2-3")
        names = cluster_feature_names(self.elements)
        return pd.DataFrame({"cluster": [kinds[label] for label, _ in names],
                             "elements": ["-".join(elements) for _, elements in names], "theta": self.theta})

    # binding energies ---------------------------------------------------------
    def cell(self, occupation: typing.Dict[int, str], host: typing.Optional[str] = None) -> Config:
        """A cell of 4 x 4 x 4 fcc unit cells of the host with other elements (or "X") on some sites."""
        config = generate.fcc001(host or self.elements[0], (4, 4, 4), self.lattice_constant)
        for site, element in occupation.items():
            config.symbols[site] = element
        return config

    def _far_site(self, config: Config, sites: typing.Sequence[int]) -> int:
        """A site that is no neighbor (up to the seventh shell) of the given ones, as far away as possible."""
        near = set(sites)
        for site in sites:
            for shell in range(1, 8):
                near.update(int(s) for s in config.neighbors(shell)[site])
        candidates = [s for s in range(len(config)) if s not in near]
        return max(candidates, key=lambda s: min(config.distance(site, s) for site in sites))

    def binding_energy(self, first: str, second: str, shell: int = 1, host: typing.Optional[str] = None) -> float:
        """Binding energy of two defects as neighbors of a shell, in eV; negative means attraction.

        A defect is an element or the vacancy "X".  For two solutes it is
        E(both) + E(none) - E(first) - E(second), every cell with one vacancy
        far away because the coefficients are fitted to cells with one
        vacancy.  With the vacancy it is the energy of the solute next to the
        vacancy minus that of the solute far from it.
        """
        empty = self.cell({}, host)
        site, neighbor = 0, int(empty.neighbors(shell)[0][0])
        if VACANCY in (first, second):
            solute = second if first == VACANCY else first
            if solute == VACANCY:
                raise ValueError("the cells hold one vacancy")
            far = self._far_site(empty, [site])
            return self(self.cell({site: solute, neighbor: VACANCY}, host)) - self(self.cell({site: solute, far: VACANCY}, host))
        vacancy = {self._far_site(empty, [site, neighbor]): VACANCY}
        return (self(self.cell({site: first, neighbor: second, **vacancy}, host)) + self(self.cell(vacancy, host))
                - self(self.cell({site: first, **vacancy}, host)) - self(self.cell({site: second, **vacancy}, host)))

    def binding_table(self, shells: typing.Sequence[int] = (1, 2, 3), host: typing.Optional[str] = None) -> pd.DataFrame:
        """Binding energies of all pairs of solutes and of every solute with the vacancy."""
        host = host or self.elements[0]
        solutes = [element for element in self.elements if element != host]
        pairs = [(VACANCY, s) for s in solutes] + list(itertools.combinations_with_replacement(solutes, 2))
        rows = {f"{'Vac' if a == VACANCY else a}-{b}": {f"shell {shell}": self.binding_energy(a, b, shell, host)
                                                       for shell in shells} for a, b in pairs}
        return pd.DataFrame.from_dict(rows, orient="index")


@dataclasses.dataclass
class Jump:
    """What :class:`BarrierPredictor` says about a jump; energies in eV, the length in Angstrom."""
    barrier: float
    energy_difference: float
    path_length: float
    curvature: float

    @property
    def barrier_back(self) -> float:
        return self.barrier - self.energy_difference


class BarrierPredictor:
    """Barrier of a vacancy jump from the quartic model.

    The path length ``D`` and the curvature sum ``Ks`` come from the
    surroundings of the jump, the energy difference from the
    :class:`EnergyPredictor`.
    """

    def __init__(self, coefficients: dict):
        self.coefficients = coefficients
        self.elements = _elements(coefficients)
        self.energy = EnergyPredictor(coefficients)
        self._mmm, self._mm2 = jump_environment("mmm"), jump_environment("mm2")

    @classmethod
    def from_file(cls, filename) -> "BarrierPredictor":
        return cls(read_coefficients(filename))

    def _log(self, element, features, kind, quantity):
        c = self.coefficients[element]
        x = (features - np.asarray(c[f"mu_x_{kind}"])) / np.asarray(c[f"sigma_x_{kind}"])
        return x @ np.asarray(c[f"U_{kind}"]).T @ np.asarray(c[f"theta_{quantity}"]) * c[f"sigma_{quantity}"] \
            + c[f"mu_{quantity}"]

    def path_length(self, config: Config, vacancy: int, atom: int) -> float:
        element = config.symbols[atom]
        forward = self._mmm.encode(config, vacancy, atom, self.elements)
        backward = self._mmm.encode(config, atom, vacancy, self.elements)
        return float(np.exp((self._log(element, forward, "mmm", "D") + self._log(element, backward, "mmm", "D")) / 2))

    def curvature(self, config: Config, vacancy: int, atom: int) -> float:
        element = config.symbols[atom]
        both = self._mm2.encode(config, vacancy, atom, self.elements) + self._mm2.encode(config, atom, vacancy, self.elements)
        return float(np.exp(self._log(element, both, "mm2", "Ks")))

    def __call__(self, config: Config, vacancy: int, atom: int) -> Jump:
        """The jump of the atom of site ``atom`` into the vacancy at site ``vacancy``."""
        if config.symbols[vacancy] != VACANCY or config.symbols[atom] not in self.coefficients:
            raise ValueError("a jump is given by the site of the vacancy and the site of an atom of the model")
        d_e = self.energy.difference(config, vacancy, atom)
        length, curvature = self.path_length(config, vacancy, atom), self.curvature(config, vacancy, atom)
        with np.errstate(invalid="ignore"):
            return Jump(float(quartic_barrier(d_e, length, curvature)), d_e, length, curvature)
