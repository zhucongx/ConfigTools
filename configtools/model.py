"""Energies, barriers and binding energies from a coefficient file.

A :class:`Model` applies the coefficients that :mod:`configtools.fit` writes
and LatticeMonteCarlo reads, with the encoders of :mod:`configtools.ansys`:

    from configtools.model import Model

    model = Model.from_file("quartic_coefficients.json")
    print(model.binding_table())              # pairs of solutes and of a solute with the vacancy
    config = cfg.read_config("start.cfg")
    print(model.energy(config))               # eV
    print(model.jump(config, (vacancy, atom)))  # barrier, energy difference, D, Ks

Binding energies are negative when the two attract each other.
"""
import copy
import itertools
import typing

import numpy as np
import pandas as pd

from configtools import cfg
from configtools.ansys import cluster_expansion
from configtools.ansys import cluster_expansion_symmetry_mm2 as mm2
from configtools.ansys import cluster_expansion_symmetry_mmm as mmm
from configtools.fit import barrier, read_coefficients

__all__ = ["Model"]

#: sites of the cells that the coefficients of the energy are fitted to
SITES = 256


class Model:
    """The energy and barrier model of one coefficient file."""

    def __init__(self, coefficients: dict, lattice_constant: float = 4.046):
        self.coefficients = coefficients
        self.lattice_constant = lattice_constant
        #: the elements that can jump, which are the elements of the model
        self.elements = sorted(key for key in coefficients if key != "Base")
        self._theta = np.asarray(coefficients["Base"]["theta"], dtype=float)
        expected = len(cluster_expansion.creat_cluster_hashmap({*self.elements, "X"}))
        if len(self._theta) != expected:
            raise ValueError(f"the energy has {len(self._theta)} coefficients, "
                             f"but the elements {self.elements} need {expected}")
        self._mappings = None

    @classmethod
    def from_file(cls, filename, lattice_constant: float = 4.046) -> "Model":
        return cls(read_coefficients(filename), lattice_constant)

    # ---------------------------------------------------------------- energy
    def energy(self, config: cfg.Config) -> float:
        """Energy of a configuration in eV.

        The coefficients belong to cells of 256 sites; the energy of a larger
        or smaller cell is scaled with its number of sites.
        """
        encoding = cluster_expansion.get_encode_of_config_old(config, {*self.elements, "X"})
        return float(np.dot(encoding, self._theta)) * config.number_atoms / SITES

    # ----------------------------------------------------------------- jumps
    def _cluster_mappings(self):
        if self._mappings is None:
            reference = self.cell({0: "X"})
            self._mappings = (mmm.get_average_cluster_parameters_mapping_symmetry(reference),
                              mm2.get_average_cluster_parameters_mapping_symmetry(reference))
        return self._mappings

    def jump(self, config: cfg.Config, jump_pair: typing.Tuple[int, int]) -> typing.Dict[str, float]:
        """Barrier of a jump and what it follows from.

        ``jump_pair`` is the vacancy and the atom that jumps into it.  Returned
        are the barrier ``Ea``, the energy difference ``dE`` of the jump, the
        path length ``D`` and the curvature sum ``Ks``, and the barrier
        ``Ea_back`` of the jump back.
        """
        vacancy, atom = jump_pair
        element = config.atom_list[atom].elem_type
        if config.atom_list[vacancy].elem_type != "X" or element not in self.coefficients:
            raise ValueError("a jump pair is the vacancy and an atom of an element of the model")
        c = self.coefficients[element]
        mapping_mmm, mapping_mm2 = self._cluster_mappings()
        types = set(self.elements)
        forward_mmm, backward_mmm = mmm.get_one_hot_encoding_list_forward_and_backward_from_mapping(
            config, jump_pair, types, mapping_mmm)
        forward_mm2, backward_mm2 = mm2.get_one_hot_encoding_list_forward_and_backward_from_mapping(
            config, jump_pair, types, mapping_mm2)

        def log_value(features, kind, quantity):
            x = (np.asarray(features) - np.asarray(c[f"mu_x_{kind}"])) / np.asarray(c[f"sigma_x_{kind}"])
            return x.dot(np.asarray(c[f"U_{kind}"]).T).dot(np.asarray(c[f"theta_{quantity}"])) \
                * c[f"sigma_{quantity}"] + c[f"mu_{quantity}"]

        length = float(np.exp((log_value(forward_mmm, "mmm", "D") + log_value(backward_mmm, "mmm", "D")) / 2))
        curvature = float(np.exp(log_value(np.add(forward_mm2, backward_mm2), "mm2", "Ks")))
        after = copy.deepcopy(config)
        cfg.config.atoms_jump(after, jump_pair)
        d_e = self.energy(after) - self.energy(config)
        with np.errstate(invalid="ignore"):
            e_a = float(barrier(d_e, length, curvature))
        return {"Ea": e_a, "dE": d_e, "D": length, "Ks": curvature, "Ea_back": e_a - d_e}

    # ------------------------------------------------------------- test cells
    def cell(self, occupation: typing.Dict[int, str], host: typing.Optional[str] = None) -> cfg.Config:
        """A cell of 4 x 4 x 4 fcc unit cells of the host with other elements on some sites.

        ``occupation`` maps site numbers to elements ("X" is the vacancy); the
        host is the first element of the model unless another is given.
        """
        host = host or self.elements[0]
        perfect = cfg.config.generate_fcc(host, self.lattice_constant, 4)
        atoms = []
        for atom in perfect.atom_list:
            element = occupation.get(atom.atom_id, host)
            mass = 0.0 if element == "X" else cfg.get_atomic_mass(element)
            atoms.append(cfg.Atom(atom.atom_id, mass, element, *atom.fractional_position))
        config = cfg.Config(perfect.basis, atoms)
        config.convert_fractional_to_cartesian()
        config.update_neighbors()
        return config

    def _shell_sites(self, shell: int) -> typing.Tuple[int, int, int]:
        """Site 0, a neighbor of it in the given shell, and a site far from both."""
        reference = self.cell({})
        names = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh")
        neighbor = getattr(reference.atom_list[0], f"{names[shell - 1]}_nearest_neighbor_list")[0]
        near = set()
        for site in (0, neighbor):
            for name in names:
                near.update(getattr(reference.atom_list[site], f"{name}_nearest_neighbor_list"))
        far = max((i for i in range(reference.number_atoms) if i not in near and i not in (0, neighbor)),
                  key=lambda i: np.linalg.norm(cfg.get_fractional_distance_vector(
                      reference.atom_list[0], reference.atom_list[i])))
        return 0, neighbor, far

    def binding_energy(self, first: str, second: str, shell: int = 1, host: typing.Optional[str] = None) -> float:
        """Binding energy of two defects as neighbors of the given shell, in eV; negative means attraction.

        A defect is an element of the model or the vacancy "X".  For two
        solutes the energy is E(both) + E(none) - E(first) - E(second), each
        cell with one vacancy far away, as the coefficients are fitted to
        cells with one vacancy.  With the vacancy it is the energy of the
        solute next to the vacancy minus that of the solute far from it.
        """
        site, neighbor, far = self._shell_sites(shell)
        if "X" in (first, second):
            solute = second if first == "X" else first
            if solute == "X":
                raise ValueError("the cells hold one vacancy")
            together = self.energy(self.cell({site: solute, neighbor: "X"}, host))
            reference = self.cell({}, host)
            apart_site = max(range(reference.number_atoms), key=lambda i: np.linalg.norm(
                cfg.get_fractional_distance_vector(reference.atom_list[site], reference.atom_list[i])))
            return together - self.energy(self.cell({site: solute, apart_site: "X"}, host))
        vacancy = {far: "X"}
        return (self.energy(self.cell({site: first, neighbor: second, **vacancy}, host))
                + self.energy(self.cell(vacancy, host))
                - self.energy(self.cell({site: first, **vacancy}, host))
                - self.energy(self.cell({site: second, **vacancy}, host)))

    def binding_table(self, shells: typing.Sequence[int] = (1, 2, 3), host: typing.Optional[str] = None) -> pd.DataFrame:
        """Binding energies of all pairs of solutes and of every solute with the vacancy."""
        host = host or self.elements[0]
        solutes = [element for element in self.elements if element != host]
        pairs = [("X", solute) for solute in solutes] + list(itertools.combinations_with_replacement(solutes, 2))
        rows = {f"{'Vac' if a == 'X' else a}-{b}": {f"shell {shell}": self.binding_energy(a, b, shell, host)
                                                   for shell in shells} for a, b in pairs}
        return pd.DataFrame.from_dict(rows, orient="index")
