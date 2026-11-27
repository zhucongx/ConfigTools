from __future__ import annotations

import functools
import sys
import typing

import numpy as np

from configtools.lattice.element import Element

if typing.TYPE_CHECKING:  # ASE is only needed for from_ase and to_ase
    import ase

EPSILON = sys.float_info.epsilon * 10


class Config:

    def __init__(self,
                 basis: typing.Optional[np.ndarray] = None,
                 relative_position_matrix: typing.Optional[np.ndarray] = None,
                 element_vector: typing.Optional[typing.List[Element]] = None):
        if basis is None or relative_position_matrix is None or element_vector is None:
            return

        if len(element_vector) != relative_position_matrix.shape[1]:
            raise ValueError(
                "Lattice vector and atom vector size do not match, lattice_vector.size() = " +
                str(relative_position_matrix.shape[1]) + ", element_vector_.size() = " +
                str(len(element_vector)))

        # [[b11, b12, b13], [b21, b22, b23], [b31, b32, b33]]
        self._basis = basis
        self._relative_position_matrix = relative_position_matrix
        self._cartesian_position_matrix = np.dot(basis, relative_position_matrix)
        self._element_vector = element_vector

        self._lattice_to_atom_hashmap = {index: index for index, atom in enumerate(element_vector)}
        self._atom_to_lattice_hashmap = {v: k for k, v in self._lattice_to_atom_hashmap.items()}

        self._periodic_boundary_condition = [True, True, True]
        self._neighbor_lists: typing.List[typing.List[typing.List[int]]] = [[[]]]
        self._cutoffs: typing.List[float] = []

    def get_num_atoms(self) -> int:
        return len(self._element_vector)

    def get_basis(self) -> np.ndarray:
        return self._basis

    def set_basis(self, basis: np.ndarray) -> None:
        self._basis = basis

    def get_neighbor_lists(self) -> typing.List[typing.List[typing.List[int]]]:
        return self._neighbor_lists

    def set_relative_positions_matrix(self, positions: np.ndarray) -> None:
        self._relative_position_matrix = positions
        self._cartesian_position_matrix = np.dot(self._basis, positions)

    def set_cartesian_positions_matrix(self, positions: np.ndarray) -> None:
        self._cartesian_position_matrix = positions
        self._relative_position_matrix = np.linalg.solve(self._basis, positions)

    def get_relative_positions_matrix(self) -> np.ndarray:
        return self._relative_position_matrix

    def get_cartesian_positions_matrix(self) -> np.ndarray:
        return self._cartesian_position_matrix

    def set_periodic_boundary_condition(self,
                                        periodic_boundary_condition: typing.List[bool]) -> None:
        self._periodic_boundary_condition = periodic_boundary_condition

    def move_cartesian(self, displacement_vector: np.ndarray) -> None:
        for col in range(self._cartesian_position_matrix.shape[1]):
            self._cartesian_position_matrix[:, col] += displacement_vector
        self._relative_position_matrix = np.linalg.solve(self._basis,
                                                         self._cartesian_position_matrix)

    def wrap(self) -> None:
        for lattice_id in range(self.get_num_atoms()):
            for kDim, periodic in enumerate(self._periodic_boundary_condition):
                if periodic:
                    # while self._relative_position_matrix[kDim, lattice_id] > 1:
                    #     self._relative_position_matrix[kDim, lattice_id] -= 1
                    # while self._relative_position_matrix[kDim, lattice_id] < 0:
                    #     self._relative_position_matrix[kDim, lattice_id] += 1
                    floor = np.floor(self._relative_position_matrix[kDim, lattice_id])
                    self._relative_position_matrix[kDim, lattice_id] -= floor
                    # a tiny negative number minus its floor, -1, rounds to exactly 1
                    if self._relative_position_matrix[kDim, lattice_id] >= 1.0:
                        self._relative_position_matrix[kDim, lattice_id] = 0.0

        self._cartesian_position_matrix = np.dot(self._basis, self._relative_position_matrix)

    def atom_jump(self, atom_id_jump_pair: typing.Tuple[int, int]) -> None:
        atom_id_lhs, atom_id_rhs = atom_id_jump_pair
        lattice_id_lhs = self._atom_to_lattice_hashmap[atom_id_lhs]
        lattice_id_rhs = self._atom_to_lattice_hashmap[atom_id_rhs]

        self._atom_to_lattice_hashmap[atom_id_lhs] = lattice_id_rhs
        self._atom_to_lattice_hashmap[atom_id_rhs] = lattice_id_lhs
        self._lattice_to_atom_hashmap[lattice_id_lhs] = atom_id_rhs
        self._lattice_to_atom_hashmap[lattice_id_rhs] = atom_id_lhs

    def get_relative_distance_vector_lattice(self, lattice_id1: int,
                                             lattice_id2: int) -> np.ndarray:
        relative_distance_vector = self._relative_position_matrix[:, lattice_id2] - \
                                   self._relative_position_matrix[:, lattice_id1]
        # periodic boundary conditions
        for kDim, periodic in enumerate(self._periodic_boundary_condition):
            if periodic:
                while relative_distance_vector[kDim] >= 0.5:
                    relative_distance_vector[kDim] -= 1
                while relative_distance_vector[kDim] < -0.5:
                    relative_distance_vector[kDim] += 1
        return relative_distance_vector

    def delete_atom(self, atom_id_list: typing.List[int]) -> None:
        """Remove atoms and the sites they sit on; the atoms and sites that stay are numbered anew."""
        atom_ids = set(atom_id_list)
        lattice_ids = {self._atom_to_lattice_hashmap[atom_id] for atom_id in atom_ids}
        kept_atoms = [atom_id for atom_id in range(len(self._element_vector)) if atom_id not in atom_ids]
        kept_sites = [lattice_id for lattice_id in range(self._relative_position_matrix.shape[1])
                      if lattice_id not in lattice_ids]
        new_atom_id = {old: new for new, old in enumerate(kept_atoms)}
        new_lattice_id = {old: new for new, old in enumerate(kept_sites)}

        self._lattice_to_atom_hashmap = {new_lattice_id[lattice_id]: new_atom_id[self._lattice_to_atom_hashmap[lattice_id]]
                                         for lattice_id in kept_sites}
        self._atom_to_lattice_hashmap = {v: k for k, v in self._lattice_to_atom_hashmap.items()}
        self._element_vector = [self._element_vector[atom_id] for atom_id in kept_atoms]
        self._relative_position_matrix = self._relative_position_matrix[:, kept_sites]
        self._cartesian_position_matrix = self._cartesian_position_matrix[:, kept_sites]

    def _build_cell(self, cutoff):
        basis_inverse_tran = np.linalg.inv(self._basis).T
        cutoff_max = np.inf
        for kDim, periodic in enumerate(self._periodic_boundary_condition):
            if periodic:
                cutoff_max = min(cutoff_max, 0.5 / np.linalg.norm(basis_inverse_tran[:, kDim]))

        if cutoff_max <= cutoff:
            raise RuntimeError(
                f"The cutoff is larger than the maximum cutoff allowed due to periodic boundary "
                f"conditions, cutoff_max = {cutoff_max}, cutoff_input = {cutoff}")

        self._num_cells = np.floor(np.linalg.norm(self._basis, axis=0) / cutoff).astype(int)
        self._cells: typing.List[typing.List[int]] = [[] for _ in range(np.prod(self._num_cells))]
        for lattice_id in range(self.get_num_atoms()):
            relative_position = self._relative_position_matrix[:, lattice_id]
            cell_pos = np.floor(self._num_cells * relative_position).astype(int)
            cell_idx = \
                (cell_pos[0] * self._num_cells[1] + cell_pos[1]) * self._num_cells[2] + cell_pos[2]
            self._cells[cell_idx].append(lattice_id)

    def _neighbor_cells(self, cell_idx: int) -> typing.List[int]:
        """The cell itself and the cells around it, each once.

        With fewer than three cells along a direction the cell before and the
        cell after are the same one, which must not be visited twice.
        """
        i = cell_idx // (self._num_cells[1] * self._num_cells[2])
        j = (cell_idx % (self._num_cells[1] * self._num_cells[2])) // self._num_cells[2]
        k = cell_idx % self._num_cells[2]
        found = set()
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                for dk in (-1, 0, 1):
                    ni = (i + di) % self._num_cells[0]
                    nj = (j + dj) % self._num_cells[1]
                    nk = (k + dk) % self._num_cells[2]
                    found.add(int((ni * self._num_cells[1] + nj) * self._num_cells[2] + nk))
        return sorted(found)

    def update_neighbor_list(self, cutoffs):
        self._cutoffs = sorted(cutoffs)
        self._build_cell(cutoffs[-1])
        self._neighbor_lists: typing.List[typing.List[typing.List[int]]] = \
            [[[] for _ in range(self.get_num_atoms())] for _ in range(len(self._cutoffs))]

        cutoffs_squared = np.square(self._cutoffs)

        for cell_idx, cell in enumerate(self._cells):
            for neighbor_cell_idx in self._neighbor_cells(cell_idx):
                for lattice_id1 in cell:
                    for lattice_id2 in self._cells[neighbor_cell_idx]:
                        if lattice_id2 >= lattice_id1:
                            continue
                        cartesian_distance_squared = np.square(
                            np.dot(self._basis, self.get_relative_distance_vector_lattice(
                                lattice_id1, lattice_id2))).sum()

                        cutoff_id = np.searchsorted(cutoffs_squared,
                                                    cartesian_distance_squared,
                                                    side='left')
                        if cutoff_id < len(cutoffs_squared):
                            self._neighbor_lists[cutoff_id][lattice_id1].append(lattice_id2)
                            self._neighbor_lists[cutoff_id][lattice_id2].append(lattice_id1)

    def reassign_lattice(self):

        def custom_sort(x, y):
            lhs, rhs = x[0], y[0]
            x_diff = lhs[0] - rhs[0]
            if x_diff < -EPSILON:
                return -1
            if x_diff > EPSILON:
                return 1
            y_diff = lhs[1] - rhs[1]
            if y_diff < -EPSILON:
                return -1
            if y_diff > EPSILON:
                return 1
            if lhs[2] < rhs[2] - EPSILON:
                return -1
            if lhs[2] > rhs[2] + EPSILON:
                return 1
            return 0

        basis = self._basis

        # Create a list of (relative_position, lattice_id) pairs
        new_lattice_id_vector = [(self._relative_position_matrix[:, i].copy(),
                                  self._lattice_to_atom_hashmap[i]) for i in
                                 range(self.get_num_atoms())]
        new_lattice_id_vector.sort(key=functools.cmp_to_key(custom_sort))

        # Update matrices and hashmaps
        new_relative_position_matrix = np.zeros_like(self._relative_position_matrix)
        new_element_vector = []
        for i in range(self._relative_position_matrix.shape[1]):
            new_relative_position_matrix[:, i] = new_lattice_id_vector[i][0]
            new_element_vector.append(self._element_vector[new_lattice_id_vector[i][1]])

        self._relative_position_matrix = new_relative_position_matrix
        self._cartesian_position_matrix = np.dot(basis, new_relative_position_matrix)
        self._element_vector = new_element_vector

        self._lattice_to_atom_hashmap = {index: index for index, atom in
                                         enumerate(new_element_vector)}
        self._atom_to_lattice_hashmap = {v: k for k, v in self._lattice_to_atom_hashmap.items()}

    def append(self, new_config: 'Config', overlap_thresh=None) -> None:
        old_num_atoms = self.get_num_atoms()
        self._cartesian_position_matrix = np.hstack(
            (self._cartesian_position_matrix, new_config.get_cartesian_positions_matrix()))
        self._element_vector.extend(new_config._element_vector)
        self._relative_position_matrix = np.linalg.solve(self._basis,
                                                         self._cartesian_position_matrix)

        for lattice_id, atom_id in new_config._lattice_to_atom_hashmap.items():
            self._lattice_to_atom_hashmap[lattice_id + old_num_atoms] = atom_id + old_num_atoms
            self._atom_to_lattice_hashmap[atom_id + old_num_atoms] = lattice_id + old_num_atoms

        self.wrap()
        if overlap_thresh == 0:
            return

        self._build_cell(overlap_thresh)
        overlap_thresh_squared = overlap_thresh ** 2
        # The dict is used to store the overlap pairs, the key is the lattice id of the atom in
        # the old config, the value is the lattice id of the atom in the new config
        overlap_dict: typing.Dict[int, int] = {}

        for cell_idx, cell in enumerate(self._cells):
            for lattice_id1 in cell:
                if lattice_id1 < old_num_atoms:
                    continue
                for neighbor_cell_idx in self._neighbor_cells(cell_idx):
                    for lattice_id2 in self._cells[neighbor_cell_idx]:
                        if lattice_id2 >= lattice_id1:
                            continue
                        cartesian_distance_squared = np.square(
                            np.dot(self._basis, self.get_relative_distance_vector_lattice(
                                lattice_id1, lattice_id2))).sum()
                        if cartesian_distance_squared < overlap_thresh_squared:
                            overlap_dict[lattice_id2] = lattice_id1

        remove_list = []
        for old_id, new_id in overlap_dict.items():
            self._element_vector[old_id] = self._element_vector[new_id]
            remove_list.append(new_id)
        # To remove the overlap, we need to move the atoms in the old config
        self.delete_atom(remove_list)

    @staticmethod
    def from_ase(ase_atoms: ase.Atoms) -> 'Config':
        # ASE keeps the cell vectors as rows, a Config as columns
        basis = np.array(ase_atoms.get_cell()).T
        relative_position_matrix = ase_atoms.get_scaled_positions(wrap=False).T
        element_vector = [Element.from_symbol(atom.symbol) for atom in ase_atoms]
        config = Config(basis, relative_position_matrix, element_vector)
        config.set_periodic_boundary_condition([bool(periodic) for periodic in ase_atoms.get_pbc()])
        return config

    @staticmethod
    def to_ase(config: 'Config') -> ase.Atoms:
        import ase

        cell = np.asarray(config.get_basis()).T
        symbols = [element.symbol for element in config._element_vector]
        positions = []
        for atom_id in range(config.get_num_atoms()):
            # the positions belong to the sites; an atom is where atom_jump has left it
            positions.append(config._cartesian_position_matrix[:, config._atom_to_lattice_hashmap[atom_id]])
        return ase.Atoms(symbols=symbols, positions=positions, cell=cell,
                         pbc=config._periodic_boundary_condition)

