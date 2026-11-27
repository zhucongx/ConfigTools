"""Whole lattices as arrays: generators, neighbors, the exchange with ASE."""
import collections

import numpy as np
import pytest

from configtools import lattice
from configtools.lattice import Element

from conftest import load_reference

A = 4.046  # lattice constant of the fcc cases
A_BCC = 2.86

#: generator, arguments, sites of the unit of the structure, atoms of every element in it
CASES = {
    "fcc001": (lattice.generate_fcc001, (Element.Al, (2, 2, 2), A), 4, {"Al": 4}),
    "fcc111": (lattice.generate_fcc111, (Element.Al, (2, 1, 1), A), 6, {"Al": 6}),
    "bcc001": (lattice.generate_bcc001, (Element.Fe, (2, 2, 2), A_BCC), 2, {"Fe": 2}),
    "bcc111": (lattice.generate_bcc111, (Element.Fe, (1, 1, 1), A_BCC), 6, {"Fe": 6}),
    "l10": (lattice.generate_l10, (Element.Al, Element.Mg, (2, 2, 2), A), 4, {"Al": 2, "Mg": 2}),
    "l11": (lattice.generate_l11, (Element.Al, Element.Mg, (1, 1, 1), A), 32, {"Al": 16, "Mg": 16}),
    "l12": (lattice.generate_l12, (Element.Al, Element.Mg, (2, 2, 2), A), 4, {"Al": 1, "Mg": 3}),
    "l10star": (lattice.generate_l10star, (Element.Al, Element.Mg, (1, 2, 2), A), 8, {"Al": 4, "Mg": 4}),
    "l12star": (lattice.generate_l12star, (Element.Al, Element.Mg, (1, 2, 2), A), 16, {"Al": 4, "Mg": 12}),
    "z1": (lattice.generate_z1, (Element.Al, Element.Mg, (2, 2, 1), A), 8, {"Al": 2, "Mg": 6}),
    "b2": (lattice.generate_b2, (Element.Fe, Element.Al, (2, 2, 2), A_BCC), 2, {"Fe": 1, "Al": 1}),
    "l21": (lattice.generate_l21, (Element.Al, Element.Mg, Element.Zn, (1, 1, 1), A), 16, {"Al": 4, "Mg": 4, "Zn": 8}),
    "l22": (lattice.generate_l22, (Element.Al, Element.Mg, (1, 1, 1), A), 54, {"Al": 12, "Mg": 42}),  # on bcc
}
FCC_BASED = ("fcc001", "fcc111", "l10", "l11", "l12", "l10star", "l12star", "z1")
BCC_BASED = ("bcc001", "bcc111", "b2", "l21", "l22")


def symbols(config):
    return [element.symbol for element in config._element_vector]


def nearest_neighbors(config):
    """Number of nearest neighbors of every site and their distance, by brute force."""
    basis = np.asarray(config.get_basis(), dtype=float)
    positions = config.get_relative_positions_matrix().T
    images = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])
    counts, distances = [], []
    for position in positions:
        delta = (positions[None, :, :] - position + images[:, None, :]).reshape(-1, 3) @ basis.T
        length = np.linalg.norm(delta, axis=1)
        length = length[length > 1e-8]
        shortest = length.min()
        distances.append(shortest)
        counts.append(int(np.sum(length < shortest + 1e-6)))
    return counts, distances


@pytest.mark.parametrize("name", CASES)
def test_generators_equal_the_reference(name):
    generator, arguments, _, _ = CASES[name]
    config = generator(*arguments)
    reference = load_reference("lattice")[name]
    assert np.allclose(np.asarray(config.get_basis(), dtype=float), reference["basis"], rtol=0, atol=1e-12)
    assert np.allclose(config.get_relative_positions_matrix(), reference["relative_positions"], rtol=0, atol=1e-15)
    assert symbols(config) == reference["symbols"]


@pytest.mark.parametrize("name", CASES)
def test_number_and_kind_of_atoms(name):
    generator, arguments, sites, composition = CASES[name]
    config = generator(*arguments)
    factor = arguments[-2]
    cells = factor[0] * factor[1] * factor[2]
    assert config.get_num_atoms() == sites * cells
    assert collections.Counter(symbols(config)) == {symbol: number * cells for symbol, number in composition.items()}
    positions = config.get_relative_positions_matrix()
    assert positions.shape == (3, config.get_num_atoms())
    assert np.all((positions >= 0) & (positions < 1))
    assert np.allclose(config.get_cartesian_positions_matrix(), np.asarray(config.get_basis()) @ positions)


@pytest.mark.parametrize("name", FCC_BASED)
def test_ordered_structures_of_fcc_sit_on_an_fcc_lattice(name):
    generator, arguments, _, _ = CASES[name]
    counts, distances = nearest_neighbors(generator(*arguments))
    assert set(counts) == {12}
    assert np.allclose(distances, A / np.sqrt(2))


@pytest.mark.parametrize("name", BCC_BASED)
def test_structures_of_bcc_sit_on_a_bcc_lattice(name):
    generator, arguments, _, _ = CASES[name]
    lattice_constant = arguments[-1]
    counts, distances = nearest_neighbors(generator(*arguments))
    assert set(counts) == {8}
    assert np.allclose(distances, np.sqrt(3) / 2 * lattice_constant)


@pytest.mark.parametrize("generator, factor", [(lattice.generate_fcc001, (4, 4, 4)), (lattice.generate_fcc111, (6, 4, 3))])
def test_neighbor_lists_of_fcc(generator, factor):
    config = generator(Element.Al, factor, A)
    config.update_neighbor_list([3.5, 4.8, 5.3])
    first, second, third = config.get_neighbor_lists()
    assert {len(neighbors) for neighbors in first} == {12}
    assert {len(neighbors) for neighbors in second} == {6}
    assert {len(neighbors) for neighbors in third} == {24}
    for site, neighbors in enumerate(first):
        assert len(set(neighbors)) == 12
        assert all(site in first[other] for other in neighbors)


def test_neighbor_lists_of_a_small_box():
    # two cells of the search grid along every direction
    config = lattice.generate_fcc001(Element.Al, (3, 3, 3), A)
    config.update_neighbor_list([3.5, 4.8, 5.3])
    assert [{len(neighbors) for neighbors in shell} for shell in config.get_neighbor_lists()] == [{12}, {6}, {24}]
    config = lattice.generate_fcc001(Element.Al, (2, 2, 2), A)
    config.update_neighbor_list([3.5])
    first = config.get_neighbor_lists()[0]
    assert {len(neighbors) for neighbors in first} == {12}
    assert all(len(set(neighbors)) == 12 for neighbors in first)


def test_wrap_brings_positions_back_into_the_cell():
    config = lattice.generate_fcc001(Element.Al, (2, 2, 2), A)
    positions = config.get_relative_positions_matrix().copy()
    positions[:, 0] = [1.25, -0.5, 2.0]
    config.set_relative_positions_matrix(positions)
    config.wrap()
    assert np.allclose(config.get_relative_positions_matrix()[:, 0], [0.25, 0.5, 0.0])
    assert np.allclose(config.get_cartesian_positions_matrix()[:, 0], np.array([0.25, 0.5, 0.0]) * 2 * A)


def test_wrap_of_a_position_just_below_zero():
    config = lattice.generate_fcc001(Element.Al, (4, 4, 4), A)
    positions = config.get_relative_positions_matrix().copy()
    positions[0, 0] = -1e-17
    config.set_relative_positions_matrix(positions)
    config.wrap()
    assert config.get_relative_positions_matrix()[0, 0] == 0.0
    config.update_neighbor_list([3.5])
    assert {len(neighbors) for neighbors in config.get_neighbor_lists()[0]} == {12}


def test_one_structure_is_put_into_another():
    matrix = lattice.generate_fcc111(Element.Al, (8, 5, 3), A)
    sites = matrix.get_num_atoms()
    block = lattice.generate_l12(Element.Mg, Element.Zn, (2, 2, 2), A)
    result = lattice.integrate_fcc111_from_fcc001(matrix, block)
    # the atoms of the block take the places of the atoms of the matrix that they fall on
    assert result.get_num_atoms() == sites
    assert collections.Counter(symbols(result)) == {"Al": sites - 32, "Mg": 8, "Zn": 24}
    counts, distances = nearest_neighbors(result)
    assert set(counts) == {12}
    assert np.allclose(distances, A / np.sqrt(2), atol=1e-6)


def test_elements():
    assert Element.from_symbol("Mg") is Element.Mg
    assert Element.from_atomic_number(13) is Element.Al
    assert Element.Zn.atomic_number == 30
    assert Element.Zn.mass == pytest.approx(65.38, abs=0.01)
    assert Element.X.mass == 0.0
    with pytest.raises(ValueError):
        Element.from_symbol("Xx")


def test_exchange_with_ase():
    ase = pytest.importorskip("ase")
    config = lattice.generate_l12(Element.Al, Element.Mg, (2, 2, 2), A)
    atoms = lattice.Config.to_ase(config)
    assert isinstance(atoms, ase.Atoms)
    assert atoms.get_chemical_symbols() == symbols(config)
    assert np.allclose(atoms.get_positions().T, config.get_cartesian_positions_matrix())
    assert list(atoms.get_pbc()) == [True, True, True]
    back = lattice.Config.from_ase(atoms)
    assert symbols(back) == symbols(config)
    assert np.allclose(back.get_relative_positions_matrix(), config.get_relative_positions_matrix())


def test_exchange_with_ase_for_a_cell_that_is_not_orthogonal():
    ase = pytest.importorskip("ase")
    atoms = ase.Atoms("AlMg", scaled_positions=[[0, 0, 0], [0.5, 0.25, 0.125]],
                      cell=[[4, 0, 0], [1, 3, 0], [0.5, 0.7, 5]], pbc=[True, True, False])
    config = lattice.Config.from_ase(atoms)
    assert np.allclose(config.get_cartesian_positions_matrix().T, atoms.get_positions())
    assert np.allclose(config.get_relative_positions_matrix().T, [[0, 0, 0], [0.5, 0.25, 0.125]])
    back = lattice.Config.to_ase(config)
    assert np.allclose(np.array(back.get_cell()), np.array(atoms.get_cell()))
    assert np.allclose(back.get_positions(), atoms.get_positions())
    assert list(back.get_pbc()) == [True, True, False]


def test_delete_atom():
    config = lattice.generate_l10(Element.Al, Element.Mg, (2, 2, 2), A)
    before = config.get_relative_positions_matrix().copy()
    elements = symbols(config)
    config.delete_atom([3, 10])
    assert config.get_num_atoms() == 30
    kept = [i for i in range(32) if i not in (3, 10)]
    assert symbols(config) == [elements[i] for i in kept]
    assert np.array_equal(config.get_relative_positions_matrix(), before[:, kept])
    # the atoms that stay are numbered without gaps, so the sites can be sorted again
    config.reassign_lattice()
    assert config.get_num_atoms() == 30
    assert collections.Counter(symbols(config)) == collections.Counter(elements[i] for i in kept)
    config.update_neighbor_list([3.5])


def test_atom_jump_shows_in_the_output():
    pytest.importorskip("ase")
    config = lattice.generate_l10(Element.Al, Element.Mg, (2, 2, 2), A)
    before = lattice.Config.to_ase(config)
    assert before.get_chemical_symbols()[0] != before.get_chemical_symbols()[2]
    config.atom_jump((0, 2))
    after = lattice.Config.to_ase(config)
    # the two atoms have changed places, all others are where they were
    assert after.get_chemical_symbols() == before.get_chemical_symbols()
    assert np.allclose(after.get_positions()[0], before.get_positions()[2])
    assert np.allclose(after.get_positions()[2], before.get_positions()[0])
    others = [i for i in range(len(before)) if i not in (0, 2)]
    assert np.allclose(after.get_positions()[others], before.get_positions()[others])
    # and back
    config.atom_jump((0, 2))
    assert np.allclose(lattice.Config.to_ase(config).get_positions(), before.get_positions())
