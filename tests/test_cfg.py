"""Configurations as lists of atoms: files, neighbors and the geometry of a jump."""
import numpy as np
import pytest

from configtools import cfg

from conftest import DATA, FCC_SHELL_SIZES, SHELLS, STRUCTURES, load_reference, neighbor_lists, read_structure

LATTICE_CONSTANT = 4.046
NAMES = [name for name, _ in STRUCTURES]


@pytest.mark.parametrize("name, elements", STRUCTURES)
def test_read_config(name, elements):
    config = read_structure(name)
    reference = load_reference(name)
    assert config.number_atoms == 256
    assert np.allclose(config.basis, 4 * LATTICE_CONSTANT * np.eye(3))
    assert cfg.get_config_system(config) == "-".join(elements)
    assert cfg.get_vacancy_index(config) == reference["vacancy"]
    assert list(config.get_element_list_map()) == sorted([*elements, "X"])


@pytest.mark.parametrize("name", NAMES)
def test_every_site_has_the_neighbors_of_fcc(name):
    config = read_structure(name)
    for atom in config.atom_list:
        sizes = [len(getattr(atom, f"{shell}_nearest_neighbor_list")) for shell in SHELLS]
        assert sizes == FCC_SHELL_SIZES


@pytest.mark.parametrize("name", NAMES)
def test_neighbors_equal_the_reference(name):
    assert neighbor_lists(read_structure(name)) == load_reference(name)["neighbors"]


@pytest.mark.parametrize("name", NAMES)
def test_neighbors_are_mutual_and_at_the_distances_of_fcc(name):
    config = read_structure(name)
    distances = LATTICE_CONSTANT * np.sqrt(np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]))
    for atom in config.atom_list:
        for shell, distance in zip(SHELLS, distances):
            for other in getattr(atom, f"{shell}_nearest_neighbor_list"):
                assert atom.atom_id in getattr(config.atom_list[other], f"{shell}_nearest_neighbor_list")
                vector = cfg.get_fractional_distance_vector(atom, config.atom_list[other]) @ config.basis
                assert np.linalg.norm(vector) == pytest.approx(distance, abs=1e-9)


def test_generate_fcc():
    config = cfg.config.generate_fcc("Al", LATTICE_CONSTANT, 3)
    assert config.number_atoms == 4 * 3 ** 3
    assert np.allclose(config.basis, 3 * LATTICE_CONSTANT * np.eye(3))
    positions = np.array([atom.fractional_position for atom in config.atom_list])
    assert len(np.unique(np.round(positions * 6).astype(int), axis=0)) == config.number_atoms
    assert np.all((positions >= 0) & (positions < 1))


@pytest.mark.parametrize("neighbors_info", [False, True])
def test_config_file_round_trip(tmp_path, neighbors_info):
    config = read_structure("random_AlMgZn")
    path = tmp_path / "copy.cfg"
    cfg.write_config(config, str(path), neighbors_info)
    copy = cfg.read_config(str(path))
    assert copy.number_atoms == config.number_atoms
    assert np.allclose(copy.basis, config.basis)
    for a, b in zip(config.atom_list, copy.atom_list):
        assert (a.atom_id, a.elem_type, a.mass) == (b.atom_id, b.elem_type, b.mass)
        assert np.allclose(a.fractional_position, b.fractional_position, atol=1e-15)
        # a file with neighbors brings the first three shells along
        for shell in SHELLS[:3]:
            name = f"{shell}_nearest_neighbor_list"
            assert sorted(getattr(a, name)) == sorted(getattr(b, name))


def test_poscar_round_trip(tmp_path):
    config = read_structure("random_AlMgZn")
    path = tmp_path / "POSCAR"
    cfg.write_poscar(config, str(path))
    copy = cfg.read_poscar(str(path), update_neighbors=False)
    # the vacancy is not written, and the atoms are grouped by element
    assert copy.number_atoms == config.number_atoms - 1
    elements = config.get_element_list_map()
    assert {e: len(ids) for e, ids in copy.get_element_list_map().items()} == \
           {e: len(ids) for e, ids in elements.items() if e != "X"}
    order = [i for element, ids in elements.items() if element != "X" for i in ids]
    for atom, original in zip(copy.atom_list, order):
        assert atom.elem_type == config.atom_list[original].elem_type
        assert np.allclose(atom.fractional_position, config.atom_list[original].fractional_position, atol=1e-15)
        assert np.allclose(atom.cartesian_position, config.atom_list[original].cartesian_position, atol=1e-12)


@pytest.mark.parametrize("index", [0, 1, 2])
def test_jump_is_found_from_two_states(index):
    folder = DATA / "neb_sample" / f"config{index}"
    with open(DATA / "neb_sample" / "barriers.txt") as f:
        line = f.read().splitlines()[index + 1].split("\t")
    vacancy, jump_atom = int(line[0]), int(line[1])
    start = cfg.read_config(str(folder / "start.cfg"))
    end = cfg.read_config(str(folder / "end.cfg"))
    assert cfg.find_jump_pair_from_cfg(start, end) == (vacancy, jump_atom)
    assert start.atom_list[vacancy].elem_type == "X"
    assert jump_atom in start.atom_list[vacancy].first_nearest_neighbor_list
    assert cfg.get_distance_of_atom_between(start, end, jump_atom) == pytest.approx(LATTICE_CONSTANT / np.sqrt(2))
    assert cfg.get_distance_of_config_between(start, end) == pytest.approx(LATTICE_CONSTANT)

    # in the relaxed structures the atom that jumps is the one that moves farthest
    relaxed_start = cfg.read_poscar(str(folder / "CONTCAR_start"), update_neighbors=False)
    relaxed_end = cfg.read_poscar(str(folder / "CONTCAR_end"), update_neighbors=False)
    moved = cfg.find_jump_id_from_poscar(relaxed_start, relaxed_end)
    assert relaxed_start.atom_list[moved].elem_type == start.atom_list[jump_atom].elem_type
    assert cfg.get_distance_of_atom_between(relaxed_start, relaxed_end, moved) == \
           pytest.approx(LATTICE_CONSTANT / np.sqrt(2))


@pytest.mark.parametrize("name", NAMES)
def test_pair_center_and_rotation(name):
    config = read_structure(name)
    reference = load_reference(name)
    vacancy = reference["vacancy"]
    for jump_atom, expected in zip(reference["jumps"], reference["per_jump"]):
        pair = (vacancy, jump_atom)
        assert np.allclose(cfg.get_pair_center(config, pair), expected["pair_center"], atol=1e-15)
        rotation = cfg.get_pair_rotation_matrix(config, pair)
        assert np.allclose(rotation, expected["rotation_matrix"], atol=1e-12)
        assert np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
        direction = cfg.get_fractional_distance_vector(config.atom_list[vacancy], config.atom_list[jump_atom])
        assert np.allclose(rotation[:, 0], direction / np.linalg.norm(direction), atol=1e-12)


def test_atoms_jump_gives_the_neighbors_of_the_new_state():
    start = cfg.read_config(str(DATA / "random_AlMgZn.cfg"))
    vacancy = cfg.get_vacancy_index(start)
    jump_atom = start.atom_list[vacancy].first_nearest_neighbor_list[5]
    positions = [atom.fractional_position.copy() for atom in start.atom_list]
    cfg.config.atoms_jump(start, (vacancy, jump_atom))
    assert np.array_equal(start.atom_list[vacancy].fractional_position, positions[jump_atom])
    assert np.array_equal(start.atom_list[jump_atom].fractional_position, positions[vacancy])
    # the same state with the neighbors searched from the positions
    fresh = cfg.Config(start.basis, [cfg.Atom(a.atom_id, a.mass, a.elem_type, *a.fractional_position)
                                     for a in start.atom_list])
    fresh.convert_fractional_to_cartesian()
    fresh.update_neighbors()
    assert neighbor_lists(start) == neighbor_lists(fresh)


def test_average_position_config():
    folder = DATA / "neb_sample" / "config0"
    start = cfg.read_config(str(folder / "start.cfg"))
    end = cfg.read_config(str(folder / "end.cfg"))
    vacancy, jump_atom = cfg.find_jump_pair_from_cfg(start, end)
    middle = cfg.get_average_position_config(start, end)
    assert np.allclose(middle.atom_list[vacancy].fractional_position,
                       middle.atom_list[jump_atom].fractional_position)
    assert np.allclose(middle.atom_list[vacancy].fractional_position, cfg.get_pair_center(start, (vacancy, jump_atom)))


def test_atomic_mass():
    assert cfg.get_atomic_mass("Al") == pytest.approx(26.98, abs=0.01)
    assert cfg.get_atomic_mass("Zn") == pytest.approx(65.38, abs=0.01)
