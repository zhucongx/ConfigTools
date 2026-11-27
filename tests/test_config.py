"""The configuration: files, neighbors, jumps."""
import numpy as np
import pytest

from configtools import Config, generate, table

from conftest import DATA, FCC_SHELL_SIZES, LATTICE_CONSTANT, STRUCTURES, load_reference, read_structure

NAMES = [name for name, _ in STRUCTURES]


@pytest.mark.parametrize("name, elements", STRUCTURES)
def test_read(name, elements):
    config = read_structure(name)
    assert len(config) == 256
    assert np.allclose(config.basis, 4 * LATTICE_CONSTANT * np.eye(3))
    assert config.elements == list(elements) and config.system == "-".join(elements)
    assert config.vacancy == load_reference(name)["vacancy"]
    assert config.counts["X"] == 1 and sum(config.counts.values()) == 256
    assert config.masses[config.vacancy] == 0.0


@pytest.mark.parametrize("name", NAMES)
def test_neighbors_equal_the_reference(name):
    config = read_structure(name)
    found = [[sorted(config.neighbors(shell)[site].tolist()) for shell in range(1, 8)] for site in range(len(config))]
    assert found == load_reference(name)["neighbors"]


def test_neighbors_are_mutual_and_at_the_distances_of_fcc():
    config = read_structure("random_AlMgZn")
    for shell, (size, squared) in enumerate(zip(FCC_SHELL_SIZES, (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5)), start=1):
        lists = config.neighbors(shell)
        assert {len(neighbors) for neighbors in lists} == {size}
        for site in (0, 17, 255):
            for other in lists[site]:
                assert site in lists[other]
                assert config.distance(site, other) == pytest.approx(LATTICE_CONSTANT * np.sqrt(squared))
                assert config.shell_of(site, other) == shell
    assert config.shell_of(0, 0) == 0


@pytest.mark.parametrize("factor", [(2, 2, 2), (3, 3, 3), (5, 4, 3)])
def test_neighbors_of_small_and_uneven_cells(factor):
    config = generate.fcc001("Al", factor, LATTICE_CONSTANT)
    assert [{len(n) for n in config.neighbors(shell)} for shell in (1, 2, 3)] == [{12}, {6}, {24}]


def test_neighbors_without_periodic_images():
    config = generate.fcc001("Al", (3, 3, 3), LATTICE_CONSTANT)
    config.pbc = (True, True, False)
    numbers = {len(n) for n in config.neighbors(1)}
    assert numbers == {8, 12}  # the sites of the two surfaces miss four neighbors


def test_neighbor_table_with_other_cutoffs():
    config = generate.bcc001("Fe", (4, 4, 4), 2.86)
    first, second = config.neighbor_table([2.6, 3.0])
    assert {len(n) for n in first} == {8} and {len(n) for n in second} == {6}
    with pytest.raises(ValueError):
        config.neighbor_table([3.0, 2.6])


def test_cfg_round_trip(tmp_path):
    config = read_structure("random_AlMgZn")
    config.write(tmp_path / "copy.cfg")
    copy = Config.read(tmp_path / "copy.cfg")
    assert copy.symbols.tolist() == config.symbols.tolist()
    assert np.allclose(copy.positions, config.positions, atol=1e-15) and np.allclose(copy.basis, config.basis)


def test_cfg_with_neighbor_columns_is_read(tmp_path):
    lines = (DATA / "random_AlMgZn.cfg").read_text().splitlines()
    lines[15] += " # 1 2 3"
    (tmp_path / "with_neighbors.cfg").write_text("\n".join(lines) + "\n")
    assert np.array_equal(Config.read(tmp_path / "with_neighbors.cfg").positions, read_structure("random_AlMgZn").positions)


def test_poscar_round_trip(tmp_path):
    config = read_structure("random_AlMgZn")
    config.write(tmp_path / "POSCAR")
    copy = Config.read(tmp_path / "POSCAR")
    # the vacancy is not written, and the atoms are grouped by element
    order = config.poscar_order()
    assert len(copy) == 255 and config.vacancy not in order
    assert copy.symbols.tolist() == config.symbols[order].tolist()
    assert np.allclose(copy.positions, config.positions[order], atol=1e-15)
    config.write_poscar(tmp_path / "selective", free_sites=[int(order[0]), int(order[3])])
    lines = (tmp_path / "selective").read_text().splitlines()
    assert lines[7] == "selective" and [line.split()[3] for line in lines[9:14]] == ["T", "F", "F", "T", "F"]
    assert len(Config.read(tmp_path / "selective")) == 255


def test_cartesian_poscar(tmp_path):
    (tmp_path / "POSCAR").write_text("c\n2.0\n1 0 0\n0 1 0\n0 0 2\nAl Mg\n1 1\nCartesian\n0 0 0\n1.0 1.0 2.0\n")
    config = Config.read(tmp_path / "POSCAR")
    assert np.allclose(config.basis, np.diag([2, 2, 4]))
    assert np.allclose(config.positions, [[0, 0, 0], [0.5, 0.5, 0.5]]) and config.symbols.tolist() == ["Al", "Mg"]


def test_jump():
    config = read_structure("random_AlMgZn").copy()
    vacancy = config.vacancy
    site = int(config.neighbors(1)[vacancy][4])
    element = config.symbols[site]
    after = config.jumped(vacancy, site)
    assert config.vacancy == vacancy  # the original is as it was
    assert after.vacancy == site and after.symbols[vacancy] == element
    assert after.atom_ids[vacancy] == site and after.site_of_atom(site) == vacancy
    assert np.array_equal(after.positions, config.positions)
    after.jump(vacancy, site)
    assert after.symbols.tolist() == config.symbols.tolist() and after.atom_ids.tolist() == list(range(256))


@pytest.mark.parametrize("index", [0, 1, 2])
def test_jump_is_found_from_two_states(index):
    folder = DATA / "neb_sample" / f"config{index}"
    line = (DATA / "neb_sample" / "barriers.txt").read_text().splitlines()[index + 1].split("\t")
    start, end = Config.read(folder / "start.cfg"), Config.read(folder / "end.cfg")
    vacancy, atom = table.find_jump(start, end)
    assert (vacancy, atom) == (int(line[0]), int(line[1]))
    assert start.symbols[vacancy] == "X" and start.shell_of(vacancy, atom) == 1


def test_wrap_and_vector():
    config = Config(np.diag([4.0, 4.0, 4.0]), [[1.25, -0.5, 2.0], [-1e-17, 0.9, 0.1]], ["Al", "Mg"])
    config.wrap()
    assert np.allclose(config.positions, [[0.25, 0.5, 0.0], [0.0, 0.9, 0.1]])
    assert np.all(config.positions < 1.0)
    assert np.allclose(config.vector(0, 1), [-1.0, 1.6, 0.4])
    assert config.distance(0, 1) == pytest.approx(np.sqrt(1 + 1.6 ** 2 + 0.4 ** 2))


def test_delete_and_sort():
    config = generate.l10("Al", "Mg", (2, 2, 2), LATTICE_CONSTANT)
    symbols, positions = config.symbols.tolist(), config.positions.copy()
    config.delete([3, 10])
    kept = [i for i in range(32) if i not in (3, 10)]
    assert config.symbols.tolist() == [symbols[i] for i in kept] and np.array_equal(config.positions, positions[kept])
    config.sort_sites()
    assert np.all(np.diff(np.round(config.positions[:, 0], 9)) >= 0)
    assert sorted(config.atom_ids.tolist()) == kept


def test_exchange_with_ase():
    ase = pytest.importorskip("ase")
    atoms = ase.Atoms("AlMg", scaled_positions=[[0, 0, 0], [0.5, 0.25, 0.125]],
                      cell=[[4, 0, 0], [1, 3, 0], [0.5, 0.7, 5]], pbc=[True, True, False])
    config = Config.from_ase(atoms)
    assert np.allclose(config.cartesian, atoms.get_positions()) and config.pbc == (True, True, False)
    back = config.to_ase()
    assert np.allclose(np.array(back.get_cell()), np.array(atoms.get_cell()))
    assert np.allclose(back.get_positions(), atoms.get_positions()) and list(back.get_pbc()) == [True, True, False]
    # a vacancy is not an atom
    assert len(read_structure("forward").to_ase()) == 255
