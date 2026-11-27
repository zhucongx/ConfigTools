"""The features: equal to those of the code before the package, and with the symmetry they must have."""
import numpy as np
import pytest

from configtools import Config, pred, table

from conftest import DATA, STRUCTURES, cubic_operations, load_reference, read_structure, transformed

KINDS = ("mmm", "mm2")


@pytest.mark.parametrize("name, elements", STRUCTURES)
def test_features_of_a_configuration(name, elements):
    config, reference = read_structure(name), load_reference(name)
    assert pred.cluster_features(config, elements).tolist() == reference["cluster_expansion"]
    assert pred.bond_counts(config, elements).tolist() == reference["bond_counting"]


@pytest.mark.parametrize("name, elements", STRUCTURES)
def test_features_of_the_jumps(name, elements):
    config, reference = read_structure(name), load_reference(name)
    vacancy = reference["vacancy"]
    for atom, expected in zip(reference["jumps"], reference["per_jump"]):
        for kind in KINDS:
            environment = pred.jump_environment(kind)
            assert environment.encode(config, vacancy, atom, elements).tolist() == expected[f"{kind}_forward"]
            assert environment.encode(config, atom, vacancy, elements).tolist() == expected[f"{kind}_backward"]
        assert pred.bond_change(config, vacancy, atom, elements).tolist() == expected["bond_change"]


@pytest.mark.parametrize("kind, classes, three, four", [("mmm", 91, 711, 1240), ("mm2", 175, 1401, 2452)])
def test_classes_of_the_surroundings(kind, classes, three, four):
    environment = pred.jump_environment(kind)
    assert len(environment.sites) == 58  # sites in the first three shells of the two ends of a jump
    assert len(environment.classes) == classes
    assert environment.length(3) == three and environment.length(4) == four
    singles = sorted(int(m[0]) for symmetric, members in environment.classes if members.shape[1] == 1 for m in members)
    assert singles == list(range(58))  # every site is in exactly one class of single sites
    with pytest.raises(ValueError):
        pred.JumpEnvironment("m3m")


def test_cluster_feature_names():
    names = pred.cluster_feature_names(("Al", "Mg", "Zn"))
    assert len(names) == 95
    assert names[0] == (0, ("Al",)) and names[3] == (0, ("Zn",))
    assert (1, ("Mg", "X")) in names and (1, ("X", "X")) not in names
    assert len(pred.cluster_feature_names(("Al", "Mg", "Sn", "Zn"))) == 167


def test_features_do_not_change_with_the_orientation_or_the_numbering():
    """The same alloy turned, mirrored, shifted and with other site numbers has the same features."""
    elements = ("Al", "Mg", "Zn")
    config = read_structure("random_AlMgZn")
    vacancy = config.vacancy
    atom = int(config.neighbors(1)[vacancy][3])
    expected = {kind: (pred.jump_environment(kind).encode(config, vacancy, atom, elements),
                       pred.jump_environment(kind).encode(config, atom, vacancy, elements)) for kind in KINDS}
    expansion, bonds = pred.cluster_features(config, elements), pred.bond_counts(config, elements)
    change = pred.bond_change(config, vacancy, atom, elements)
    rng = np.random.default_rng(seed=2)
    operations = cubic_operations()
    for index in rng.choice(len(operations), size=8, replace=False):
        shift = rng.integers(0, 4, size=3) / 4 + np.array([0.125, 0.125, 0.0])  # a vector of the fcc lattice
        order = rng.permutation(len(config))
        moved = transformed(config, operations[index], shift, order)
        new_vacancy, new_atom = int(np.flatnonzero(order == vacancy)[0]), int(np.flatnonzero(order == atom)[0])
        for kind in KINDS:
            environment = pred.jump_environment(kind)
            assert np.array_equal(environment.encode(moved, new_vacancy, new_atom, elements), expected[kind][0])
            assert np.array_equal(environment.encode(moved, new_atom, new_vacancy, elements), expected[kind][1])
        assert np.array_equal(pred.cluster_features(moved, elements), expansion)
        assert np.array_equal(pred.bond_counts(moved, elements), bonds)
        assert np.array_equal(pred.bond_change(moved, new_vacancy, new_atom, elements), change)


def test_features_do_not_depend_on_the_size_or_shape_of_the_cell():
    """An atom in a large cell with axes along [1-10], [11-2], [111] has the surroundings it has in a cubic cell."""
    from configtools import generate
    elements = ("Al", "Mg", "Zn")
    cubic = generate.fcc001("Al", (4, 4, 4), 4.046)
    cubic.symbols[0] = "X"
    atom = int(cubic.neighbors(1)[0][0])
    cubic.symbols[atom] = "Mg"
    other = generate.fcc111("Al", (6, 4, 3), 4.046)
    other.symbols[0] = "X"
    other_atom = int(other.neighbors(1)[0][5])
    other.symbols[other_atom] = "Mg"
    for kind in KINDS:
        environment = pred.jump_environment(kind)
        assert np.array_equal(environment.encode(cubic, 0, atom, elements), environment.encode(other, 0, other_atom, elements))


@pytest.mark.parametrize("index", [0, 1])
def test_the_jump_back_is_the_mirror_image_of_the_jump(index):
    elements = ("Al", "Mg", "Zn")
    folder = DATA / "neb_sample" / f"config{index}"
    start, end = Config.read(folder / "start.cfg"), Config.read(folder / "end.cfg")
    vacancy, atom = table.find_jump(start, end)
    mm2, mmm = pred.jump_environment("mm2"), pred.jump_environment("mmm")
    # mm2 tells the two ends of the jump apart: what lies ahead before the jump lies behind after it
    assert not np.array_equal(mm2.encode(start, vacancy, atom, elements), mm2.encode(start, atom, vacancy, elements))
    assert np.array_equal(mm2.encode(end, vacancy, atom, elements), mm2.encode(start, atom, vacancy, elements))
    # mmm does not
    assert np.array_equal(mmm.encode(start, vacancy, atom, elements), mmm.encode(start, atom, vacancy, elements))
    assert np.array_equal(mmm.encode(end, vacancy, atom, elements), mmm.encode(start, vacancy, atom, elements))
    # the change of the bonds is the difference of the bond counts
    change = pred.bond_change(start, vacancy, atom, elements)
    assert np.array_equal(change, pred.bond_counts(end, elements) - pred.bond_counts(start, elements))
    # end.cfg keeps the numbers of the two: there the vacancy, still number "vacancy", sits where the atom was
    assert np.array_equal(pred.bond_change(end, vacancy, atom, elements), -change)
    # the same state made by a jump keeps the sites instead
    jumped = start.jumped(vacancy, atom)
    assert jumped.vacancy == atom
    assert np.array_equal(pred.bond_change(jumped, atom, vacancy, elements), -change)
    assert np.array_equal(pred.cluster_features(jumped, elements), pred.cluster_features(end, elements))
    assert np.array_equal(mm2.encode(jumped, atom, vacancy, elements), mm2.encode(end, vacancy, atom, elements))


def test_sums_of_the_features():
    elements = ("Al", "Mg", "Zn")
    config = read_structure("random_AlMgZn")
    features = pred.cluster_features(config, elements)
    labels = np.array([label for label, _ in pred.cluster_feature_names(elements)])
    for label in range(8):
        assert features[labels == label].sum() == pytest.approx(1.0)
    counts = pred.bond_counts(config, elements).reshape(7, 6)
    for shell, size in enumerate([12, 6, 24, 12, 24, 8, 48]):
        assert counts[shell].sum() == 256 * size // 2 - size  # all bonds but those of the vacancy
    environment = pred.jump_environment("mm2")
    encoding = environment.encode(config, config.vacancy, int(config.neighbors(1)[config.vacancy][0]), elements)
    start = 0
    for symmetric, members in environment.classes:
        size = environment._entries(symmetric, members.shape[1], 3)
        assert encoding[start:start + size].sum() == pytest.approx(1.0)
        start += size


def test_wrong_input_is_named():
    config = read_structure("random_AlCuMgZn")
    with pytest.raises(ValueError, match="Cu"):
        pred.cluster_features(config, ("Al", "Mg", "Zn"))
    with pytest.raises(ValueError):
        pred.jump_environment("mmm").encode(config, config.vacancy, int(config.neighbors(2)[config.vacancy][0]),
                                            ("Al", "Cu", "Mg", "Zn"))
