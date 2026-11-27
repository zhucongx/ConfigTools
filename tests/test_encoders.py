"""The encoders give what they gave before ConfigTools became a package."""
import math

import pytest

from configtools.ansys import bond_counting, cluster_counting, cluster_expansion
from configtools.ansys import cluster_expansion_symmetry_mm2 as mm2
from configtools.ansys import cluster_expansion_symmetry_mmm as mmm
from configtools.ansys.cluster import generate_one_hot_encode_dict_for_type

from conftest import STRUCTURES, load_reference, read_structure

ENCODERS = [("mmm", mmm), ("mm2", mm2)]


def canonical(mapping):
    """The order inside a class of equivalent clusters has no meaning."""
    return [sorted(group) for group in mapping]


def encoding_length(mapping, number_of_elements):
    """Entries of a one-hot encoding: a class of n sites has one entry for every way to fill them."""
    length = 0
    for group in mapping:
        cluster = group[0]
        if cluster[0] == -1:  # the sites of a symmetric cluster are not told apart
            length += math.comb(number_of_elements + len(cluster) - 2, len(cluster) - 1)
        else:
            length += number_of_elements ** len(cluster)
    return length


@pytest.mark.parametrize("name, elements", STRUCTURES)
def test_encodings_of_a_configuration(name, elements):
    config = read_structure(name)
    reference = load_reference(name)
    assert bond_counting.get_encode_of_config(config, set(elements)) == reference["bond_counting"]
    assert cluster_counting.get_encode_of_config(config, set(elements)) == reference["cluster_counting"]
    assert cluster_expansion.get_encode_of_config_old(config, {*elements, "X"}) == reference["cluster_expansion"]


@pytest.mark.parametrize("label, encoder", ENCODERS)
@pytest.mark.parametrize("name, elements", STRUCTURES)
def test_cluster_mapping(name, elements, label, encoder):
    mapping = encoder.get_average_cluster_parameters_mapping_symmetry(read_structure(name))
    assert canonical(mapping) == load_reference(name)[f"mapping_{label}"]


@pytest.mark.parametrize("label, encoder, classes", [("mmm", mmm, 91), ("mm2", mm2, 175)])
def test_cluster_mapping_does_not_depend_on_the_configuration(label, encoder, classes):
    mappings = [canonical(encoder.get_average_cluster_parameters_mapping_symmetry(read_structure(name)))
                for name, _ in STRUCTURES]
    assert all(mapping == mappings[0] for mapping in mappings)
    assert len(mappings[0]) == classes
    # every site around the jump is in exactly one class of single sites
    singlets = [site for group in mappings[0] if len(group[0]) == 1 for (site,) in group]
    assert sorted(singlets) == list(range(len(singlets)))


@pytest.mark.parametrize("label, encoder", ENCODERS)
@pytest.mark.parametrize("name, elements", STRUCTURES)
def test_encodings_of_the_jumps(name, elements, label, encoder):
    config = read_structure(name)
    reference = load_reference(name)
    mapping = encoder.get_average_cluster_parameters_mapping_symmetry(config)
    length = encoding_length(mapping, len(elements))
    for jump_atom, expected in zip(reference["jumps"], reference["per_jump"]):
        pair = (reference["vacancy"], jump_atom)
        forward, backward = encoder.get_one_hot_encoding_list_forward_and_backward_from_mapping(
            config, pair, set(elements), mapping)
        assert len(forward) == len(backward) == length
        assert forward == expected[f"{label}_forward"]
        assert backward == expected[f"{label}_backward"]


@pytest.mark.parametrize("name, elements", STRUCTURES)
def test_bond_change_of_the_jumps(name, elements):
    config = read_structure(name)
    reference = load_reference(name)
    for jump_atom, expected in zip(reference["jumps"], reference["per_jump"]):
        pair = (reference["vacancy"], jump_atom)
        assert bond_counting.get_encode_change_of_config(config, pair, set(elements)) == expected["bond_change"]


@pytest.mark.parametrize("elements, mmm_length, mm2_length", [(("Al", "Mg", "Zn"), 711, 1401),
                                                              (("Al", "Cu", "Mg", "Zn"), 1240, 2452)])
def test_length_of_the_encodings(elements, mmm_length, mm2_length):
    config = read_structure("mapping")
    assert encoding_length(mmm.get_average_cluster_parameters_mapping_symmetry(config), len(elements)) == mmm_length
    assert encoding_length(mm2.get_average_cluster_parameters_mapping_symmetry(config), len(elements)) == mm2_length


def test_each_class_of_an_encoding_sums_to_one():
    """Inside a class the entries are the fractions of its clusters with each filling."""
    name, elements = STRUCTURES[2]
    config = read_structure(name)
    reference = load_reference(name)
    pair = (reference["vacancy"], reference["jumps"][0])
    for encoder in (mmm, mm2):
        mapping = encoder.get_average_cluster_parameters_mapping_symmetry(config)
        forward, _ = encoder.get_one_hot_encoding_list_forward_and_backward_from_mapping(
            config, pair, set(elements), mapping)
        start = 0
        for group in mapping:
            size = encoding_length([group], len(elements))
            assert sum(forward[start:start + size]) == pytest.approx(1.0, abs=1e-12)
            start += size
        assert start == len(forward)


def test_one_hot_table():
    table = generate_one_hot_encode_dict_for_type({"Al", "Mg", "Zn"})
    assert table["Al"] == [1.0, 0.0, 0.0]
    assert table["Zn"] == [0.0, 0.0, 1.0]
    # ordered pairs: the first site counts first
    assert table["AlMg"] == [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert table["MgAl"] == [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    # pairs whose sites are equivalent: Al-Al, Al-Mg, Al-Zn, Mg-Mg, Mg-Zn, Zn-Zn
    assert table["Al-Mg"] == [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    assert table["Zn-Zn"] == [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    assert len(table) == 3 + 9 + 6


def test_cluster_expansion_of_start_and_end():
    name, elements = STRUCTURES[2]
    config = read_structure(name)
    start, end, forward, backward = cluster_expansion.get_encodes(config, config, (0, 1), set(elements))
    assert start == end == load_reference(name)["cluster_expansion"]
    assert forward == backward == [0.0] * len(start)
