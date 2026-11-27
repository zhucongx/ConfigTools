"""What must hold for any alloy, whatever the reference says.

The encodings describe an alloy and a jump in it.  They must not change when
the same alloy is turned, mirrored or shifted in its cell, and the jump back
must be the mirror image of the jump.
"""
import numpy as np
import pytest

from configtools import cfg
from configtools.ansys import bond_counting, cluster_counting, cluster_expansion
from configtools.ansys import cluster_expansion_symmetry_mm2 as mm2
from configtools.ansys import cluster_expansion_symmetry_mmm as mmm

from conftest import DATA, cubic_operations, read_structure, transformed

ELEMENTS = {"Al", "Mg", "Zn"}


def jump_encodings(config, pair, mappings):
    return [encoder.get_one_hot_encoding_list_forward_and_backward_from_mapping(config, pair, ELEMENTS, mapping)
            for encoder, mapping in zip((mmm, mm2), mappings)]


@pytest.fixture(scope="module")
def alloy():
    config = read_structure("random_AlMgZn")
    vacancy = cfg.get_vacancy_index(config)
    pair = (vacancy, sorted(config.atom_list[vacancy].first_nearest_neighbor_list)[3])
    mappings = [encoder.get_average_cluster_parameters_mapping_symmetry(config) for encoder in (mmm, mm2)]
    return config, pair, mappings


def test_encodings_do_not_change_with_the_orientation_of_the_alloy(alloy):
    config, pair, mappings = alloy
    expected_jump = jump_encodings(config, pair, mappings)
    expected_bonds = bond_counting.get_encode_of_config(config, ELEMENTS)
    expected_change = bond_counting.get_encode_change_of_config(config, pair, ELEMENTS)
    expected_clusters = cluster_counting.get_encode_of_config(config, ELEMENTS)
    expected_expansion = cluster_expansion.get_encode_of_config_old(config, {*ELEMENTS, "X"})

    rng = np.random.default_rng(seed=2)
    operations = cubic_operations()
    for index in rng.choice(len(operations), size=8, replace=False):
        # a shift by a vector of the fcc lattice
        shift = rng.integers(0, 4, size=3) / 4 + np.array([0.125, 0.125, 0.0])
        moved = transformed(config, operations[index], shift)
        assert jump_encodings(moved, pair, mappings) == expected_jump
        assert bond_counting.get_encode_of_config(moved, ELEMENTS) == expected_bonds
        assert bond_counting.get_encode_change_of_config(moved, pair, ELEMENTS) == expected_change
        assert cluster_counting.get_encode_of_config(moved, ELEMENTS) == expected_clusters
        assert cluster_expansion.get_encode_of_config_old(moved, {*ELEMENTS, "X"}) == expected_expansion


@pytest.mark.parametrize("index", [0, 1])
def test_the_jump_back_is_the_mirror_image_of_the_jump(index):
    folder = DATA / "neb_sample" / f"config{index}"
    start = cfg.read_config(str(folder / "start.cfg"))
    end = cfg.read_config(str(folder / "end.cfg"))
    pair = cfg.find_jump_pair_from_cfg(start, end)
    mappings = [encoder.get_average_cluster_parameters_mapping_symmetry(start) for encoder in (mmm, mm2)]
    (mmm_forward, mmm_backward), (mm2_forward, mm2_backward) = jump_encodings(start, pair, mappings)
    (mmm_forward_end, mmm_backward_end), (mm2_forward_end, mm2_backward_end) = jump_encodings(end, pair, mappings)

    # mm2 tells the two ends of the jump apart: what lies ahead before the jump lies behind after it
    assert mm2_forward != mm2_backward
    assert mm2_forward_end == mm2_backward
    assert mm2_backward_end == mm2_forward
    # mmm does not tell them apart
    assert mmm_forward == mmm_backward == mmm_forward_end == mmm_backward_end


@pytest.mark.parametrize("index", [0, 1])
def test_bond_change_is_the_difference_of_the_bond_counts(index):
    folder = DATA / "neb_sample" / f"config{index}"
    start = cfg.read_config(str(folder / "start.cfg"))
    end = cfg.read_config(str(folder / "end.cfg"))
    pair = cfg.find_jump_pair_from_cfg(start, end)
    change = bond_counting.get_encode_change_of_config(start, pair, ELEMENTS)
    difference = [after - before for before, after in zip(bond_counting.get_encode_of_config(start, ELEMENTS),
                                                           bond_counting.get_encode_of_config(end, ELEMENTS))]
    assert change == difference
    assert bond_counting.get_encode_change_of_config(end, pair, ELEMENTS) == [-value for value in change]


def test_bond_counts_add_up_to_the_bonds_of_the_lattice():
    config = read_structure("random_AlMgZn")
    counts = bond_counting.get_encode_of_config(config, ELEMENTS)
    # 6 kinds of bonds between 3 elements, in 7 shells; bonds of the vacancy are not counted
    assert len(counts) == 6 * 7
    vacancy = cfg.get_vacancy_index(config)
    for shell, size in enumerate([12, 6, 24, 12, 24, 8, 48]):
        bonds = config.number_atoms * size // 2 - size
        assert sum(counts[6 * shell:6 * shell + 6]) == bonds
    assert config.atom_list[vacancy].elem_type == "X"
