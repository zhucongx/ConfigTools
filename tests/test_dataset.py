"""The table of features and DFT results, built from a small made-up set of NEB results."""
import numpy as np
import pandas as pd
import pytest

from configtools import ansys
from configtools.ansys.dataset import COLUMNS

from conftest import DATA, load_reference

SAMPLE = DATA / "neb_sample"


def plain(value):
    if isinstance(value, (list, tuple, np.ndarray)):
        return [plain(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def rows(table):
    return [{column: plain(value) for column, value in row.items()} for row in table.to_dict("records")]


@pytest.fixture(scope="module")
def table():
    return ansys.build_table({"Al", "Mg", "Zn"}, str(SAMPLE))


def test_table_equals_the_reference(table):
    reference = load_reference("table")["AlMgZn"]
    assert list(table.columns) == reference["columns"] == COLUMNS
    assert rows(table) == reference["rows"]


def test_table_with_four_elements_equals_the_reference():
    reference = load_reference("table")["AlCuMgZn"]
    table = ansys.build_table({"Al", "Cu", "Mg", "Zn"}, str(SAMPLE))
    assert rows(table) == reference["rows"]
    assert sorted(set(table["index"])) == [0, 1, 2]


def test_configurations_with_other_elements_are_left_out(table):
    # config2 of the sample holds Cu
    assert sorted(set(table["index"])) == [0, 1]
    assert set(table["migration_system"]) == {"Al-Mg-Zn"}


def test_selected_configurations():
    table = ansys.build_table({"Al", "Mg", "Zn"}, str(SAMPLE), indices=[1])
    assert list(table["index"]) == [1, 1]
    assert rows(table) == load_reference("table")["AlMgZn"]["rows"][2:]


def test_two_rows_for_every_jump(table):
    barriers = pd.read_csv(SAMPLE / "barriers.txt", sep="\t")
    for index in (0, 1):
        there, back = (row for _, row in table[table["index"] == index].iterrows())
        line = barriers.loc[index]
        assert there["migration_barriers"] == line["ERGforward"]
        assert back["migration_barriers"] == line["ERGbackward"]
        assert there["energy_difference"] == -back["energy_difference"] == line["ERGforward"] - line["ERGbackward"]
        assert there["e0"] == back["e0"] == 0.5 * (line["ERGforward"] + line["ERGbackward"])
        assert (there["energy_start"], there["energy_end"]) == (back["energy_end"], back["energy_start"])
        assert there["migration_atom"] == back["migration_atom"]
        # the surroundings of the jump back are those of the jump, seen from the other end
        for kind in ("mmm", "mm2"):
            assert there[f"one_hot_encode_forward_{kind}"] == back[f"one_hot_encode_backward_{kind}"]
            assert there[f"one_hot_encode_backward_{kind}"] == back[f"one_hot_encode_forward_{kind}"]
        assert there["cluster_expansion_start"] == back["cluster_expansion_end"]
        assert there["bond_change_encode_forward"] == back["bond_change_encode_backward"]
        assert there["cluster_expansion_forward"] == [-value for value in back["cluster_expansion_forward"]]
        # the path of the jump back runs through the same images in the other order
        assert np.allclose(there["distance_list"][-1] - np.asarray(there["distance_list"])[::-1], back["distance_list"])
        assert np.allclose((np.asarray(there["energy_list"]) - there["energy_list"][-1])[::-1], back["energy_list"])
        assert there["min_erg_distance"] == pytest.approx(back["min_erg_distance"])


def test_lengths_of_the_features(table):
    row = table.iloc[0]
    assert len(row["one_hot_encode_forward_mmm"]) == 711
    assert len(row["one_hot_encode_forward_mm2"]) == 1401
    assert len(row["cluster_expansion_start"]) == 95
    assert len(row["bond_change_encode_forward"]) == 42
    assert len(row["distance_list"]) == len(row["energy_list"]) == 7


def test_table_file(tmp_path, table):
    path = tmp_path / "table.pkl"
    ansys.build_pd_file({"Al", "Mg", "Zn"}, str(SAMPLE), str(path))
    assert rows(pd.read_pickle(path, compression="gzip")) == rows(table)


def test_several_processes_give_the_same_table(table):
    parallel = ansys.build_table({"Al", "Mg", "Zn"}, str(SAMPLE), jobs=2, progress=False)
    assert rows(parallel) == rows(table)
