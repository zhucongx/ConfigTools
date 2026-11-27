"""The table of features and DFT results, built from a small made-up set of NEB results."""
import numpy as np
import pandas as pd
import pytest

from configtools import table

from conftest import DATA, load_reference

SAMPLE = DATA / "neb_sample"


def plain(value):
    if isinstance(value, (list, tuple, np.ndarray)):
        return [plain(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def rows(frame):
    return [{column: plain(value) for column, value in row.items()} for row in frame.to_dict("records")]


def assert_equal_to_reference(frame, reference_rows):
    """Everything as in the reference; "distance" is the length of a vector and may differ in its last digit."""
    found = rows(frame)
    assert len(found) == len(reference_rows)
    for new, old in zip(found, reference_rows):
        assert new.pop("distance") == pytest.approx(old["distance"], rel=1e-14)
        assert new == {key: value for key, value in old.items() if key != "distance"}


@pytest.fixture(scope="module")
def frame():
    return table.build({"Al", "Mg", "Zn"}, SAMPLE, progress=False)


def test_table_equals_the_reference(frame):
    reference = load_reference("table")["AlMgZn"]
    assert list(frame.columns) == reference["columns"] == table.COLUMNS
    assert_equal_to_reference(frame, reference["rows"])


def test_table_with_four_elements_equals_the_reference():
    frame = table.build({"Al", "Cu", "Mg", "Zn"}, SAMPLE, progress=False)
    assert_equal_to_reference(frame, load_reference("table")["AlCuMgZn"]["rows"])
    assert sorted(set(frame["index"])) == [0, 1, 2]


def test_calculations_with_other_elements_are_left_out(frame):
    assert sorted(set(frame["index"])) == [0, 1]  # config2 of the sample holds Cu
    assert set(frame["migration_system"]) == {"Al-Mg-Zn"}


def test_selected_calculations_and_several_processes(frame):
    one = table.build({"Al", "Mg", "Zn"}, SAMPLE, indices=[1], progress=False)
    assert list(one["index"]) == [1, 1]
    assert rows(one) == rows(frame)[2:]
    assert rows(table.build({"Al", "Mg", "Zn"}, SAMPLE, jobs=2, progress=False)) == rows(frame)


def test_two_rows_for_every_jump(frame):
    barriers = pd.read_csv(SAMPLE / "barriers.txt", sep="\t")
    for index in (0, 1):
        there, back = (row for _, row in frame[frame["index"] == index].iterrows())
        line = barriers.loc[index]
        assert (there["migration_barriers"], back["migration_barriers"]) == (line["ERGforward"], line["ERGbackward"])
        assert there["energy_difference"] == -back["energy_difference"] == line["ERGforward"] - line["ERGbackward"]
        assert there["e0"] == back["e0"] == 0.5 * (line["ERGforward"] + line["ERGbackward"])
        assert (there["energy_start"], there["energy_end"]) == (back["energy_end"], back["energy_start"])
        for kind in ("mmm", "mm2"):
            assert there[f"one_hot_encode_forward_{kind}"] == back[f"one_hot_encode_backward_{kind}"]
            assert there[f"one_hot_encode_backward_{kind}"] == back[f"one_hot_encode_forward_{kind}"]
        assert there["cluster_expansion_start"] == back["cluster_expansion_end"]
        assert there["bond_change_encode_forward"] == back["bond_change_encode_backward"]
        assert np.allclose(there["distance_list"][-1] - np.asarray(there["distance_list"])[::-1], back["distance_list"])
        assert np.allclose((np.asarray(there["energy_list"]) - there["energy_list"][-1])[::-1], back["energy_list"])
        assert there["distance"] == pytest.approx(4.046 / np.sqrt(2))
    row = frame.iloc[0]
    assert (len(row["one_hot_encode_forward_mmm"]), len(row["one_hot_encode_forward_mm2"])) == (711, 1401)
    assert (len(row["cluster_expansion_start"]), len(row["bond_change_encode_forward"])) == (95, 42)


def test_table_file(tmp_path, frame):
    table.write(frame, tmp_path / "table.pkl")
    assert rows(table.read(tmp_path / "table.pkl")) == rows(frame)


def test_a_wrong_jump_in_barriers_is_reported(tmp_path):
    import shutil
    shutil.copytree(SAMPLE, tmp_path / "sample")
    text = (tmp_path / "sample" / "barriers.txt").read_text().splitlines()
    fields = text[1].split("\t")
    fields[1] = str(int(fields[1]) + 1)
    text[1] = "\t".join(fields)
    (tmp_path / "sample" / "barriers.txt").write_text("\n".join(text) + "\n")
    with pytest.raises(ValueError, match="config0"):
        table.build({"Al", "Mg", "Zn"}, tmp_path / "sample", indices=[0], progress=False)
