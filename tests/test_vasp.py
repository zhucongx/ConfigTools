"""Input files for the frequency calculations of a jump."""
from configtools import Config, table, vasp

from conftest import DATA

FOLDER = DATA / "neb_sample" / "config0"


def free_atoms(path):
    lines = path.read_text().splitlines()
    assert lines[7] == "selective" and lines[8] == "Direct"
    flags = [line.split()[3:] for line in lines[9:]]
    assert all(flag in (["T", "T", "T"], ["F", "F", "F"]) for flag in flags)
    return {index for index, flag in enumerate(flags) if flag[0] == "T"}, len(flags)


def test_frequency_poscars(tmp_path):
    names = ("initial", "final", "transition")
    # the made-up sample has no saddle point, so the final state stands in for it
    relaxed = {"initial": FOLDER / "CONTCAR_start", "final": FOLDER / "CONTCAR_end", "transition": FOLDER / "CONTCAR_end"}
    vasp.frequency_poscars(FOLDER / "start.cfg", FOLDER / "end.cfg", FOLDER / "CONTCAR_start", FOLDER / "CONTCAR_end",
                           relaxed, {name: tmp_path / name for name in names})
    start, end = Config.read(FOLDER / "start.cfg"), Config.read(FOLDER / "end.cfg")
    vacancy, atom = table.find_jump(start, end)
    for name in names:
        sets = [free_atoms(tmp_path / (name + suffix)) for suffix in ("", "1", "2", "3", "all")]
        assert all(total == 255 for _, total in sets)
        only_jump, first, second, third, everything = (atoms for atoms, _ in sets)
        # first the atom that jumps alone, then with the neighbors of the jump shell by shell
        assert only_jump == {start.poscar_order().tolist().index(atom)}
        assert only_jump < first < second < third < everything and len(everything) == 255
        assert len(first) == 1 + 18  # 18 sites are first neighbors of the vacancy or of the atom
    assert free_atoms(tmp_path / "initial1")[0] == free_atoms(tmp_path / "final1")[0]


def test_incar(tmp_path):
    vasp.write_incar(tmp_path / "INCAR")
    settings = dict(line.split("=") for line in (tmp_path / "INCAR").read_text().splitlines() if "=" in line)
    settings = {key.strip(): value.strip() for key, value in settings.items()}
    assert settings["IBRION"] == "8" and settings["ENCUT"] == "450.00"
