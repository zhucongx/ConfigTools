"""Input files for the frequency calculations of a jump."""
from configtools import cfg, vasp

from conftest import DATA

FOLDER = DATA / "neb_sample" / "config0"


def free_atoms(path):
    """Numbers of the atoms that may move, and the number of all atoms, of a POSCAR with selective dynamics."""
    lines = path.read_text().splitlines()
    assert lines[7] == "selective" and lines[8] == "Direct"
    flags = [line.split()[3:] for line in lines[9:]]
    assert all(flag in (["T", "T", "T"], ["F", "F", "F"]) for flag in flags)
    return {index for index, flag in enumerate(flags) if flag[0] == "T"}, len(flags)


def test_frequency_poscars(tmp_path):
    names = ("initial", "final", "transition")
    # the made-up sample has no saddle point, so the final state stands in for it
    vasp.prepare_frequency_poscar(
        str(FOLDER / "start.cfg"), str(FOLDER / "end.cfg"),
        str(FOLDER / "CONTCAR_start"), str(FOLDER / "CONTCAR_end"),
        str(FOLDER / "CONTCAR_start"), str(FOLDER / "CONTCAR_end"), str(FOLDER / "CONTCAR_end"),
        *(str(tmp_path / name) for name in names))

    relaxed_start = cfg.read_poscar(str(FOLDER / "CONTCAR_start"), update_neighbors=False)
    relaxed_end = cfg.read_poscar(str(FOLDER / "CONTCAR_end"), update_neighbors=False)
    jump_atom = cfg.find_jump_id_from_poscar(relaxed_start, relaxed_end)
    for name in names:
        sets = [free_atoms(tmp_path / (name + suffix)) for suffix in ("", "1", "2", "3", "all")]
        assert all(total == 255 for _, total in sets)
        only_jump, first, second, third, everything = (atoms for atoms, _ in sets)
        # first the atom that jumps alone, then with the neighbors of the jump shell by shell
        assert len(only_jump) == 1
        assert only_jump < first < second < third < everything
        assert len(everything) == 255
        # 18 sites are first neighbors of the vacancy or of the atom that jumps
        assert len(first) == 1 + 18
    # the files of the three states free the same atoms
    assert free_atoms(tmp_path / "initial1")[0] == free_atoms(tmp_path / "final1")[0]
    assert jump_atom is not None


def test_incar(tmp_path):
    path = tmp_path / "INCAR"
    vasp.prepare_incar(str(path))
    settings = dict(line.split("=") for line in path.read_text().splitlines() if "=" in line)
    settings = {key.strip(): value.strip() for key, value in settings.items()}
    assert settings["IBRION"] == "8"
    assert settings["ENCUT"] == "450.00"
