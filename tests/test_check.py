"""The look through a folder of NEB results, on a made-up folder."""
import shutil

import pytest

from configtools import check

from conftest import DATA

OUTCAR = """ vasp.6.4.2 20Jul23 (build Feb 14 2024 15:33:51) complex
 executed on             LinuxIFC date 2024.02.28  16:43:51
 POTCAR:    PAW_PBE Al 04Jan2001
 POTCAR:    PAW_PBE Mg 05Jan2001
 POTCAR:    PAW_PBE Zn 06Sep2000
   k-points           NKPTS =      4   k-points in BZ     NKDIM =      4
   ENCUT  =  450.0 eV  33.07 Ry
   ISMEAR =     1;   SIGMA  =   {sigma}  broadening in eV
  volume of cell :     4238.94
  free  energy   TOTEN  =      -920.10000000 eV
  energy  without entropy=     -920.20000000  energy(sigma->0) =     {energy:.8f}
{end}"""
END = " General timing and accounting informations for this job:\n"


def potcar(zinc):
    return "".join(f"   TITEL  = PAW_PBE {element} {date}\n   EATOM  = {energy} eV,  1.0 Ry\n"
                   for element, date, energy in (("Al", "04Jan2001", "50.0000"), ("Mg", "05Jan2001", "20.0000"),
                                                 ("Zn", "06Sep2000", zinc)))


def make(folder, index, sigma="0.40", zinc="1000.0000", finished=True, offset=0.0):
    source = DATA / "neb_sample" / f"config{index}"
    target = folder / f"config{index}"
    shutil.copytree(source, target)
    (target / "POTCAR").write_text(potcar(zinc))
    line = (DATA / "neb_sample" / "barriers.txt").read_text().splitlines()[index + 1].split("\t")
    start = float(line[4])
    for image, relative in enumerate(line[6:13]):
        path = target / f"{image:02d}"
        path.mkdir()
        (path / "OUTCAR").write_text(OUTCAR.format(sigma=sigma, energy=start + float(relative) + offset,
                                                   end=END if finished or image != 3 else ""))


@pytest.fixture()
def folder(tmp_path):
    shutil.copy(DATA / "neb_sample" / "barriers.txt", tmp_path / "barriers.txt")
    return tmp_path


def test_a_clean_folder(folder):
    for index in (0, 1, 2):
        make(folder, index)
    found = check.scan(folder)
    assert list(found.index) == [0, 1, 2]
    assert list(found["problems"]) == ["", "", ""]
    assert found.loc[0, "SIGMA"] == 0.4 and found.loc[0, "ENCUT"] == 450.0 and found.loc[0, "images"] == 7
    assert found.loc[0, "potentials"] == "Al: Al 04Jan2001 (50.0000); Mg: Mg 05Jan2001 (20.0000); Zn: Zn 06Sep2000 (1000.0000)"
    assert found.loc[2, "composition"] == "Al243 Cu4 Mg4 Zn4"
    assert len(check.batches(found)) == 1
    assert "all with the same potentials and settings" in check.report(found)


def test_two_potentials_with_the_same_title_are_told_apart(folder):
    make(folder, 0)
    make(folder, 1, zinc="1000.5000")
    make(folder, 2, sigma="0.20")
    found = check.scan(folder)
    groups = check.batches(found)
    assert len(groups) == 3
    assert set(groups["configurations"]) == {"0", "1", "2"}
    text = check.report(found)
    assert "3 groups with different potentials or settings" in text
    assert "Zn has 2 potentials" in text


def test_problems_are_named(folder):
    make(folder, 0, finished=False)
    make(folder, 1, offset=0.05)
    make(folder, 2)
    (folder / "config2" / "03" / "OUTCAR").unlink()
    found = check.scan(folder)
    assert found.loc[0, "problems"] == "run cut off in 03"
    assert found.loc[1, "problems"] == "barriers.txt does not hold the energies of the OUTCARs"
    assert found.loc[2, "problems"] == "no OUTCAR in 03"
    assert "3 calculations with problems" in check.report(found)


def test_structures_that_do_not_belong_together(folder):
    make(folder, 0)
    shutil.copy(DATA / "neb_sample" / "config1" / "CONTCAR_start", folder / "config0" / "CONTCAR_start")
    found = check.scan(folder, indices=[0])
    assert found.loc[0, "problems"] == "start.cfg and CONTCAR_start hold different atoms"
