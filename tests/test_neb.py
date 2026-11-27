"""Preparing and collecting NEB calculations, with made-up results in place of VASP."""
import shutil

import numpy as np
import pandas as pd
import pytest

from configtools import Config, check, neb, table

OUTCAR = """ vasp.6.4.2 20Jul23 (build Feb 14 2024 15:33:51) complex
 executed on             LinuxIFC date 2024.02.28  16:43:51
 POTCAR:    PAW_PBE Al 04Jan2001
   k-points           NKPTS =      4   k-points in BZ     NKDIM =      4
   ENCUT  =  450.0 eV  33.07 Ry
   ISMEAR =     1;   SIGMA  =   0.40  broadening in eV
  volume of cell :     4238.94
{neb}  free  energy   TOTEN  =      -920.10000000 eV
  energy  without entropy=     -920.20000000  energy(sigma->0) =     {energy:.8f}
 General timing and accounting informations for this job:
"""


@pytest.fixture()
def potentials(tmp_path):
    folder = tmp_path / "potpaw"
    for element, energy in (("Al", "50.0000"), ("Mg", "20.0000"), ("Zn", "1000.0000")):
        (folder / element).mkdir(parents=True)
        (folder / element / "POTCAR").write_text(f"  PAW_PBE {element} 01Jan2000\n   TITEL  = PAW_PBE {element} 01Jan2000\n"
                                                 f"   EATOM  =  {energy} eV,  1.0 Ry\n End of Dataset\n")
    return folder


def test_input_texts():
    text = neb.incar(neb.INCAR_RELAX, SIGMA=0.2, NPAR=4, POTIM=None)
    assert "SIGMA = 0.2\n" in text and "NPAR = 4\n" in text and "POTIM" not in text and "ENCUT = 450.0\n" in text
    assert neb.kpoints((4, 4, 4)).splitlines()[3].split() == ["2", "2", "2"]
    assert neb.kpoints((3, 9, 20)).splitlines()[3].split() == ["3", "1", "1"]


def test_perturbed():
    from configtools import generate
    config = generate.fcc001("Al", (3, 3, 3), 4.046)
    moved = neb.perturbed(config, np.random.default_rng(1))
    shift = config._minimum_image(moved.positions - config.positions) @ config.basis
    assert 0.05 < np.abs(shift).mean() < 0.2 and np.abs(shift).max() <= 0.3
    assert moved.symbols.tolist() == config.symbols.tolist()


def test_interpolate():
    first = Config(np.eye(3) * 10, [[0.95, 0.5, 0.5], [0.2, 0.2, 0.2]], ["Al", "Mg"])
    last = Config(np.eye(3) * 10, [[0.05, 0.5, 0.5], [0.2, 0.2, 0.5]], ["Al", "Mg"])
    states = neb.interpolate(first, last, images=4)
    assert len(states) == 6
    # the first atom goes through the boundary of the cell, which is its shorter way
    assert np.allclose(states[1].positions[0], [0.97, 0.5, 0.5]) and np.allclose(states[5].positions[0] % 1, [0.05, 0.5, 0.5])
    assert np.allclose(states[2].positions[1], [0.2, 0.2, 0.32])


def test_from_random_alloys_to_a_table(tmp_path, potentials):
    """The three steps in a row; relaxations and NEB runs are replaced by files with invented energies."""
    root = tmp_path / "runs"
    jumps = neb.prepare_relaxations(root, potentials, "Al", {"Mg": 5, "Zn": 5}, configurations=2, jumps=2, seed=4,
                                    submit="#!/bin/bash\nvasp_std\n")
    assert [(j["config"], j["end"]) for j in jumps] == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert len((root / "jumps.txt").read_text().splitlines()) == 4
    start = Config.read(root / "config0" / "s" / "start.cfg")
    assert start.counts == {"Al": 245, "Mg": 5, "X": 1, "Zn": 5}
    for folder in ("s", "e_0", "e_1"):
        files = {p.name for p in (root / "config0" / folder).iterdir()}
        assert {"POSCAR", "INCAR", "KPOINTS", "POTCAR", "potentials.txt", "submit.sh"} <= files
    assert "IBRION = 2" in (root / "config0" / "s" / "INCAR").read_text()
    record = (root / "config0" / "s" / "potentials.txt").read_text()
    assert record.count("\n") == 3 and "Zn: PAW_PBE Zn 01Jan2000, EATOM 1000.0000" in record
    assert (root / "config0" / "s" / "POTCAR").read_text().count("TITEL") == 3
    # the end state is the start state with the vacancy and the atom exchanged, numbers kept
    end = Config.read(root / "config0" / "e_0" / "end.cfg")
    assert table.find_jump(start, end) == (jumps[0]["vacancy"], jumps[0]["atom"])
    # the POSCAR holds the atoms off their sites, the vacancy left out
    poscar = Config.read(root / "config0" / "s" / "POSCAR")
    assert len(poscar) == 255
    off = np.linalg.norm(start._minimum_image(poscar.positions - start.positions[start.poscar_order()]) @ start.basis, axis=1)
    assert 0.05 < off.mean() < 0.4

    # nothing is relaxed yet
    assert neb.prepare_neb(root / "config0") == []
    # "relaxations": the atoms go back to their sites
    energies = {}
    for index in (0, 1):
        for folder in ("s", "e_0", "e_1"):
            path = root / f"config{index}" / folder
            lattice = Config.read(path / ("start.cfg" if folder == "s" else "end.cfg"))
            lattice.write_poscar(path / "CONTCAR")
            energies[(index, folder)] = -920.0 - 0.1 * index - (0.0 if folder == "s" else 0.05 + 0.1 * int(folder[2:]))
            (path / "OUTCAR").write_text(OUTCAR.format(neb="", energy=energies[(index, folder)]))
    written = neb.prepare_neb(root / "config0") + neb.prepare_neb(root / "config1", submit="run\n")
    assert len(written) == 4
    run = root / "config0" / "NEB_1"
    settings = dict(line.split(" = ") for line in (run / "INCAR").read_text().splitlines())
    assert settings["IMAGES"] == "5" and settings["LCLIMB"] == ".TRUE." and settings["EDIFFG"] == "-0.05"
    assert float(settings["EFIRST"]) == energies[(0, "s")] and float(settings["ELAST"]) == energies[(0, "e_1")]
    assert sorted(p.name for p in run.iterdir() if p.is_dir()) == [f"{k:02d}" for k in range(7)]
    middle = Config.read(run / "03" / "POSCAR")
    first, last = Config.read(run / "POSCAR0"), Config.read(run / "POSCAR1")
    assert np.allclose(first._minimum_image(middle.positions - first.positions),
                       first._minimum_image(last.positions - first.positions) / 2)

    # one run is not finished; the others get invented energies along the path
    assert neb.path_results(run) is None
    for path in written[:-1]:
        folder = tmp_path / path
        index, name = int(folder.parent.name[6:]), "e_" + folder.name[4:]
        e_first, e_last = energies[(index, "s")], energies[(index, name)]
        for k in range(1, 6):
            energy = e_first + (e_last - e_first) * k / 6 + 0.6 * np.sin(np.pi * k / 6) ** 2
            (folder / f"{k:02d}" / "OUTCAR").write_text(OUTCAR.format(
                energy=energy, neb=f" NEB: projections on to tangent (spring, REAL)    -0.100000   {0.01 * k:.6f}\n"))
            shutil.copy(folder / f"{k:02d}" / "POSCAR", folder / f"{k:02d}" / "CONTCAR")
    result = neb.path_results(run)
    assert result["ERGforward"] == pytest.approx(0.6 + (energies[(0, "e_1")] - energies[(0, "s")]) / 2)
    assert result["ERGforward"] - result["ERGbackward"] == pytest.approx(energies[(0, "e_1")] - energies[(0, "s")])
    assert result["FORCEsaddle"] == 0.03 and result["DISTend"] == pytest.approx(result["DIST"])  # a straight path
    assert result["DIST"] == pytest.approx(4.046 / np.sqrt(2), rel=1e-6)  # only the atom that jumps moves
    assert result["POS"] == pytest.approx(result["DIST"] / 2)

    data = tmp_path / "data"
    collected, skipped = neb.collect(root, data)
    assert collected == 3 and len(skipped) == 1 and skipped[0].endswith("NEB_1")
    barriers = pd.read_csv(data / "barriers.txt", sep="\t")
    assert list(barriers.columns[:6]) == neb.BARRIER_COLUMNS and len(barriers) == 3
    assert (int(barriers.loc[0, "VacID"]), int(barriers.loc[0, "JumpID"])) == (jumps[0]["vacancy"], jumps[0]["atom"])
    # the data folder is what the check and the table builder read
    found = check.scan(data)
    assert list(found["problems"]) == ["", "", ""] and found.loc[0, "images"] == 7
    frame = table.build({"Al", "Mg", "Zn"}, data, progress=False)
    assert len(frame) == 6
    assert frame.loc[0, "migration_barriers"] == pytest.approx(barriers.loc[0, "ERGforward"])
    assert frame.loc[0, "migration_atom"] == jumps[0]["element"]


def test_settings_of_the_paper():
    assert (neb.INCAR_RELAX["ENCUT"], neb.INCAR_RELAX["ISMEAR"], neb.INCAR_RELAX["SIGMA"]) == (450.0, 1, 0.4)
    assert (neb.INCAR_RELAX["EDIFF"], neb.INCAR_RELAX["EDIFFG"]) == (1e-7, 1e-6)
    assert (neb.INCAR_NEB["IMAGES"], neb.INCAR_NEB["SPRING"], neb.INCAR_NEB["IOPT"]) == (5, -5, 3)
    assert (neb.INCAR_NEB["EDIFF"], neb.INCAR_NEB["EDIFFG"], neb.INCAR_NEB["LCLIMB"]) == (1e-4, -0.05, ".TRUE.")


def test_one_solute_next_to_a_jump():
    cases = neb.single_solute_cases("Al", ("Al", "Mg", "Zn"))
    # 3 elements that jump, 2 solutes, and one site of each of the 20 classes of sites that the encoding tells apart
    assert len(cases) == 3 * 2 * 20
    for start, atoms in cases[::7]:
        assert len(atoms) == 1 and start.shell_of(start.vacancy, atoms[0]) == 1
        others = [s for s in start.symbols.tolist() if s not in ("Al", "X")]
        assert 1 <= len(others) <= 2  # the solute, and the atom that jumps if it is not the host
    sites = {int(np.flatnonzero((start.symbols != "Al") & (start.symbols != "X"))[0]) for start, _ in cases[:20]}
    assert len(sites) == 20


def test_ordered_structure_in_the_host(tmp_path, potentials):
    from configtools import generate
    cluster = generate.l12("Mg", "Zn", (2, 2, 2), 4.046)
    cases = neb.ordered_cluster_cases("Al", cluster, jumps=3, vacancies_per_cluster=4, seed=2)
    assert len(cases) == 4
    for start, atoms in cases:
        counts = start.counts
        assert counts["X"] == 1 and len(start) == 256 and len(atoms) == 3
        assert counts.get("Mg", 0) + counts.get("Zn", 0) in (31, 32)  # the vacancy may sit on a site of the cluster
    found = neb.write_relaxations(tmp_path / "runs", potentials, cases[:1], seed=1)
    assert len(found) == 3 and (tmp_path / "runs" / "config0" / "e_2" / "POSCAR").exists()
    with pytest.raises(ValueError):
        neb.ordered_cluster_cases("Al", generate.bcc001("Fe", (2, 2, 2), 2.86))
    with pytest.raises(ValueError):
        neb.write_relaxations(tmp_path / "bad", potentials, [(cases[0][0], [int(cases[0][0].neighbors(2)[cases[0][0].vacancy][0])])])


def test_solutes_around_the_vacancy():
    cases = neb.neighborhood_cases("Al", {"Mg": 10, "Zn": 40}, configurations=3, jumps=4, seed=1)
    assert len(cases) == 3
    for start, atoms in cases:
        vacancy = start.vacancy
        near = sorted({int(n) for shell in (1, 2, 3) for n in start.neighbors(shell)[vacancy]})
        assert len(near) == 42 and len(atoms) == 4
        # the 42 sites take all Mg and 32 Zn; the other 8 Zn are elsewhere
        assert sorted(start.symbols[near].tolist()) == ["Mg"] * 10 + ["Zn"] * 32
        assert (start.symbols == "Zn").sum() == 40 and (start.symbols == "Al").sum() == 205
    few = neb.neighborhood_cases("Al", {"Mg": 3}, shells=1, seed=1)[0][0]
    assert sorted(few.symbols[few.neighbors(1)[few.vacancy]].tolist()) == ["Al"] * 9 + ["Mg"] * 3
    numbers = {(c.symbols == "Mg").sum() for c, _ in neb.neighborhood_cases("Al", {"Mg": 12}, 30, uniform=True, seed=1)}
    assert len(numbers) > 5 and max(numbers) <= 12
    with pytest.raises(ValueError):
        neb.neighborhood_cases("Al", {"Mg": 300})


def test_pairs_and_triplets_next_to_a_jump():
    elements = ("Al", "Mg", "Zn")
    single = neb.solute_cluster_cases("Al", elements, size=1)
    assert len(single) == len(neb.single_solute_cases("Al", elements)) == 3 * 2 * 20
    # 155 classes of pairs up to third neighbors; 18 of them are mapped onto themselves with the two sites exchanged
    assert len(neb.solute_cluster_cases("Al", elements, size=2, shell=3)) == 3 * (155 * 4 - 18)
    pairs = neb.solute_cluster_cases("Al", elements, size=2)
    triplets = neb.solute_cluster_cases("Al", elements, size=3)
    for cases, size in ((pairs, 2), (triplets, 3)):
        seen = set()
        for start, (atom,) in cases:
            solutes = np.flatnonzero((start.symbols != "Al") & (np.arange(len(start)) != atom)
                                     & (start.symbols != "X"))
            assert len(solutes) == size and start.shell_of(start.vacancy, atom) == 1
            for a in solutes:
                assert min(start.shell_of(int(a), start.vacancy), start.shell_of(int(a), atom)) <= 3
                assert all(start.shell_of(int(a), int(b)) == 1 for b in solutes if b != a)
            seen.add(tuple(start.symbols.tolist()))
        assert len(seen) == len(cases)
