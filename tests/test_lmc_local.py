"""ConfigTools against LatticeMonteCarlo: the same energies and barriers from the same coefficient file.

The test needs the program and a coefficient file, which are not part of this
repository, so it only runs where both are named:

    LMC_EXE=/path/to/lmc.exe LMC_COEFFICIENTS=/path/to/quartic_coefficients.json pytest tests/test_lmc_local.py

It lets LatticeMonteCarlo run kinetic Monte Carlo on a random alloy, follows
the run jump by jump with a Config, and compares the barrier and the energy
change of every jump in the log with the BarrierPredictor.  A canonical Monte
Carlo run of one step gives the total energy for the EnergyPredictor.
"""
import os
import subprocess

import numpy as np
import pandas as pd
import pytest

from configtools import generate, pred

EXE, COEFFICIENTS = os.environ.get("LMC_EXE"), os.environ.get("LMC_COEFFICIENTS")
pytestmark = pytest.mark.skipif(not (EXE and COEFFICIENTS), reason="set LMC_EXE and LMC_COEFFICIENTS")

STEPS = 90  # LatticeMonteCarlo writes every step of the first 98 to its log


def run(folder, parameters):
    (folder / "param.txt").write_text("".join(f"{key} {value}\n" for key, value in parameters.items()))
    result = subprocess.run([EXE, "-p", "param.txt"], cwd=folder, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr[-2000:]


@pytest.mark.parametrize("cells, temperature, seed", [(4, 800, 1), (6, 500, 2)])
def test_energies_and_barriers(tmp_path, cells, temperature, seed):
    coefficients = pred.read_coefficients(COEFFICIENTS)
    barrier = pred.BarrierPredictor(coefficients)
    host, solutes = barrier.elements[0], barrier.elements[1:]
    sites = 4 * cells ** 3
    alloy = generate.random_alloy(host, {solute: sites // 25 for solute in solutes}, (cells,) * 3, 4.046,
                                  vacancies=1, seed=seed)
    alloy.write(tmp_path / "start.cfg")
    common = {"json_coefficients_filename": os.path.abspath(COEFFICIENTS), "config_filename": "start.cfg",
              "element_set": " ".join(barrier.elements), "temperature": temperature, "log_dump_steps": 1,
              "config_dump_steps": 1000000, "seed": seed}

    run(tmp_path, {"simulation_method": "CanonicalMcSerial", "maximum_steps": 0,
                   "thermodynamic_averaging_steps": 0, **common})
    absolute = pd.read_csv(tmp_path / "cmc_log.txt", sep=r"\s+")["absolute_energy"].iloc[0]
    assert barrier.energy(alloy) == pytest.approx(absolute, abs=1e-8)

    run(tmp_path, {"simulation_method": "KineticMcFirstSerial", "maximum_steps": STEPS, **common})
    log = pd.read_csv(tmp_path / "kmc_log.txt", sep=r"\s+")
    log = log[log["steps"] < STEPS]
    assert len(log) == STEPS
    for _, row in log.iterrows():
        vacancy, atom = alloy.vacancy, alloy.site_of_atom(int(row["selected"]))
        jump = barrier(alloy, vacancy, atom)
        assert jump.barrier == pytest.approx(row["Ea"], abs=1e-9), f"step {int(row['steps'])}"
        assert jump.energy_difference == pytest.approx(row["dE"], abs=1e-9), f"step {int(row['steps'])}"
        alloy.jump(vacancy, atom)
    assert np.isclose(log["dE"].sum(), barrier.energy(alloy) - absolute, atol=1e-8)
