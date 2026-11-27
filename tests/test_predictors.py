"""Energy and barrier from a set of coefficients."""
import copy

import numpy as np
import pytest

from configtools import pred

from conftest import read_structure


@pytest.fixture(scope="module")
def coefficients():
    """Made-up coefficients of the right shape for Al, Mg and Zn."""
    rng = np.random.default_rng(5)
    result = {"Base": {"theta": (rng.normal(size=95) * 0.5).tolist()}}
    for element in ("Al", "Mg", "Zn"):
        result[element] = {
            "mu_x_mmm": rng.random(711).tolist(), "sigma_x_mmm": (0.5 + rng.random(711)).tolist(),
            "mu_x_mm2": rng.random(1401).tolist(), "sigma_x_mm2": (0.5 + rng.random(1401)).tolist(),
            "U_mmm": (rng.normal(size=(8, 711)) * 0.01).tolist(), "U_mm2": (rng.normal(size=(8, 1401)) * 0.01).tolist(),
            "theta_D": rng.normal(size=8).tolist(), "theta_Ks": rng.normal(size=8).tolist(),
            "mu_D": 1.0, "sigma_D": 0.02, "mu_Ks": 1.2, "sigma_Ks": 0.05}
    return result


def test_quartic_barrier():
    # without an energy difference the barrier is Ks D^2 / 64
    assert pred.quartic_barrier(0.0, 2.8, 4.0) == pytest.approx(4.0 * 2.8 ** 2 / 64)
    # going back, the barrier is lower by the energy difference
    assert pred.quartic_barrier(0.2, 2.8, 4.0) - pred.quartic_barrier(-0.2, 2.8, 4.0) == pytest.approx(0.2)
    # only Ks D^2 counts
    assert pred.quartic_barrier(0.1, 2.8, 4.0) == pytest.approx(pred.quartic_barrier(0.1, 5.6, 1.0))


def test_energy(coefficients):
    energy = pred.EnergyPredictor(coefficients)
    assert energy.elements == ("Al", "Mg", "Zn")
    config = read_structure("random_AlMgZn")
    assert energy(config) == pytest.approx(float(pred.cluster_features(config, energy.elements) @ energy.theta))
    # the same alloy with its atoms on other sites
    assert energy(energy.cell({0: "X", 100: "Mg"})) == pytest.approx(energy(energy.cell({1: "X", 101: "Mg"})))
    table = energy.coefficient_table()
    assert len(table) == 95 and table.loc[0, "cluster"] == "site" and table.loc[0, "elements"] == "Al"
    broken = copy.deepcopy(coefficients)
    broken["Base"]["theta"] = broken["Base"]["theta"][:-1]
    with pytest.raises(ValueError):
        pred.EnergyPredictor(broken)


def test_jump_and_jump_back(coefficients):
    barrier = pred.BarrierPredictor(coefficients)
    config = read_structure("random_AlMgZn")
    vacancy = config.vacancy
    atom = int(config.neighbors(1)[vacancy][2])
    there = barrier(config, vacancy, atom)
    assert there.barrier - there.barrier_back == pytest.approx(there.energy_difference)
    assert there.energy_difference == pytest.approx(barrier.energy.difference(config, vacancy, atom))
    after = config.jumped(vacancy, atom)
    back = barrier(after, atom, vacancy)
    assert back.energy_difference == pytest.approx(-there.energy_difference)
    assert back.path_length == pytest.approx(there.path_length)
    assert back.curvature == pytest.approx(there.curvature)
    assert back.barrier == pytest.approx(there.barrier_back)
    with pytest.raises(ValueError):
        barrier(config, atom, vacancy)


def test_binding_energies(coefficients):
    energy = pred.EnergyPredictor(coefficients)
    assert energy.binding_energy("Mg", "Zn") == pytest.approx(energy.binding_energy("Zn", "Mg"))
    assert energy.binding_energy("X", "Mg") == pytest.approx(energy.binding_energy("Mg", "X"))
    assert energy.binding_energy("Al", "Mg") == pytest.approx(0.0, abs=1e-9)  # the host binds to nothing
    table = energy.binding_table(shells=(1, 2))
    assert list(table.index) == ["Vac-Mg", "Vac-Zn", "Mg-Mg", "Mg-Zn", "Zn-Zn"]
    assert list(table.columns) == ["shell 1", "shell 2"]
    assert table.loc["Mg-Zn", "shell 1"] == pytest.approx(energy.binding_energy("Mg", "Zn"))
    with pytest.raises(ValueError):
        energy.binding_energy("X", "X")


def test_coefficient_file(coefficients, tmp_path):
    pred.write_coefficients(coefficients, tmp_path / "c.json")
    assert pred.read_coefficients(tmp_path / "c.json") == coefficients
    config = read_structure("random_AlMgZn")
    assert pred.EnergyPredictor.from_file(tmp_path / "c.json")(config) == pred.EnergyPredictor(coefficients)(config)
    assert pred.BarrierPredictor.from_file(tmp_path / "c.json").elements == ("Al", "Mg", "Zn")
