"""Energies, barriers and binding energies from a set of coefficients."""
import copy

import numpy as np
import pytest

from configtools import cfg
from configtools.model import Model

from conftest import read_structure


@pytest.fixture(scope="module")
def model():
    """Made-up coefficients of the right shape for Al, Mg and Zn."""
    rng = np.random.default_rng(5)
    coefficients = {"Base": {"theta": (rng.normal(size=95) * 0.5).tolist()}}
    for element in ("Al", "Mg", "Zn"):
        coefficients[element] = {
            "mu_x_mmm": rng.random(711).tolist(), "sigma_x_mmm": (0.5 + rng.random(711)).tolist(),
            "mu_x_mm2": rng.random(1401).tolist(), "sigma_x_mm2": (0.5 + rng.random(1401)).tolist(),
            "U_mmm": (rng.normal(size=(8, 711)) * 0.01).tolist(), "U_mm2": (rng.normal(size=(8, 1401)) * 0.01).tolist(),
            "theta_D": rng.normal(size=8).tolist(), "theta_Ks": rng.normal(size=8).tolist(),
            "mu_D": 1.0, "sigma_D": 0.02, "mu_Ks": 1.2, "sigma_Ks": 0.05}
    return Model(coefficients)


def test_elements_and_shape(model):
    assert model.elements == ["Al", "Mg", "Zn"]
    broken = copy.deepcopy(model.coefficients)
    broken["Base"]["theta"] = broken["Base"]["theta"][:-1]
    with pytest.raises(ValueError):
        Model(broken)


def test_energy_of_equal_alloys_is_equal(model):
    # the same alloy with the solute on another site
    assert model.energy(model.cell({0: "X", 100: "Mg"})) == pytest.approx(model.energy(model.cell({1: "X", 101: "Mg"})))
    config = read_structure("random_AlMgZn")
    assert np.isfinite(model.energy(config))


def test_jump_and_jump_back(model):
    config = read_structure("random_AlMgZn")
    vacancy = cfg.get_vacancy_index(config)
    atom = sorted(config.atom_list[vacancy].first_nearest_neighbor_list)[2]
    there = model.jump(config, (vacancy, atom))
    assert there["Ea"] - there["Ea_back"] == pytest.approx(there["dE"])
    after = copy.deepcopy(config)
    cfg.config.atoms_jump(after, (vacancy, atom))
    back = model.jump(after, (vacancy, atom))
    assert back["dE"] == pytest.approx(-there["dE"])
    assert back["D"] == pytest.approx(there["D"])
    assert back["Ks"] == pytest.approx(there["Ks"])
    assert back["Ea"] == pytest.approx(there["Ea_back"])
    with pytest.raises(ValueError):
        model.jump(config, (atom, vacancy))


def test_binding_energies(model):
    assert model.binding_energy("Mg", "Zn") == pytest.approx(model.binding_energy("Zn", "Mg"))
    assert model.binding_energy("X", "Mg") == pytest.approx(model.binding_energy("Mg", "X"))
    # the host does not bind to anything
    assert model.binding_energy("Al", "Mg") == pytest.approx(0.0, abs=1e-9)
    # by hand: Mg next to the vacancy against Mg far from it
    near = model.cell({0: "Mg", model._shell_sites(1)[1]: "X"})
    reference = model.cell({})
    far_site = max(range(256), key=lambda i: np.linalg.norm(
        cfg.get_fractional_distance_vector(reference.atom_list[0], reference.atom_list[i])))
    far = model.cell({0: "Mg", far_site: "X"})
    assert model.binding_energy("X", "Mg") == pytest.approx(model.energy(near) - model.energy(far))
    table = model.binding_table(shells=(1, 2))
    assert list(table.index) == ["Vac-Mg", "Vac-Zn", "Mg-Mg", "Mg-Zn", "Zn-Zn"]
    assert list(table.columns) == ["shell 1", "shell 2"]
    assert table.loc["Mg-Zn", "shell 1"] == pytest.approx(model.binding_energy("Mg", "Zn"))
