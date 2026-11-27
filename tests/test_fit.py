"""Fitting of the coefficients: the quartic polynomial of a path and the regression."""
import json

import numpy as np
import pandas as pd
import pytest

from configtools import fit


def path(forward, backward, length):
    """Seven points of a quartic double well with the given barriers and distance of the minima."""
    d_e = forward - backward
    # find the polynomial by its defining properties, then sample it
    ks = None
    for trial in np.linspace(0.5, 20, 4000):
        if abs(fit.barrier(d_e, length, trial) - forward) < 2e-3:
            ks = trial
            break
    assert ks is not None
    b = 4 * d_e / length ** 3
    a = ks / (4 * length ** 2)
    c = (9 * b ** 2 - 16 * a ** 2 * length ** 2) / (32 * a)
    x1 = (-3 * b - np.sqrt(9 * b ** 2 - 32 * a * c)) / (8 * a)
    x = np.linspace(x1, x1 + length, 7)
    x[3] = 0.0
    energy = a * x ** 4 + b * x ** 3 + c * x ** 2
    return x - x1, energy - energy[0], ks


@pytest.mark.parametrize("forward, backward, length", [(0.6, 0.6, 2.8), (0.45, 0.7, 3.1), (0.8, 0.3, 2.5)])
def test_quartic_path_recovers_a_quartic(forward, backward, length):
    distance, energy, ks = path(forward, backward, length)
    result = fit.quartic_path(distance, energy)
    assert result["D"] == pytest.approx(length, rel=1e-3)
    assert result["dE"] == pytest.approx(forward - backward, abs=1e-3)
    assert result["Ea"] == pytest.approx(energy.max(), abs=1e-3)
    assert result["Kf"] + result["Kb"] == pytest.approx(ks, rel=1e-2)
    # and back: the barrier from the three quantities
    assert fit.barrier(result["dE"], result["D"], result["Kf"] + result["Kb"]) == pytest.approx(result["Ea"], abs=1e-9)


def test_barrier():
    # without an energy difference the barrier is Ks D^2 / 64
    assert fit.barrier(0.0, 2.8, 4.0) == pytest.approx(4.0 * 2.8 ** 2 / 64)
    # going back, the barrier is lower by the energy difference
    assert fit.barrier(0.2, 2.8, 4.0) - fit.barrier(-0.2, 2.8, 4.0) == pytest.approx(0.2)
    # only Ks D^2 counts: a longer path with weaker curvature has the same barrier
    assert fit.barrier(0.1, 2.8, 4.0) == pytest.approx(fit.barrier(0.1, 5.6, 1.0))


def test_split_is_that_of_scikit_learn():
    model_selection = pytest.importorskip("sklearn.model_selection")
    train, test = fit._split(103, 0.2, 0)
    expected_train, expected_test = model_selection.train_test_split(np.arange(103), test_size=0.2, random_state=0)
    assert list(train) == list(expected_train) and list(test) == list(expected_test)


def made_up_table(rows=240, seed=3):
    """A table with random features whose energies and paths follow a known model."""
    rng = np.random.default_rng(seed)
    theta = rng.normal(size=12)
    weights_d, weights_k = rng.normal(scale=0.02, size=20), rng.normal(scale=0.05, size=30)
    records = []
    for index in range(rows // 2):
        start, end = rng.random(12), rng.random(12)
        mmm_f = rng.random(20)
        mmm_b = mmm_f  # this encoding does not tell the two ends of a jump apart
        mm2_f, mm2_b = rng.random(30), rng.random(30)
        d_e = 0.05 * (end - start) @ theta
        length = float(np.exp(1.0 + (mmm_f + mmm_b) @ weights_d / 2))
        ks = float(np.exp(1.2 + (mm2_f + mm2_b) @ weights_k))
        forward = float(fit.barrier(d_e, length, ks))
        b = 4 * d_e / length ** 3
        a = ks / (4 * length ** 2)
        c = (9 * b ** 2 - 16 * a ** 2 * length ** 2) / (32 * a)
        x1 = (-3 * b - np.sqrt(9 * b ** 2 - 32 * a * c)) / (8 * a)
        x = np.linspace(x1, x1 + length, 7)
        x[3] = 0.0
        energy = a * x ** 4 + b * x ** 3 + c * x ** 2
        atom = ("Al", "Mg")[index % 2]
        common = dict(index=index, migration_atom=atom, e0=forward - d_e / 2)
        records.append(dict(common, migration_barriers=forward, energy_difference=d_e,
                            energy_start=0.05 * start @ theta, energy_end=0.05 * end @ theta,
                            min_erg_distance=length, cluster_expansion_start=start, cluster_expansion_end=end,
                            one_hot_encode_forward_mmm=mmm_f, one_hot_encode_backward_mmm=mmm_b,
                            one_hot_encode_forward_mm2=mm2_f, one_hot_encode_backward_mm2=mm2_b,
                            distance_list=x - x1, energy_list=energy - energy[0]))
        records.append(dict(common, migration_barriers=forward - d_e, energy_difference=-d_e,
                            energy_start=0.05 * end @ theta, energy_end=0.05 * start @ theta,
                            min_erg_distance=length, cluster_expansion_start=end, cluster_expansion_end=start,
                            one_hot_encode_forward_mmm=mmm_b, one_hot_encode_backward_mmm=mmm_f,
                            one_hot_encode_forward_mm2=mm2_b, one_hot_encode_backward_mm2=mm2_f,
                            distance_list=(x[-1] - x)[::-1], energy_list=(energy - energy[-1])[::-1]))
    return pd.DataFrame(records)


@pytest.fixture(scope="module")
def result():
    return fit.fit_coefficients(made_up_table(), components=30, ridge_barrier=1e-6)


def test_fit_recovers_a_known_model(result):
    errors = result.errors()
    assert len(result.train) == 192 and len(result.test) == 48
    assert errors.loc["energy difference (eV)", "rmse test"] < 1e-6
    assert errors.loc["D (A)", "R2 test"] > 0.99
    assert errors.loc["Ks (eV/A^2)", "R2 test"] > 0.99
    assert errors.loc["barrier (eV)", "R2 test"] > 0.99
    assert "barrier (eV)" in result.summary()


def test_coefficient_file(result, tmp_path):
    coefficients = result.coefficients
    assert sorted(coefficients) == ["Al", "Base", "Mg"]
    assert len(coefficients["Base"]["theta"]) == 12
    entry = coefficients["Al"]
    # no more components than features
    assert np.shape(entry["U_mmm"]) == (20, 20) and np.shape(entry["U_mm2"]) == (30, 30)
    assert (len(entry["theta_D"]), len(entry["theta_Ks"])) == (20, 30)
    path = tmp_path / "coefficients.json"
    fit.write_coefficients(coefficients, path)
    read = json.loads(path.read_text())
    again = fit.predict(read, result.table)
    assert np.allclose(again["Ea"], result.table["predicted_Ea"])
    with pytest.raises(KeyError):
        fit.predict({"Base": coefficients["Base"]}, result.table)


def test_repeats_and_filters():
    table = made_up_table(rows=120)
    twice = fit.fit_coefficients([table, table], repeats=[1, 2], components=10)
    assert len(twice.table) == 3 * len(table)
    shortest, longest = table["min_erg_distance"].min(), table["min_erg_distance"].max()
    middle = (shortest + longest) / 2
    limited = fit.fit_coefficients(table, path_length_range=(shortest - 1, middle), components=10)
    assert 0 < len(limited.table) < len(table)
    assert limited.table["min_erg_distance"].max() < middle
    strict = fit.fit_coefficients(table, energy_tolerances=(1.0, 1e-3), components=10)
    assert len(strict.table) == len(table)  # the energies follow the model, so nothing is dropped


def test_energy_shift_leaves_the_jumps_alone():
    table = made_up_table(rows=120)
    plain = fit.fit_coefficients(table, components=10)
    shifted = fit.fit_coefficients(table, components=10, energy_shift=lambda t: 0.5 + 0.0 * t["energy_start"])
    assert np.allclose(shifted.table["energy_start"], plain.table["energy_start"] - 0.5)
    assert np.allclose(shifted.table["energy_difference"], plain.table["energy_difference"])
    assert np.allclose(shifted.table["predicted_D"], plain.table["predicted_D"])


def test_cross_validation_keeps_structures_together():
    table = made_up_table(rows=160)
    validated = fit.cross_validate(table, folds=4, components=30, ridge_barrier=1e-6)
    assert len(validated) == len(table)
    assert sorted(set(validated["fold"])) == [0, 1, 2, 3]
    # a jump and the jump back are one structure
    assert validated.groupby("index")["fold"].nunique().max() == 1
    errors = fit.errors_by(validated)
    assert errors.loc["all", "rows"] == len(table)
    assert errors.loc["all", "rmse dE"] < 1e-6 and errors.loc["all", "R2 Ea"] > 0.95
    by_atom = fit.errors_by(validated, "migration_atom")
    assert list(by_atom.index) == ["Al", "Mg"] and by_atom["rows"].sum() == len(table)
