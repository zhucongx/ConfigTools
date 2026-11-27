"""Generators of structures."""
import collections

import numpy as np
import pytest

from configtools import generate

from conftest import LATTICE_CONSTANT as A, load_reference

A_BCC = 2.86
#: generator, arguments, sites of the unit of the structure, atoms of every element in it
CASES = {
    "fcc001": (generate.fcc001, ("Al", (2, 2, 2), A), 4, {"Al": 4}),
    "fcc111": (generate.fcc111, ("Al", (2, 1, 1), A), 6, {"Al": 6}),
    "bcc001": (generate.bcc001, ("Fe", (2, 2, 2), A_BCC), 2, {"Fe": 2}),
    "bcc111": (generate.bcc111, ("Fe", (1, 1, 1), A_BCC), 6, {"Fe": 6}),
    "l10": (generate.l10, ("Al", "Mg", (2, 2, 2), A), 4, {"Al": 2, "Mg": 2}),
    "l11": (generate.l11, ("Al", "Mg", (1, 1, 1), A), 32, {"Al": 16, "Mg": 16}),
    "l12": (generate.l12, ("Al", "Mg", (2, 2, 2), A), 4, {"Al": 1, "Mg": 3}),
    "l10star": (generate.l10star, ("Al", "Mg", (1, 2, 2), A), 8, {"Al": 4, "Mg": 4}),
    "l12star": (generate.l12star, ("Al", "Mg", (1, 2, 2), A), 16, {"Al": 4, "Mg": 12}),
    "z1": (generate.z1, ("Al", "Mg", (2, 2, 1), A), 8, {"Al": 2, "Mg": 6}),
    "b2": (generate.b2, ("Fe", "Al", (2, 2, 2), A_BCC), 2, {"Fe": 1, "Al": 1}),
    "l21": (generate.l21, ("Al", "Mg", "Zn", (1, 1, 1), A), 16, {"Al": 4, "Mg": 4, "Zn": 8}),
    "l22": (generate.l22, ("Al", "Mg", (1, 1, 1), A), 54, {"Al": 12, "Mg": 42}),
}
ON_FCC = ("fcc001", "fcc111", "l10", "l11", "l12", "l10star", "l12star", "z1")


@pytest.mark.parametrize("name", CASES)
def test_generators(name):
    generator, arguments, sites, composition = CASES[name]
    config = generator(*arguments)
    reference = load_reference("lattice")[name]
    # the reference keeps the cell vectors as columns and the positions as columns
    assert np.allclose(config.basis.T, reference["basis"], rtol=0, atol=1e-12)
    assert np.array_equal(config.positions.T, np.array(reference["relative_positions"]))
    assert config.symbols.tolist() == reference["symbols"]
    cells = int(np.prod(arguments[-2]))
    assert len(config) == sites * cells
    assert config.counts == dict(sorted((element, number * cells) for element, number in composition.items()))
    # every structure sits on its parent lattice
    lattice_constant = arguments[-1]
    neighbors, distance = (12, lattice_constant / np.sqrt(2)) if name in ON_FCC else (8, np.sqrt(3) / 2 * lattice_constant)
    closer, first = config.neighbor_table([distance - 0.01, distance + 0.01])
    assert {len(n) for n in closer} == {0} and {len(n) for n in first} == {neighbors}


def test_one_structure_is_put_into_another():
    matrix = generate.fcc111("Al", (8, 5, 3), A)
    sites = len(matrix)
    result = generate.embed_fcc001_in_fcc111(matrix, generate.l12("Mg", "Zn", (2, 2, 2), A))
    assert result is matrix and len(result) == sites
    assert result.counts == {"Al": sites - 32, "Mg": 8, "Zn": 24}
    assert {len(n) for n in result.neighbors(1)} == {12}


def test_embed_adds_sites_that_fall_on_none():
    config = generate.fcc001("Al", (3, 3, 3), A)
    extra = generate.fcc001("Mg", (1, 1, 1), A)
    extra.positions = extra.positions + 0.25  # between the sites
    config.embed(extra)
    assert config.counts == {"Al": 108, "Mg": 4}


def test_random_alloy():
    alloy = generate.random_alloy("Al", {"Mg": 8, "Zn": 6}, (4, 4, 4), A, vacancies=1, seed=1)
    assert alloy.counts == {"Al": 241, "Mg": 8, "X": 1, "Zn": 6}
    again = generate.random_alloy("Al", {"Mg": 8, "Zn": 6}, (4, 4, 4), A, vacancies=1, seed=1)
    assert again.symbols.tolist() == alloy.symbols.tolist()
    other = generate.random_alloy("Al", {"Mg": 8, "Zn": 6}, (4, 4, 4), A, vacancies=1, seed=2)
    assert other.symbols.tolist() != alloy.symbols.tolist()
    assert len(generate.random_alloy("Al", {"Mg": 3}, (2, 2, 2), A, orientation="111")) == 48
    with pytest.raises(ValueError):
        generate.random_alloy("Al", {"Mg": 40}, (2, 2, 2), A)
    assert collections.Counter(alloy.symbols.tolist())["Mg"] == 8


def _like_neighbors(config, shell):
    return {int(sum(config.symbols[n] == config.symbols[i] for n in config.neighbors(shell)[i]))
            for i in range(len(config))}


def test_w2_and_ch_are_layers_on_fcc():
    for structure, factor, direction, like in ((generate.w2, (4, 4, 4), (1, 1, 3), (5, 3, 12)),
                                               (generate.ch, (2, 2, 2), (2, 0, 1), (4, 4, 16))):
        config = structure("Mg", "Zn", factor, 4.046)
        plain = generate.fcc001("Al", factor, 4.046)
        assert np.allclose(config.positions, plain.positions)
        assert (config.symbols == "Mg").sum() == (config.symbols == "Zn").sum()
        # every site sees the same surroundings, so the block is periodic
        assert tuple(_like_neighbors(config, shell) for shell in (1, 2, 3)) == tuple({n} for n in like)
        # two layers of each element in turn along the direction
        height = config.cartesian @ np.array(direction) / np.linalg.norm(direction)
        layers = np.unique(np.round(height, 6))
        kinds = ["".join(sorted(set(config.symbols[np.isclose(height, layer)]))) for layer in layers]
        assert set(kinds) == {"Mg", "Zn"}
        assert all(kinds[i] != kinds[i + 2] for i in range(len(kinds) - 2))
    # a block for embedding does not have to be periodic
    assert len(generate.w2("Mg", "Zn", (2, 2, 2), 4.046)) == 32
