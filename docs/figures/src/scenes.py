# The atoms of the turning pictures of cells.webp, written as scenes.json for render_turns.py.
#   python3 scenes.py <output folder>
import json
import os
import sys

import numpy as np

from configtools import generate, neb

A = 4.046
out = {}


def cell(name, case, center=None):
    """a cell of 4 x 4 x 4 fcc cells, shifted so that the vacancy (or the given sites) is in the middle; the host atoms are drawn small"""
    config, atoms = case
    length = 4 * A
    vacancy = config.vacancy
    middle = config.positions[vacancy] if center is None else config.positions[center].mean(axis=0)
    shifted = ((config.positions - middle + 0.5) % 1.0) * length
    host = config.symbols == "Al"
    host[atoms] = False
    out[name] = {"box": [[0, 0, 0], [length] * 3], "scale": 31.0, "radius": 0.82, "target": [length / 2] * 3,
                 "small": shifted[host].round(4).tolist(),
                 "atoms": [[*shifted[i].round(4).tolist(), str(config.symbols[i])] for i in range(len(config))
                           if not host[i] and i != vacancy],
                 "vacancies": [shifted[vacancy].round(4).tolist()],
                 "arrows": [[shifted[a].round(4).tolist(), shifted[vacancy].round(4).tolist()] for a in atoms]}


def pick(cases, wanted):
    """the first case with these solutes next to the jump and an Al atom that jumps"""
    for config, (atom,) in cases:
        others = sorted(s for i, s in enumerate(config.symbols) if s not in ("Al", "X") and i != atom)
        if config.symbols[atom] == "Al" and others == sorted(wanted):
            return config, [atom]
    raise ValueError(wanted)


elements = ("Al", "Mg", "Zn")
cell("random", neb.random_cases("Al", {"Mg": 9, "Zn": 9}, jumps=3, seed=4)[0])
cell("single", pick(neb.single_solute_cases("Al", elements), ["Zn"]))
cell("pair", pick(neb.solute_cluster_cases("Al", elements, size=2), ["Mg", "Zn"]))
cell("triplet", pick(neb.solute_cluster_cases("Al", elements, size=3), ["Mg", "Zn", "Zn"]))
cell("neighborhood", neb.neighborhood_cases("Al", {"Mg": 7, "Zn": 11}, jumps=3, seed=3)[0])
ordered = neb.ordered_cluster_cases("Al", generate.l12("Mg", "Zn", (2, 2, 2), A), jumps=3, seed=5)[0]
cell("ordered", ordered, center=np.flatnonzero(np.isin(ordered[0].symbols, ("Mg", "Zn"))))

with open(os.path.join(sys.argv[1], "scenes.json"), "w") as file:
    json.dump(out, file)
print({name: (len(s["atoms"]), len(s["small"]), len(s["arrows"])) for name, s in out.items()})
