# The example of the pictures features_1 to features_4: a jump in a random alloy, the sites around it in the frame of the jump, one class of sites and one class
# of pairs with the entries of the encoding that they give. Written as features.json for render_features.py and draw_features.py.
#   python3 features_data.py <output folder>
import json
import os
import sys

import numpy as np

from configtools import generate
from configtools.pred.features import jump_environment

A = 4.046
ELEMENTS = ("Al", "Mg", "Zn")
environment = jump_environment("mm2")
site_classes = [members[:, 0] for _, members in environment.classes if members.shape[1] == 1]
pair_classes = [(symmetric, members) for symmetric, members in environment.classes if members.shape[1] == 2]
window = site_classes[0]                                   # the four sites halfway between the vacancy and the atom
for seed in range(1000):                                   # an example in which the classes that are shown hold all three elements
    config = generate.random_alloy("Al", {"Mg": 60, "Zn": 60}, (4, 4, 4), A, vacancies=1, seed=seed)
    vacancy = config.vacancy
    atom = int(config.neighbors(1)[vacancy][0])
    kinds = config.symbols[environment.order(config, vacancy, atom)]
    if config.symbols[atom] != "Mg" or sorted(kinds[window]) != ["Al", "Al", "Mg", "Zn"]:
        continue
    chosen = [n for n, (symmetric, members) in enumerate(pair_classes)
              if not symmetric and len(members) == 4 and set(members[:, 0]) == set(window)
              and np.all(environment.sites[members[:, 1], 0] == 2) and len({tuple(k) for k in kinds[members]}) >= 3]
    if chosen:
        break
symmetric, pairs = pair_classes[chosen[0]]
scale = np.array([A * 2 ** 0.5 / 4, A * 2 ** 0.5 / 4, A / 2])
encoding = environment.encode(config, vacancy, atom, ELEMENTS)
site_entries = encoding[:3]                                # the class of the window is the first one
offset = 3 * len(site_classes) + sum(6 if s else 9 for s, _ in pair_classes[:chosen[0]])
pair_entries = encoding[offset:offset + 9]
assert np.allclose(site_entries, [np.mean(kinds[window] == e) for e in ELEMENTS])
assert np.allclose(pair_entries, [np.mean([tuple(k) == (e, f) for k in kinds[pairs]]) for e in ELEMENTS for f in ELEMENTS])
out = {"seed": seed, "sites": (environment.sites * scale).round(4).tolist(), "kinds": kinds.tolist(), "jumping": str(config.symbols[atom]),
       "vacancy": [-scale[0], 0, 0], "atom": [scale[0], 0, 0], "window": window.tolist(), "pairs": pairs.tolist(),
       "site_entries": site_entries.tolist(), "pair_entries": pair_entries.tolist(),
       "counts": {"site_classes": len(site_classes), "pair_classes": len(pair_classes),
                  "like": sum(s for s, _ in pair_classes), "length": len(encoding), "length_mmm": jump_environment("mmm").length(3)}}
with open(os.path.join(sys.argv[1], "features.json"), "w") as file:
    json.dump(out, file)
print(seed, kinds[window], kinds[pairs].tolist(), site_entries, pair_entries, out["counts"])
