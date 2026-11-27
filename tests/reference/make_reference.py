"""Write the reference results that the tests compare with.

The files next to this script were written once, by the code of commit fd24745
(the last one before ConfigTools became an installable package), so that every
later change can be checked against what the encoders gave at that time.  For
that run NumPy 2 was given back its np.math, which that code still called, and
the generators were taken from LMClib, their home then.  Run the script again
only when an encoding is meant to change:

    python tests/reference/make_reference.py

It also writes the made-up input structures in ``tests/data`` when they are
missing.  Nothing here comes from a DFT calculation.
"""
import gzip
import json
import random
from pathlib import Path

import numpy as np

from configtools import cfg, lattice
from configtools.ansys import bond_counting, cluster_counting, cluster_expansion
from configtools.ansys import cluster_expansion_symmetry_mm2 as mm2
from configtools.ansys import cluster_expansion_symmetry_mmm as mmm
from configtools.ansys.dataset import build_pd_file

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
LATTICE_CONSTANT = 4.046
SHELLS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh")

#: file name, elements other than Al with their numbers, seed
RANDOM_CONFIGS = (
    ("random_AlMgZn.cfg", {"Mg": 24, "Zn": 20}, 1),
    ("random_AlCuMgZn.cfg", {"Cu": 14, "Mg": 18, "Zn": 16}, 2),
)


def random_config(solutes, seed):
    """A 4 x 4 x 4 fcc cell of Al with solutes and one vacancy on random sites."""
    rng = random.Random(seed)
    perfect = cfg.config.generate_fcc("Al", LATTICE_CONSTANT, 4)
    sites = list(range(perfect.number_atoms))
    rng.shuffle(sites)
    labels = {site: label for site, label in
              zip(sites, ["X"] + [e for e in sorted(solutes) for _ in range(solutes[e])])}
    atoms = []
    for atom in perfect.atom_list:
        label = labels.get(atom.atom_id, "Al")
        mass = 0.0 if label == "X" else cfg.get_atomic_mass(label)
        atoms.append(cfg.Atom(atom.atom_id, mass, label, *atom.fractional_position))
    config = cfg.Config(perfect.basis, atoms)
    config.convert_fractional_to_cartesian()
    return config


def write_inputs():
    for name, solutes, seed in RANDOM_CONFIGS:
        if not (DATA / name).exists():
            cfg.write_config(random_config(solutes, seed), str(DATA / name), False)
    write_neb_sample()


def path_energies(forward, backward, rng):
    """Seven energies along a made-up path with the given barriers."""
    d_e = forward - backward
    s = np.linspace(0.0, 1.0, 7)
    energies = d_e * s + (forward - 0.5 * d_e) * np.sin(np.pi * s) ** 2
    energies[3] = forward
    distances = np.cumsum([0.0] + [rng.uniform(0.42, 0.52) for _ in range(6)])
    return energies, distances


def write_neb_sample():
    """A folder laid out like the results of NEB calculations, with invented numbers.

    config0 and config1 hold Al, Mg and Zn; config2 also holds Cu, so a table
    for Al-Mg-Zn has to leave it out.
    """
    root = DATA / "neb_sample"
    if (root / "barriers.txt").exists():
        return
    rng = random.Random(7)
    columns = ["VacID", "JumpID", "ERGforward", "ERGbackward", "ERGstartshow", "ERGendshow",
               "ERGstart", "ERG1", "ERG2", "ERG3", "ERG4", "ERG5", "ERGend",
               "DISTstart", "DIST1", "DIST2", "DIST3", "DIST4", "DIST5", "DISTend",
               "FORCEsaddle", "DIST", "POS"]
    rows = []
    cases = (({"Mg": 5, "Zn": 5}, 11, 0.61, 0.48), ({"Mg": 12, "Zn": 3}, 12, 0.47, 0.59),
             ({"Cu": 4, "Mg": 4, "Zn": 4}, 13, 0.55, 0.52))
    for index, (solutes, seed, forward, backward) in enumerate(cases):
        folder = root / f"config{index}"
        folder.mkdir(parents=True, exist_ok=True)
        start = random_config(solutes, seed)
        start.update_neighbors()
        vacancy = cfg.get_vacancy_index(start)
        jump = start.atom_list[vacancy].first_nearest_neighbor_list[rng.randrange(12)]
        cfg.write_config(start, str(folder / "start.cfg"), False)
        end = cfg.read_config(str(folder / "start.cfg"))
        cfg.config.atoms_jump(end, (vacancy, jump))
        cfg.write_config(end, str(folder / "end.cfg"), False)
        # "relaxed" structures: every atom a little off its site, the same in both states
        shifts = [np.array([rng.uniform(-0.004, 0.004) for _ in range(3)]) for _ in start.atom_list]
        for config, name in ((start, "CONTCAR_start"), (end, "CONTCAR_end")):
            relaxed = cfg.read_config(str(folder / ("start.cfg" if config is start else "end.cfg")), False)
            for atom, shift in zip(relaxed.atom_list, shifts):
                atom.fractional_position = atom.fractional_position + shift
            relaxed.wrap_at_periodic_boundaries()
            cfg.write_poscar(relaxed, str(folder / name))
        energies, distances = path_energies(forward, backward, rng)
        e_start = -920.0 - rng.uniform(0.0, 1.0)
        rows.append([vacancy, jump, forward, backward, e_start, e_start + forward - backward,
                     *energies, *distances, rng.uniform(-0.01, 0.01), rng.uniform(2.4, 3.2),
                     distances[3]])
    with open(root / "barriers.txt", "w") as f:
        f.write("\t".join(columns) + "\n")
        for row in rows:
            f.write("\t".join(str(v) if isinstance(v, int) else f"{v:.8f}" for v in row) + "\n")


def neighbor_lists(config):
    return [[sorted(getattr(atom, f"{s}_nearest_neighbor_list")) for s in SHELLS]
            for atom in config.atom_list]


def canonical(mapping):
    """The order inside a class of equivalent clusters has no meaning."""
    return [sorted(group) for group in mapping]


def structure_reference(name, elements):
    config = cfg.read_config(str(DATA / name))
    vacancy = cfg.get_vacancy_index(config)
    jumps = sorted(config.atom_list[vacancy].first_nearest_neighbor_list)
    mapping_mmm = mmm.get_average_cluster_parameters_mapping_symmetry(config)
    mapping_mm2 = mm2.get_average_cluster_parameters_mapping_symmetry(config)
    out = {
        "elements": sorted(elements),
        "vacancy": vacancy,
        "jumps": jumps,
        "neighbors": neighbor_lists(config),
        "mapping_mmm": canonical(mapping_mmm),
        "mapping_mm2": canonical(mapping_mm2),
        "bond_counting": bond_counting.get_encode_of_config(config, set(elements)),
        "cluster_counting": cluster_counting.get_encode_of_config(config, set(elements)),
        "cluster_expansion": cluster_expansion.get_encode_of_config_old(config, set(elements) | {"X"}),
        "per_jump": [],
    }
    for jump in jumps:
        pair = (vacancy, jump)
        forward_mmm, backward_mmm = mmm.get_one_hot_encoding_list_forward_and_backward_from_mapping(
            config, pair, set(elements), mapping_mmm)
        forward_mm2, backward_mm2 = mm2.get_one_hot_encoding_list_forward_and_backward_from_mapping(
            config, pair, set(elements), mapping_mm2)
        out["per_jump"].append({
            "pair_center": cfg.get_pair_center(config, pair).tolist(),
            "rotation_matrix": cfg.get_pair_rotation_matrix(config, pair).tolist(),
            "bond_change": bond_counting.get_encode_change_of_config(config, pair, set(elements)),
            "mmm_forward": forward_mmm, "mmm_backward": backward_mmm,
            "mm2_forward": forward_mm2, "mm2_backward": backward_mm2,
        })
    return out


def plain(value):
    """Numbers, strings and lists of them, so that json can write the value."""
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [plain(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def table_reference(elements, number_of_configs):
    """The table that build_pd_file makes from the first configurations of the sample."""
    import shutil
    import tempfile

    import pandas as pd
    source = DATA / "neb_sample"
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "neb"
        folder.mkdir()
        lines = (source / "barriers.txt").read_text().splitlines()
        (folder / "barriers.txt").write_text("\n".join(lines[:number_of_configs + 1]) + "\n")
        for index in range(number_of_configs):
            shutil.copytree(source / f"config{index}", folder / f"config{index}")
        target = str(Path(tmp) / "table.pkl")
        build_pd_file(set(elements), str(folder), target)
        table = pd.read_pickle(target, compression="gzip")
    return {"columns": list(table.columns), "rows": plain(table.to_dict("records"))}


def lattice_reference():
    el = lattice.Element
    cases = {
        "fcc001": lattice.generate_fcc001(el.Al, (2, 2, 2), LATTICE_CONSTANT),
        "fcc111": lattice.generate_fcc111(el.Al, (2, 1, 1), LATTICE_CONSTANT),
        "bcc001": lattice.generate_bcc001(el.Fe, (2, 2, 2), 2.86),
        "bcc111": lattice.generate_bcc111(el.Fe, (1, 1, 1), 2.86),
        "l10": lattice.generate_l10(el.Al, el.Mg, (2, 2, 2), LATTICE_CONSTANT),
        "l11": lattice.generate_l11(el.Al, el.Mg, (1, 1, 1), LATTICE_CONSTANT),
        "l12": lattice.generate_l12(el.Al, el.Mg, (2, 2, 2), LATTICE_CONSTANT),
        "l10star": lattice.generate_l10star(el.Al, el.Mg, (1, 2, 2), LATTICE_CONSTANT),
        "l12star": lattice.generate_l12star(el.Al, el.Mg, (1, 2, 2), LATTICE_CONSTANT),
        "z1": lattice.generate_z1(el.Al, el.Mg, (2, 2, 1), LATTICE_CONSTANT),
        "b2": lattice.generate_b2(el.Fe, el.Al, (2, 2, 2), 2.86),
        "l21": lattice.generate_l21(el.Al, el.Mg, el.Zn, (1, 1, 1), LATTICE_CONSTANT),
        "l22": lattice.generate_l22(el.Al, el.Mg, (1, 1, 1), LATTICE_CONSTANT),
    }
    out = {}
    for name, config in cases.items():
        out[name] = {
            "basis": np.asarray(config.get_basis(), dtype=float).tolist(),
            "relative_positions": config.get_relative_positions_matrix().tolist(),
            "symbols": [e.symbol for e in config._element_vector],
        }
    return out


def write(name, content):
    """One json file, gzipped without a time stamp so that equal content gives equal bytes."""
    with open(HERE / (name + ".json.gz"), "wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as f:
            f.write(json.dumps(plain(content)).encode())


def main():
    write_inputs()
    write("forward", structure_reference("forward.cfg", ("Al", "Mg", "Zn")))
    write("backward", structure_reference("backward.cfg", ("Al", "Mg", "Zn")))
    write("random_AlMgZn", structure_reference("random_AlMgZn.cfg", ("Al", "Mg", "Zn")))
    write("random_AlCuMgZn", structure_reference("random_AlCuMgZn.cfg", ("Al", "Cu", "Mg", "Zn")))
    write("lattice", lattice_reference())
    write("table", {"AlMgZn": table_reference(("Al", "Mg", "Zn"), 2),
                    "AlCuMgZn": table_reference(("Al", "Cu", "Mg", "Zn"), 3)})
    print("reference written to", HERE)


if __name__ == "__main__":
    main()
