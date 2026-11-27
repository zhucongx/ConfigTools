"""From random alloys to the results of NEB calculations with VASP, in three steps.

1. :func:`prepare_relaxations` makes cells with one vacancy, picks jumps of
   the vacancy and writes, for every cell, a folder ``config<i>`` with the
   start state in ``s/`` and the end state of every jump in ``e_<k>/``: the
   lattice state (``start.cfg`` or ``end.cfg``) and POSCAR, INCAR, KPOINTS
   and POTCAR for the relaxation.
2. After the relaxations :func:`prepare_neb` makes ``NEB_<k>/`` in such a
   folder: the images between the two relaxed states and the input of a
   climbing-image NEB run (VTST).
3. After the NEB runs :func:`collect` gathers everything into the folder that
   :func:`configtools.check.scan` and :func:`configtools.table.build` read:
   ``barriers.txt`` and one folder per jump.

All calculations of one data set should use the same potentials and settings;
every folder gets a ``potentials.txt`` that says which POTCAR files went in.
"""
import gzip
import os
import re
import shutil
import typing

import numpy as np

from configtools import generate
from configtools.config import VACANCY, Config
from configtools.table import find_jump

__all__ = ["INCAR_RELAX", "INCAR_NEB", "incar", "kpoints", "potcar", "write_inputs", "perturbed",
           "prepare_relaxations", "interpolate", "prepare_neb", "path_results", "collect", "BARRIER_COLUMNS"]

#: settings of the relaxation of a state
INCAR_RELAX = {
    "NWRITE": 2, "PREC": "Accurate", "ISYM": 2, "NELM": 240, "NELMIN": 4,
    "NSW": 10000, "IBRION": 2, "POTIM": 0.5, "ISIF": 2,
    "ISMEAR": 1, "SIGMA": 0.4,
    "IALGO": 48, "LREAL": "AUTO", "ENCUT": 450.0, "ENAUG": 600.0, "EDIFF": 1e-7, "ISPIN": 1,
    "LWAVE": ".FALSE.", "LCHARG": ".FALSE.",
}
#: settings of a climbing-image NEB run with the VTST optimizers; EFIRST and ELAST are added
INCAR_NEB = {
    "NWRITE": 2, "PREC": "Accurate", "ISYM": 2, "NELM": 240, "NELMIN": 4,
    "NSW": 10000, "IBRION": 3, "POTIM": 0, "IOPT": 3, "ISIF": 2,
    "ISMEAR": 1, "SIGMA": 0.4,
    "IALGO": 38, "LREAL": "AUTO", "ENCUT": 450.0, "ENAUG": 600.0,
    "LCLIMB": ".TRUE.", "ICHAIN": 0, "IMAGES": 5, "SPRING": -5,
    "LWAVE": ".FALSE.", "LCHARG": ".FALSE.",
    "EDIFFG": -0.01,
}

BARRIER_COLUMNS = ["VacID", "JumpID", "ERGforward", "ERGbackward", "ERGstartshow", "ERGendshow"]


def incar(settings: typing.Dict[str, typing.Any], **changes) -> str:
    """The text of an INCAR; ``changes`` replace or add settings, and ``None`` removes one."""
    merged = {**settings, **changes}
    return "".join(f"{key} = {value}\n" for key, value in merged.items() if value is not None)


def kpoints(factor: typing.Sequence[int], density: int = 9) -> str:
    """A Monkhorst-Pack mesh with ``density`` divided by the number of unit cells along every axis."""
    mesh = "   ".join(str(max(1, density // n)) for n in factor)
    return f"Automatic mesh\n0\nMonkhorst-Pack\n{mesh}\n0.   0.   0.\n"


def potcar(elements: typing.Iterable[str], potcar_folder) -> typing.Tuple[str, str]:
    """The POTCAR of the elements in alphabetical order, and a line per element that says which file it is.

    ``potcar_folder`` holds one folder per element with its POTCAR, as the
    VASP distribution does.  The line gives the title and the energy of the
    atom, which tells apart two releases with the same title.
    """
    text, record = "", ""
    for element in sorted(set(elements) - {VACANCY}):
        path = os.path.join(potcar_folder, element, "POTCAR")
        with open(path) as f:
            part = f.read()
        title = re.search(r"TITEL\s*=\s*(.*)", part)
        energy = re.search(r"EATOM\s*=\s*([-\d.]+)", part)
        record += f"{element}: {' '.join(title.group(1).split()) if title else '?'}, " \
                  f"EATOM {energy.group(1) if energy else '?'}, {os.path.abspath(path)}\n"
        text += part
    return text, record


def write_inputs(folder, config: Config, potcar_folder, incar_text: str, kpoints_text: str,
                 submit: typing.Optional[str] = None) -> None:
    """Write POSCAR, INCAR, KPOINTS, POTCAR and potentials.txt for a calculation of ``config``."""
    os.makedirs(folder, exist_ok=True)
    config.write_poscar(os.path.join(folder, "POSCAR"))
    text, record = potcar(config.elements, potcar_folder)
    for name, content in (("INCAR", incar_text), ("KPOINTS", kpoints_text), ("POTCAR", text),
                          ("potentials.txt", record)):
        with open(os.path.join(folder, name), "w") as f:
            f.write(content)
    if submit:
        with open(os.path.join(folder, "submit.sh"), "w") as f:
            f.write(submit)


def perturbed(config: Config, rng: np.random.Generator, sigma: float = 0.15, limit: float = 0.3) -> Config:
    """A copy with every atom moved off its site by a random distance along x, y and z.

    The displacements are normal with standard deviation ``sigma`` and never
    larger than ``limit`` (in Angstrom).  It breaks the symmetry of the
    lattice, so that a relaxation finds the minimum and not a saddle point.
    """
    shift = rng.normal(0.0, sigma, size=(len(config), 3))
    while np.any(np.abs(shift) > limit):
        redo = np.abs(shift) > limit
        shift[redo] = rng.normal(0.0, sigma, size=int(redo.sum()))
    moved = Config(config.basis, config.cartesian + shift, config.symbols, cartesian=True, pbc=config.pbc)
    moved.wrap()
    return moved


def _end_state(start: Config, vacancy: int, atom: int) -> Config:
    """The state after the jump with the numbering of end.cfg: every atom keeps its number and the two move."""
    end = start.copy()
    end.positions[[vacancy, atom]] = end.positions[[atom, vacancy]]
    end._neighbors = None
    return end


def prepare_relaxations(root, potcar_folder, host: str, solutes: typing.Dict[str, int],
                        factor: typing.Sequence[int] = (4, 4, 4), lattice_constant: float = 4.046,
                        configurations: int = 1, jumps: int = 5, seed: typing.Optional[int] = None,
                        incar_settings: typing.Optional[dict] = None, submit: typing.Optional[str] = None,
                        first_index: int = 0, sigma: float = 0.15) -> typing.List[dict]:
    """Write the relaxations for jumps of the vacancy in random alloys.

    Every configuration is an fcc cell of the host with the given numbers of
    solute atoms and one vacancy on random sites.  ``jumps`` of the twelve
    neighbors of the vacancy are chosen at random; each gives an end state.
    The folders are ``root/config<i>/s`` and ``root/config<i>/e_<k>``;
    ``root/jumps.txt`` lists the jumps.  Returned is that list.

    ``submit`` is the text of a job script that is put into every folder.
    """
    rng = np.random.default_rng(seed)
    settings = incar(INCAR_RELAX if incar_settings is None else incar_settings)
    mesh = kpoints(factor)
    found = []
    for index in range(first_index, first_index + configurations):
        start = generate.random_alloy(host, solutes, tuple(factor), lattice_constant, vacancies=1,
                                      seed=int(rng.integers(2 ** 63)))
        folder = os.path.join(root, f"config{index}")
        os.makedirs(os.path.join(folder, "s"), exist_ok=True)
        start.write_cfg(os.path.join(folder, "s", "start.cfg"))
        write_inputs(os.path.join(folder, "s"), perturbed(start, rng, sigma), potcar_folder, settings, mesh, submit)
        vacancy = start.vacancy
        neighbors = rng.permutation(start.neighbors(1)[vacancy])[:jumps]
        for number, atom in enumerate(int(a) for a in neighbors):
            end = _end_state(start, vacancy, atom)
            target = os.path.join(folder, f"e_{number}")
            os.makedirs(target, exist_ok=True)
            end.write_cfg(os.path.join(target, "end.cfg"))
            write_inputs(target, perturbed(end, rng, sigma), potcar_folder, settings, mesh, submit)
            found.append({"config": index, "end": number, "vacancy": vacancy, "atom": atom,
                          "element": str(start.symbols[atom])})
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, "jumps.txt"), "a") as f:
        for jump in found:
            f.write("config {config} end {end} pair: {vacancy} {atom} {element}\n".format(**jump))
    return found


# ------------------------------------------------------------------------- NEB
def interpolate(first: Config, last: Config, images: int = 5) -> typing.List[Config]:
    """The two states and ``images`` states on the straight line between them, each atom by its shortest way."""
    step = first._minimum_image(last.positions - first.positions)
    return [Config(first.basis, first.positions + step * k / (images + 1), first.symbols, pbc=first.pbc)
            for k in range(images + 2)]


def _read_outcar(folder) -> typing.Optional[str]:
    for name, opener in (("OUTCAR.gz", gzip.open), ("OUTCAR", open)):
        path = os.path.join(folder, name)
        if os.path.exists(path):
            with opener(path, "rt", errors="replace") as f:
                return f.read()
    return None


def _energy(text: str) -> float:
    return float(re.findall(r"energy\(sigma->0\)\s*=\s*([-\d.]+)", text)[-1])


def prepare_neb(config_folder, images: int = 5, incar_settings: typing.Optional[dict] = None,
                submit: typing.Optional[str] = None) -> typing.List[str]:
    """Write the NEB runs of one ``config<i>`` folder whose relaxations are done.

    For every ``e_<k>`` with a CONTCAR, ``NEB_<k>`` gets the relaxed states as
    ``POSCAR0`` and ``POSCAR1``, the folders ``00`` to ``<images + 1>`` with
    the interpolated images (the first and the last also get the OUTCAR of
    their relaxation), KPOINTS and POTCAR of the start state, and an INCAR
    with the energies of the two states as EFIRST and ELAST.  Returned are
    the folders written; an end state that is not relaxed is left out.
    """
    start_folder = os.path.join(config_folder, "s")
    written = []
    if not os.path.exists(os.path.join(start_folder, "CONTCAR")):
        return written
    first = Config.read_poscar(os.path.join(start_folder, "CONTCAR"))
    first_outcar = _read_outcar(start_folder)
    ends = sorted((name for name in os.listdir(config_folder) if re.fullmatch(r"e_\d+", name)),
                  key=lambda name: int(name[2:]))
    for name in ends:
        end_folder = os.path.join(config_folder, name)
        last_outcar = _read_outcar(end_folder)
        if not os.path.exists(os.path.join(end_folder, "CONTCAR")) or first_outcar is None or last_outcar is None:
            continue
        last = Config.read_poscar(os.path.join(end_folder, "CONTCAR"))
        target = os.path.join(config_folder, "NEB_" + name[2:])
        os.makedirs(target, exist_ok=True)
        first.write_poscar(os.path.join(target, "POSCAR0"))
        last.write_poscar(os.path.join(target, "POSCAR1"))
        states = interpolate(first, last, images)
        for number, state in enumerate(states):
            os.makedirs(os.path.join(target, f"{number:02d}"), exist_ok=True)
            state.write_poscar(os.path.join(target, f"{number:02d}", "POSCAR"))
        for number, text in ((0, first_outcar), (len(states) - 1, last_outcar)):
            with open(os.path.join(target, f"{number:02d}", "OUTCAR"), "w") as f:
                f.write(text)
        for filename in ("KPOINTS", "POTCAR", "potentials.txt"):
            if os.path.exists(os.path.join(start_folder, filename)):
                shutil.copy(os.path.join(start_folder, filename), os.path.join(target, filename))
        settings = dict(INCAR_NEB if incar_settings is None else incar_settings)
        settings.update({"IMAGES": images, "EFIRST": _energy(first_outcar), "ELAST": _energy(last_outcar)})
        with open(os.path.join(target, "INCAR"), "w") as f:
            f.write(incar(settings))
        if submit:
            with open(os.path.join(target, "submit.sh"), "w") as f:
                f.write(submit)
        written.append(target)
    return written


def _image_structure(folder) -> Config:
    """The final structure of an image: its CONTCAR, or its POSCAR for the two ends."""
    contcar = os.path.join(folder, "CONTCAR")
    if os.path.exists(contcar) and os.path.getsize(contcar) > 0:
        return Config.read_poscar(contcar)
    return Config.read_poscar(os.path.join(folder, "POSCAR"))


def _state_distance(first: Config, second: Config) -> float:
    """Distance of two states in the space of all atoms."""
    delta = first._minimum_image(second.positions - first.positions) @ first.basis
    return float(np.sqrt(np.sum(delta ** 2)))


def path_results(neb_folder) -> typing.Optional[dict]:
    """What an NEB run found: the entries of a line of barriers.txt, without the jump.

    Energies relative to the first image, the distance along the path through
    the images, the force along the path at the highest image, the distance
    of the two end states and the position of the highest image.  ``None`` if
    an image has no finished energy.
    """
    names = sorted(n for n in os.listdir(neb_folder) if re.fullmatch(r"\d\d", n))
    energies, forces, structures = [], [], []
    for name in names:
        text = _read_outcar(os.path.join(neb_folder, name))
        if text is None or "energy(sigma->0)" not in text:
            return None
        energies.append(_energy(text))
        tangent = re.findall(r"NEB: projections on to tangent \(spring, REAL\)\s+[-\d.]+\s+([-\d.]+)", text)
        forces.append(float(tangent[-1]) if tangent else 0.0)
        structures.append(_image_structure(os.path.join(neb_folder, name)))
    relative = np.array(energies) - energies[0]
    distances = np.concatenate(([0.0], np.cumsum([_state_distance(a, b) for a, b in zip(structures, structures[1:])])))
    top = int(np.argmax(relative))
    result = {"ERGforward": relative[top], "ERGbackward": relative[top] - relative[-1],
              "ERGstartshow": energies[0], "ERGendshow": energies[-1], "ERGstart": relative[0]}
    result.update({f"ERG{k}": relative[k] for k in range(1, len(names) - 1)})
    result.update({"ERGend": relative[-1], "DISTstart": distances[0]})
    result.update({f"DIST{k}": distances[k] for k in range(1, len(names) - 1)})
    result.update({"DISTend": distances[-1], "FORCEsaddle": forces[top],
                   "DIST": _state_distance(structures[0], structures[-1]), "POS": distances[top]})
    return result


def collect(root, destination) -> typing.Tuple[int, typing.List[str]]:
    """Gather the finished NEB runs under ``root`` into a data folder.

    ``root`` holds the ``config<i>`` folders of :func:`prepare_relaxations`
    with their ``NEB_<k>``.  ``destination`` gets ``barriers.txt`` and, for
    every finished run, a folder ``config<n>`` with ``start.cfg``,
    ``end.cfg``, ``CONTCAR_start``, ``CONTCAR_end``, ``POTCAR``, ``KPOINTS``
    and the images.  Returned are the number of runs collected and the runs
    that were left out because they are not finished.
    """
    os.makedirs(destination, exist_ok=True)
    lines, skipped = [], []
    configs = sorted((n for n in os.listdir(root) if re.fullmatch(r"config\d+", n)), key=lambda n: int(n[6:]))
    for config_name in configs:
        folder = os.path.join(root, config_name)
        runs = sorted((n for n in os.listdir(folder) if re.fullmatch(r"NEB_\d+", n)), key=lambda n: int(n[4:]))
        for run in runs:
            neb_folder = os.path.join(folder, run)
            result = path_results(neb_folder)
            if result is None:
                skipped.append(neb_folder)
                continue
            start = Config.read_cfg(os.path.join(folder, "s", "start.cfg"))
            end = Config.read_cfg(os.path.join(folder, "e_" + run[4:], "end.cfg"))
            vacancy, atom = find_jump(start, end)
            target = os.path.join(destination, f"config{len(lines)}")
            os.makedirs(target, exist_ok=True)
            start.write_cfg(os.path.join(target, "start.cfg"))
            end.write_cfg(os.path.join(target, "end.cfg"))
            shutil.copy(os.path.join(neb_folder, "POSCAR0"), os.path.join(target, "CONTCAR_start"))
            shutil.copy(os.path.join(neb_folder, "POSCAR1"), os.path.join(target, "CONTCAR_end"))
            for filename in ("POTCAR", "KPOINTS", "INCAR", "potentials.txt"):
                if os.path.exists(os.path.join(neb_folder, filename)):
                    shutil.copy(os.path.join(neb_folder, filename), os.path.join(target, filename))
            for image in sorted(n for n in os.listdir(neb_folder) if re.fullmatch(r"\d\d", n)):
                os.makedirs(os.path.join(target, image), exist_ok=True)
                for filename in ("OUTCAR", "OUTCAR.gz", "POSCAR", "CONTCAR"):
                    if os.path.exists(os.path.join(neb_folder, image, filename)):
                        shutil.copy(os.path.join(neb_folder, image, filename), os.path.join(target, image, filename))
            lines.append({"VacID": vacancy, "JumpID": atom, **result})
    if lines:
        columns = list(lines[0])
        with open(os.path.join(destination, "barriers.txt"), "w") as f:
            f.write("\t".join(columns) + "\n")
            for line in lines:
                f.write("\t".join(str(line[c]) if c in ("VacID", "JumpID") else repr(float(line[c])) for c in columns) + "\n")
    return len(lines), skipped
