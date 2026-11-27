"""From random alloys to the results of NEB calculations with VASP, in three steps.

1. :func:`write_relaxations` takes cells with one vacancy and jumps of the
   vacancy and writes, for every cell, a folder ``config<i>`` with the start
   state in ``s/`` and the end state of every jump in ``e_<k>/``: the lattice
   state (``start.cfg`` or ``end.cfg``) and POSCAR, INCAR, KPOINTS and POTCAR
   for the relaxation.  The cells are of the three kinds of the papers:
   random solid solutions (:func:`random_cases`), one solute atom next to a
   jump in the pure host (:func:`single_solute_cases`), and ordered
   structures inside the host (:func:`ordered_cluster_cases`).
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
           "random_cases", "neighborhood_cases", "single_solute_cases", "solute_cluster_cases",
           "ordered_cluster_cases", "write_relaxations",
           "prepare_relaxations", "interpolate", "prepare_neb", "path_results", "collect", "BARRIER_COLUMNS"]

#: Settings of the relaxation of a state, as in Phys. Rev. Materials 6, 073601 (2022): plane-wave cutoff 450 eV,
#: Methfessel-Paxton smearing of 0.4 eV, 1e-7 eV for the electronic loop and 1e-6 eV for the ionic loop.
INCAR_RELAX = {
    "NWRITE": 2, "PREC": "Accurate", "ISYM": 2, "NELM": 240, "NELMIN": 4,
    "NSW": 10000, "IBRION": 2, "POTIM": 0.5, "ISIF": 2,
    "ISMEAR": 1, "SIGMA": 0.4,
    "IALGO": 38, "LREAL": "AUTO", "ENCUT": 450.0, "ENAUG": 600.0, "EDIFF": 1e-7, "EDIFFG": 1e-6, "ISPIN": 1,
    "LWAVE": ".FALSE.", "LCHARG": ".FALSE.",
}
#: Settings of a climbing-image NEB run with the VTST tools, as in the same paper: five images, a spring
#: constant of 5 eV/A^2, the quick-min optimizer, 1e-4 eV for the electronic loop and forces below 0.05 eV/A.
#: IMAGES, EFIRST and ELAST are set by prepare_neb.
INCAR_NEB = {
    "NWRITE": 2, "PREC": "Accurate", "ISYM": 2, "NELM": 240, "NELMIN": 4,
    "NSW": 10000, "IBRION": 3, "POTIM": 0, "IOPT": 3, "ISIF": 2,
    "ISMEAR": 1, "SIGMA": 0.4,
    "IALGO": 38, "LREAL": "AUTO", "ENCUT": 450.0, "ENAUG": 600.0, "EDIFF": 1e-4,
    "LCLIMB": ".TRUE.", "ICHAIN": 0, "IMAGES": 5, "SPRING": -5,
    "LWAVE": ".FALSE.", "LCHARG": ".FALSE.",
    "EDIFFG": -0.05,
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


Case = typing.Tuple[Config, typing.Sequence[int]]


def random_cases(host: str, solutes: typing.Dict[str, int], configurations: int = 1, jumps: int = 5,
                 factor: typing.Sequence[int] = (4, 4, 4), lattice_constant: float = 4.046,
                 seed: typing.Optional[int] = None) -> typing.List[Case]:
    """Solid solutions: the solutes and one vacancy on random sites, and ``jumps`` random neighbors of the vacancy."""
    rng = np.random.default_rng(seed)
    cases = []
    for _ in range(configurations):
        start = generate.random_alloy(host, solutes, tuple(factor), lattice_constant, vacancies=1,
                                      seed=int(rng.integers(2 ** 63)))
        cases.append((start, [int(a) for a in rng.permutation(start.neighbors(1)[start.vacancy])[:jumps]]))
    return cases


def single_solute_cases(host: str, elements: typing.Iterable[str], factor: typing.Sequence[int] = (4, 4, 4),
                        lattice_constant: float = 4.046) -> typing.List[Case]:
    """One solute atom next to a jump in the pure host.

    For every element that jumps and every solute, the solute is put on one
    site of every class of sites around the jump (first to third neighbors of
    the vacancy or of the atom; sites that the symmetry of the jump maps onto
    each other form a class).  ``elements`` are the host and the solutes.
    """
    from configtools.pred.features import jump_environment
    environment = jump_environment("mm2")
    base = generate.fcc001(host, tuple(factor), lattice_constant)
    vacancy, atom = 0, int(base.neighbors(1)[0][0])
    base.symbols[vacancy] = VACANCY
    order = environment.order(base, vacancy, atom)
    representatives = [int(order[members[0][0]]) for _, members in environment.classes if members.shape[1] == 1]
    solutes = [e for e in sorted(set(elements)) if e != host]
    cases = []
    for jumping in sorted(set(elements)):
        for solute in solutes:
            for site in representatives:
                start = base.copy()
                start.symbols[atom], start.symbols[site] = jumping, solute
                cases.append((start, [atom]))
    return cases


def neighborhood_cases(host: str, solutes: typing.Dict[str, int], configurations: int = 1, jumps: int = 5,
                       factor: typing.Sequence[int] = (4, 4, 4), lattice_constant: float = 4.046,
                       shells: int = 3, uniform: bool = False,
                       seed: typing.Optional[int] = None) -> typing.List[Case]:
    """Solid solutions with the solutes gathered around the vacancy.

    The solutes go first to random sites of the first ``shells`` neighbor
    shells of the vacancy, in the order of ``solutes``; those that do not fit
    are spread over the rest of the cell.  With ``uniform`` the number of
    atoms of every solute is drawn between 0 and the given number for every
    configuration, so that the surroundings cover the compositions evenly.
    """
    rng = np.random.default_rng(seed)
    cases = []
    for _ in range(configurations):
        start = generate.fcc001(host, tuple(factor), lattice_constant)
        vacancy = 0
        start.symbols[vacancy] = VACANCY
        near = sorted({int(n) for shell in range(1, shells + 1) for n in start.neighbors(shell)[vacancy]})
        far = np.setdiff1d(np.arange(1, len(start)), near)
        labels = [symbol for symbol, number in solutes.items()
                  for _ in range(int(rng.integers(number + 1)) if uniform else number)]
        if len(labels) > len(start) - 1:
            raise ValueError(f"{len(labels)} solute atoms for {len(start) - 1} sites")
        inside = labels[:len(near)]
        start.symbols[rng.permutation(near)[:len(inside)]] = inside
        outside = labels[len(near):]
        start.symbols[rng.permutation(far)[:len(outside)]] = outside
        cases.append((start, [int(a) for a in rng.permutation(start.neighbors(1)[vacancy])[:jumps]]))
    return cases


def solute_cluster_cases(host: str, elements: typing.Iterable[str], size: int = 2, shell: int = 1,
                         factor: typing.Sequence[int] = (4, 4, 4),
                         lattice_constant: float = 4.046) -> typing.List[Case]:
    """A pair (``size`` 2) or a triplet (3) of solute atoms next to a jump in the pure host.

    The solutes sit on the sites around the jump (first to third neighbors of
    the vacancy or of the atom) and are neighbors of each other up to the
    given ``shell``.  Of the arrangements that the symmetry of the jump maps
    onto each other only one is kept.  ``elements`` are the host and the
    solutes; every element jumps and every combination of solutes is made.
    With ``size`` 1 this is ``single_solute_cases``.
    """
    import itertools

    from configtools.pred.features import jump_environment
    environment = jump_environment("mm2")
    base = generate.fcc001(host, tuple(factor), lattice_constant)
    vacancy, atom = 0, int(base.neighbors(1)[0][0])
    base.symbols[vacancy] = VACANCY
    order = environment.order(base, vacancy, atom)
    sites = np.asarray(environment.sites)
    index = {tuple(site): number for number, site in enumerate(sites.tolist())}
    # x and y are in units of a sqrt(2) / 4 and z in a / 2; the jump is along x
    images = [[index[(x, sy * y, sz * z)] for x, y, z in sites.tolist()] for sy in (1, -1) for sz in (1, -1)]
    difference = sites[:, None, :] - sites[None, :, :]
    squared = (difference[..., 0] ** 2 + difference[..., 1] ** 2) / 8 + difference[..., 2] ** 2 / 4
    close = squared < shell / 2 + 1e-6
    solutes = [e for e in sorted(set(elements)) if e != host]
    arrangements = set()
    for chosen in itertools.combinations(range(len(sites)), size):
        if not all(close[a, b] for a, b in itertools.combinations(chosen, 2)):
            continue
        for kinds in itertools.product(solutes, repeat=size):
            arrangements.add(min(tuple(sorted((image[site], kind) for site, kind in zip(chosen, kinds)))
                                 for image in images))
    cases = []
    for jumping in sorted(set(elements)):
        for arrangement in sorted(arrangements):
            start = base.copy()
            start.symbols[atom] = jumping
            for site, kind in arrangement:
                start.symbols[int(order[site])] = kind
            cases.append((start, [atom]))
    return cases


def ordered_cluster_cases(host: str, cluster: Config, jumps: int = 5, factor: typing.Sequence[int] = (4, 4, 4),
                          lattice_constant: float = 4.046, vacancies_per_cluster: int = 1,
                          seed: typing.Optional[int] = None) -> typing.List[Case]:
    """An ordered structure inside the pure host, with the vacancy in it or at its boundary.

    ``cluster`` is a block of an ordered structure with cubic axes, for
    instance ``generate.l12("Mg", "Zn", (2, 2, 2), 4.046)``.  It takes the
    place of the host atoms at the origin of the cell.  The vacancy is put on
    a random site of the block or of its first neighbors.
    """
    rng = np.random.default_rng(seed)
    cases = []
    for _ in range(vacancies_per_cluster):
        start = generate.fcc001(host, tuple(factor), lattice_constant)
        own = start.symbols.copy()
        start.embed(cluster)
        if len(start) != len(own):
            raise ValueError("the cluster does not sit on the sites of the host lattice")
        inside = np.flatnonzero(start.symbols != own)
        region = sorted(set(inside.tolist()) | {int(n) for site in inside for n in start.neighbors(1)[site]})
        vacancy = int(rng.choice(region))
        start.symbols[vacancy] = VACANCY
        cases.append((start, [int(a) for a in rng.permutation(start.neighbors(1)[vacancy])[:jumps]]))
    return cases


def write_relaxations(root, potcar_folder, cases: typing.Iterable[Case],
                      incar_settings: typing.Optional[dict] = None, submit: typing.Optional[str] = None,
                      first_index: int = 0, sigma: float = 0.15, seed: typing.Optional[int] = None) -> typing.List[dict]:
    """Write the relaxations of the start state and of the end states of the given jumps.

    A case is a configuration with one vacancy and the sites of the atoms
    that jump into it.  The folders are ``root/config<i>/s`` and
    ``root/config<i>/e_<k>``; ``root/jumps.txt`` lists the jumps, and the
    list is returned.  ``submit`` is the text of a job script that is put
    into every folder; ``sigma`` is the size of the random displacements of
    the atoms in the POSCAR files (see :func:`perturbed`).
    """
    rng = np.random.default_rng(seed)
    settings = incar(INCAR_RELAX if incar_settings is None else incar_settings)
    found = []
    for index, (start, atoms) in enumerate(cases, start=first_index):
        factor = np.rint(np.linalg.norm(start.basis, axis=1) / 4.05).astype(int)
        mesh = kpoints([max(1, int(n)) for n in factor])
        folder = os.path.join(root, f"config{index}")
        os.makedirs(os.path.join(folder, "s"), exist_ok=True)
        start.write_cfg(os.path.join(folder, "s", "start.cfg"))
        write_inputs(os.path.join(folder, "s"), perturbed(start, rng, sigma), potcar_folder, settings, mesh, submit)
        vacancy = start.vacancy
        for number, atom in enumerate(int(a) for a in atoms):
            if start.shell_of(vacancy, atom) != 1:
                raise ValueError(f"config{index}: site {atom} is not a first neighbor of the vacancy")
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


def prepare_relaxations(root, potcar_folder, host: str, solutes: typing.Dict[str, int],
                        factor: typing.Sequence[int] = (4, 4, 4), lattice_constant: float = 4.046,
                        configurations: int = 1, jumps: int = 5, seed: typing.Optional[int] = None,
                        incar_settings: typing.Optional[dict] = None, submit: typing.Optional[str] = None,
                        first_index: int = 0, sigma: float = 0.15) -> typing.List[dict]:
    """Write the relaxations for jumps of the vacancy in random solid solutions.

    Short for :func:`random_cases` followed by :func:`write_relaxations`.
    """
    cases = random_cases(host, solutes, configurations, jumps, factor, lattice_constant, seed)
    return write_relaxations(root, potcar_folder, cases, incar_settings, submit, first_index, sigma, seed)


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
