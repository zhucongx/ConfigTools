"""Look through a folder of NEB results before it is turned into a table.

Total energies of DFT calculations can only be fitted together when they were
computed with the same pseudopotentials and settings, and a barrier is only
as good as the path it was read from.  :func:`scan` reads what every
calculation of a folder says about itself, and :func:`report` puts the result
into words:

    from configtools import check

    found = check.scan("data/raw/all_data_neb_AlMgZn")
    print(check.report(found))
    found[found["problems"] != ""]            # the calculations to look at
    check.batches(found)                       # groups with the same settings

A folder holds ``barriers.txt`` and ``config<i>/`` with ``start.cfg``,
``end.cfg``, ``POTCAR`` and the images ``00`` ... ``NN``, each with an
``OUTCAR`` or ``OUTCAR.gz``.
"""
import gzip
import os
import re
import typing
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from configtools import cfg

__all__ = ["scan", "batches", "report", "SETTINGS"]

#: what has to agree between calculations whose energies are fitted together
SETTINGS = ["potentials", "ENCUT", "ISMEAR", "SIGMA", "volume"]

_NUMBER = r"([-+]?\d*\.?\d+(?:[EeDd][-+]?\d+)?)"


def _read(path):
    for name, opener in (("OUTCAR.gz", gzip.open), ("OUTCAR", open)):
        full = os.path.join(path, name)
        if os.path.exists(full):
            with opener(full, "rt", errors="replace") as f:
                return f.read()
    return None


def _potcar(folder):
    """Element -> "title (energy of the atom)" of the POTCAR of a calculation.

    Two releases of a potential can carry the same title; the energy of the
    atom tells them apart.
    """
    path = os.path.join(folder, "POTCAR")
    if not os.path.exists(path):
        return None
    with open(path, "rt", errors="replace") as f:
        text = f.read()
    titles = [" ".join(t.split()) for t in re.findall(r"TITEL\s*=\s*(.*)", text)]
    energies = re.findall(r"EATOM\s*=\s*" + _NUMBER, text)
    if not titles or len(titles) != len(energies):
        return None
    return {title.split()[1].split("_")[0]: f"{' '.join(title.split()[1:])} ({float(energy):.4f})"
            for title, energy in zip(titles, energies)}


def _last(pattern, text, convert=float):
    found = re.findall(pattern, text)
    return convert(found[-1]) if found else None


def _image(path):
    """What one OUTCAR says: program, potentials, settings, last energy and forces."""
    text = _read(path)
    if text is None:
        return None
    head = text[:8000]
    program = re.search(r"vasp\.(\S+)", head)
    titles = list(dict.fromkeys(" ".join(t.split()) for t in re.findall(r"POTCAR:\s+(\S.*)", text)))
    # the energy of the atoms of every potential tells two files with the same title apart
    atom_energies = re.findall(r"EATOM\s*=\s*" + _NUMBER + r"\s*eV", text)
    atom_energies = list(dict.fromkeys(atom_energies))
    total = _last(r"atomic energy\s+EATOM\s*=\s*" + _NUMBER, text)
    potentials = "; ".join(titles)
    if len(atom_energies) == len(titles) and titles:
        potentials = "; ".join(f"{t} ({float(e):.4f})" for t, e in zip(titles, atom_energies))
    elif total is not None:
        potentials += f" [sum {total:.4f}]"
    forces = None
    start = text.rfind("TOTAL-FORCE (eV/Angst)")
    if start >= 0:
        rows = []
        for line in text[start:].split("\n")[2:]:
            parts = line.split()
            if len(parts) != 6:
                break
            rows.append([float(x) for x in parts])
        if rows:
            forces = np.array(rows)
    return {
        "program": ("MedeA " if re.search(r"medea|materialsdesign", head, re.I) else "") + "VASP "
                   + (program.group(1)[:5] if program else "?"),
        "vtst": bool(re.search(r"VTST: version", text)),
        "potentials": potentials,
        "ENCUT": _last(r"ENCUT\s*=\s*" + _NUMBER + r" eV", text),
        "ISMEAR": _last(r"ISMEAR\s*=\s*(-?\d+);", text, int),
        "SIGMA": _last(r"ISMEAR\s*=\s*-?\d+;\s*SIGMA\s*=\s*" + _NUMBER, text),
        "kpoints": _last(r"NKPTS\s*=\s*(\d+)", text, int),
        "volume": _last(r"volume of cell\s*:\s*" + _NUMBER, text),
        "steps": len(re.findall(r"free  energy   TOTEN", text)),
        "energy": _last(r"energy\(sigma->0\)\s*=\s*" + _NUMBER, text),
        "finished": "General timing and accounting" in text,
        "date": (re.search(r"date\s+(\d{4}\.\d\d\.\d\d)", head) or [None, None])[1],
        "forces": forces,
    }


def _perpendicular_force(images, energies, k, edge):
    """Largest force on an atom of image k at right angles to the path (improved tangent)."""
    def minimum_image(v):
        return v - edge * np.round(v / edge)
    ahead = minimum_image(images[k + 1][:, :3] - images[k][:, :3])
    behind = minimum_image(images[k][:, :3] - images[k - 1][:, :3])
    if energies[k + 1] > energies[k] > energies[k - 1]:
        tangent = ahead
    elif energies[k + 1] < energies[k] < energies[k - 1]:
        tangent = behind
    else:
        high = max(abs(energies[k + 1] - energies[k]), abs(energies[k - 1] - energies[k]))
        low = min(abs(energies[k + 1] - energies[k]), abs(energies[k - 1] - energies[k]))
        tangent = ahead * high + behind * low if energies[k + 1] > energies[k - 1] else ahead * low + behind * high
    tangent = tangent / np.linalg.norm(tangent)
    force = images[k][:, 3:]
    return float(np.linalg.norm(force - (force * tangent).sum() * tangent, axis=1).max())


def _one(arguments):
    path, index, line, force_limit = arguments
    folder = os.path.join(path, f"config{index}")
    row = {"index": index}
    problems = []
    names = sorted(n for n in os.listdir(folder) if re.fullmatch(r"\d\d", n)) if os.path.isdir(folder) else []
    images = [_image(os.path.join(folder, n)) for n in names]
    if not names or any(image is None for image in images):
        row["problems"] = "no OUTCAR in " + (", ".join(n for n, i in zip(names, images) if i is None) or "any image")
        return row
    first = images[0]
    for key in ("program", "date", "kpoints") + tuple(SETTINGS):
        row[key] = first[key]
    row["images"] = len(images)
    potcar = _potcar(folder)
    if potcar is not None:
        row["potentials"] = "; ".join(f"{element}: {version}" for element, version in sorted(potcar.items()))
    row["path search"] = ("VTST" if any(i["vtst"] for i in images[1:-1])
                          else "single points" if all(i["steps"] <= 1 for i in images[1:-1]) else "VASP")
    row["program of the images"] = images[len(images) // 2]["program"]

    # 1. one set of potentials and settings for all images
    for key in SETTINGS:
        values = {str(image[key]) for image in images}
        if len(values) > 1:
            problems.append(f"{key} differs between the images")
    # 2. every run came to its end
    unfinished = [n for n, image in zip(names, images) if not image["finished"]]
    if unfinished:
        problems.append("run cut off in " + ", ".join(unfinished))
    # 3. barriers.txt holds the energies of these runs
    energies = [image["energy"] for image in images]
    if line is not None and None not in energies:
        listed = np.array([line["ERGstart"]] + [line[f"ERG{k}"] for k in range(1, len(images) - 1)]
                          + [line["ERGend"]], dtype=float) + float(line["ERGstartshow"])
        row["energy difference to barriers.txt"] = float(np.abs(listed - np.array(energies)).max())
        if row["energy difference to barriers.txt"] > 1e-3:
            problems.append("barriers.txt does not hold the energies of the OUTCARs")
    # 4. the path is relaxed
    if all(image["forces"] is not None for image in images) and None not in energies \
            and len({len(image["forces"]) for image in images}) == 1 and first["volume"]:
        edge = first["volume"] ** (1 / 3)
        table = [image["forces"] for image in images]
        row["force at the ends"] = float(max(np.linalg.norm(table[k][:, 3:], axis=1).max() for k in (0, -1)))
        row["force across the path"] = max(_perpendicular_force(table, energies, k, edge)
                                           for k in range(1, len(images) - 1))
        top = int(np.argmax(energies[1:-1])) + 1
        row["force on the highest image"] = float(np.linalg.norm(table[top][:, 3:], axis=1).max())
        if max(row["force across the path"], row["force on the highest image"]) > force_limit:
            problems.append(f"forces above {force_limit} eV/A on the path")
    # 5. the lattice states are those that were computed
    try:
        start = cfg.read_config(os.path.join(folder, "start.cfg"), False)
        counts = {e: len(ids) for e, ids in start.get_element_list_map().items() if e != "X"}
        row["composition"] = " ".join(f"{e}{n}" for e, n in counts.items())
        relaxed = cfg.read_poscar(os.path.join(folder, "CONTCAR_start"), False)
        relaxed_counts = {e: len(ids) for e, ids in relaxed.get_element_list_map().items()}
        if relaxed_counts != counts:
            problems.append("start.cfg and CONTCAR_start hold different atoms")
        else:
            # every relaxed atom must lie near a site of start.cfg that holds its element
            sites = {e: np.array([start.atom_list[i].fractional_position for i in ids])
                     for e, ids in start.get_element_list_map().items() if e != "X"}
            off = 0
            for atom in relaxed.atom_list:
                delta = sites[atom.elem_type] - atom.fractional_position
                delta -= np.round(delta)
                if np.linalg.norm(delta @ start.basis, axis=1).min() > 1.0:
                    off += 1
            row["atoms off their site"] = off
            if off:
                problems.append(f"{off} atoms of CONTCAR_start are not on their site of start.cfg")
    except (OSError, ValueError, IndexError, KeyError):
        problems.append("start.cfg or CONTCAR_start cannot be read")
    row["problems"] = "; ".join(problems)
    return row


def scan(path, indices: typing.Optional[typing.Iterable[int]] = None, jobs: int = 1,
         force_limit: float = 0.3) -> pd.DataFrame:
    """Read every calculation of a folder of NEB results; one row per calculation.

    The row holds the program, the date, the potentials (with the energy of
    their atoms, which tells apart two files of the same name) and the
    settings of :data:`SETTINGS`, how the path was searched, the forces that
    are left, the composition, and in ``problems`` what is wrong: settings
    that differ between the images of one calculation, runs that were cut off,
    energies in ``barriers.txt`` that are not those of the OUTCARs, forces
    above ``force_limit`` (eV/A) on the path, and relaxed structures that do
    not belong to the lattice state.  ``jobs`` processes read in parallel.
    """
    barriers = None
    if os.path.exists(os.path.join(path, "barriers.txt")):
        barriers = pd.read_csv(os.path.join(path, "barriers.txt"), sep="\t")
    if indices is None:
        if barriers is not None:
            indices = range(len(barriers))
        else:
            indices = sorted(int(n[6:]) for n in os.listdir(path) if re.fullmatch(r"config\d+", n))
    tasks = [(str(path), i, None if barriers is None or i >= len(barriers) else barriers.loc[i].to_dict(), force_limit)
             for i in indices]
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as pool:
            rows = list(pool.map(_one, tasks, chunksize=8))
    else:
        rows = [_one(task) for task in tasks]
    return pd.DataFrame(rows).set_index("index").fillna({"problems": ""})


def _versions(found):
    """Element -> version of its potential -> numbers of the calculations that use it."""
    versions = {}
    for index, text in found["potentials"].dropna().items():
        for item in text.split("; "):
            if ": " in item:
                element, version = item.split(": ", 1)
                versions.setdefault(element, {}).setdefault(version, []).append(index)
    return versions


def _ranges(numbers):
    """ "0-1509, 1750-2026" for a list of configuration numbers."""
    numbers = sorted(numbers)
    parts, first, last = [], numbers[0], numbers[0]
    for n in numbers[1:]:
        if n != last + 1:
            parts.append((first, last))
            first = n
        last = n
    parts.append((first, last))
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in parts)


def batches(found: pd.DataFrame) -> pd.DataFrame:
    """Groups of calculations with the same settings and potentials.

    Two calculations are in one group when the settings of :data:`SETTINGS`
    agree and no element has another potential in one than in the other.
    Energies of different groups do not share a zero and must not be fitted
    together as they are.
    """
    versions = _versions(found)
    ambiguous = sorted(element for element, v in versions.items() if len(v) > 1)

    def release(text):
        """The potentials of the elements that occur in more than one version; they define the release."""
        items = dict(item.split(": ", 1) for item in str(text).split("; ") if ": " in item)
        return tuple(items.get(element) for element in ambiguous)

    keys = [k for k in SETTINGS if k != "potentials"]
    usable = found.dropna(subset=keys)
    groups = []
    for key, part in usable.groupby(keys, sort=False):
        # inside equal settings, merge the calculations whose potentials do not contradict each other
        merged = []
        for index, text in part["potentials"].items():
            r = release(text)
            for group in merged:
                if all(a is None or b is None or a == b for a, b in zip(group["release"], r)):
                    group["release"] = tuple(a or b for a, b in zip(group["release"], r))
                    group["members"].append(index)
                    break
            else:
                merged.append({"release": r, "members": [index]})
        for group in merged:
            members = found.loc[group["members"]]
            groups.append({**dict(zip(keys, key)),
                           "potentials": "; ".join(f"{e}: {v}" for e, v in zip(ambiguous, group["release"]) if v)
                                         or "the same for all",
                           "program": ", ".join(sorted(set(members["program"].dropna()))),
                           "calculations": len(members), "configurations": _ranges(members.index),
                           "dates": f"{members['date'].min()} to {members['date'].max()}"})
    return pd.DataFrame(groups)


def report(found: pd.DataFrame) -> str:
    """A summary in words of what :func:`scan` found."""
    lines = [f"{len(found)} calculations"]
    groups = batches(found)
    if len(groups) <= 1:
        lines.append("all with the same potentials and settings")
    else:
        lines.append(f"{len(groups)} groups with different potentials or settings; "
                     "their total energies have no common zero:")
        for _, g in groups.iterrows():
            lines.append(f"  config {g['configurations']} ({g['calculations']} calculations, {g['dates']}): "
                         f"{g['program']}, SIGMA {g['SIGMA']}, ENCUT {g['ENCUT']}, "
                         f"volume {g['volume']}; {g['potentials']}")
    for element, variants in _versions(found).items():
        if len(variants) > 1:
            lines.append(f"{element} has {len(variants)} potentials: "
                         + "; ".join(f"{version} in {len(numbers)} calculations" for version, numbers in variants.items()))
    bad = found[found["problems"] != ""]
    lines.append(f"{len(bad)} calculations with problems" + (":" if len(bad) else ""))
    kinds = {}
    for index, problems in bad["problems"].items():
        for problem in problems.split("; "):
            kind = re.sub(r" in [\d, ]+$", "", re.sub(r"^\d+ atoms", "atoms", problem))
            kinds.setdefault(kind, []).append(index)
    for kind, numbers in sorted(kinds.items(), key=lambda item: -len(item[1])):
        lines.append(f"  {len(numbers)} x {kind}: config {_ranges(numbers)}")
    return "\n".join(lines)
