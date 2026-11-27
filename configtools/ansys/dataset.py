import copy
import os
import typing
import numpy as np
import pandas as pd
import configtools.cfg as cfg
import configtools.ansys.cluster_expansion_symmetry_mm2 as ces2
import configtools.ansys.cluster_expansion_symmetry_mmm as cesm
import configtools.ansys.cluster_expansion as ce
import configtools.ansys.bond_counting as bc
from tqdm import tqdm


COLUMNS = ["index", "migration_atom", "migration_system", "migration_barriers", "energy_difference",
           "e0", "energy_start", "energy_end",
           "distance", "high_dim_distance", "min_erg_distance", "saddle_force",
           "one_hot_encode_forward_mmm", "one_hot_encode_backward_mmm",
           "one_hot_encode_forward_mm2", "one_hot_encode_backward_mm2",
           "bond_change_encode_forward", "bond_change_encode_backward",
           "cluster_expansion_start", "cluster_expansion_end",
           "cluster_expansion_forward", "cluster_expansion_backward",
           "distance_list", "energy_list"]


def _build_part(arguments):
    element_set, path, indices = arguments
    return build_table(element_set, path, indices, progress=False)


def build_table(element_set: typing.Set[str], path,
                indices: typing.Optional[typing.Iterable[int]] = None,
                jobs: int = 1, progress: bool = True) -> pd.DataFrame:
    """Turn a folder of NEB results into a table of features and DFT results.

    ``path`` holds ``barriers.txt`` and one folder ``config<i>`` for every line
    of it, with ``start.cfg``, ``end.cfg``, ``CONTCAR_start`` and
    ``CONTCAR_end``.  Every configuration gives two rows, one for the jump and
    one for the jump back.  A configuration with an element that is not in
    ``element_set`` is left out.  ``indices`` restricts the table to some of the
    configurations; the cluster mappings are always taken from ``config0``.
    With ``jobs`` larger than one that many processes share the work; the
    table is the same.  (A script that uses this has to guard its entry point
    with ``if __name__ == "__main__":``.)
    """
    if jobs > 1:
        from concurrent.futures import ProcessPoolExecutor
        if indices is None:
            indices = range(len(pd.read_csv(os.path.join(path, "barriers.txt"), sep='\t')))
        indices = list(indices)
        size = max(1, min(16, len(indices) // (4 * jobs) + 1))
        chunks = [indices[i:i + size] for i in range(0, len(indices), size)]
        with ProcessPoolExecutor(jobs) as pool:
            parts = list(tqdm(pool.map(_build_part, [(element_set, path, chunk) for chunk in chunks]),
                              total=len(chunks), desc="Loading configs ...", disable=not progress))
        return pd.concat(parts, ignore_index=True)
    reference_config = cfg.read_config(os.path.join(path, "config0", "start.cfg"))
    cluster_mapping_symmetry_mmm = cesm.get_average_cluster_parameters_mapping_symmetry(reference_config)
    cluster_mapping_symmetry_mm2 = ces2.get_average_cluster_parameters_mapping_symmetry(reference_config)
    df_barriers = pd.read_csv(os.path.join(path, "barriers.txt"), sep='\t')
    ct = 0

    data = dict()
    if indices is None:
        indices = range(len(df_barriers))
    for i in tqdm(indices, desc="Loading configs ...", disable=not progress):
        dir_path = os.path.join(path, "config" + str(i))

        poscar_s = cfg.read_poscar(os.path.join(dir_path, "CONTCAR_end"), False)
        elements = poscar_s.get_element_list_map().keys()
        if not all(elem in element_set for elem in elements):
            continue
        poscar_e = cfg.read_poscar(os.path.join(dir_path, "CONTCAR_start"), False)
        vac_id = cfg.find_jump_id_from_poscar(poscar_s, poscar_e)
        distance = cfg.get_distance_of_atom_between(poscar_e, poscar_s, vac_id)

        config_start = cfg.read_config(os.path.join(dir_path, "start.cfg"))
        config_end = cfg.read_config(os.path.join(dir_path, "end.cfg"))

        jump_pair = (df_barriers.at[i, 'VacID'], df_barriers.at[i, 'JumpID'])
        jump_pair2 = cfg.find_jump_pair_from_cfg(config_start, config_end)
        assert jump_pair == jump_pair2
        migration_atom = config_start.atom_list[jump_pair[1]].elem_type
        migration_system = cfg.get_config_system(config_start)
        barriers = (df_barriers.at[i, 'ERGforward'], df_barriers.at[i, 'ERGbackward'])
        ground_energies = (df_barriers.at[i, 'ERGstartshow'], df_barriers.at[i, 'ERGendshow'])
        force = df_barriers.at[i, 'FORCEsaddle']
        high_dimensional_distance = df_barriers.at[i, 'DIST']
        distance_list = np.array([df_barriers.at[i, 'DISTstart'], df_barriers.at[i, 'DIST1'],
                                  df_barriers.at[i, 'DIST2'], df_barriers.at[i, 'DIST3'],
                                  df_barriers.at[i, 'DIST4'], df_barriers.at[i, 'DIST5'],
                                  df_barriers.at[i, 'DISTend']])
        distance_end = float(distance_list[-1])
        distance_list_back = distance_end - distance_list
        distance_list_back = distance_list_back[::-1]

        energy_list = np.array([df_barriers.at[i, 'ERGstart'], df_barriers.at[i, 'ERG1'],
                                df_barriers.at[i, 'ERG2'], df_barriers.at[i, 'ERG3'],
                                df_barriers.at[i, 'ERG4'], df_barriers.at[i, 'ERG5'],
                                df_barriers.at[i, 'ERGend']])
        energy_end = float(energy_list[-1])
        energy_list_back = energy_list - energy_end
        energy_list_back = energy_list_back[::-1]

        one_hot_encodes_forward_mmm = cesm.get_one_hot_encoding_list_forward_and_backward_from_mapping(
            config_start, jump_pair, element_set, cluster_mapping_symmetry_mmm)
        one_hot_encodes_backward_mmm = cesm.get_one_hot_encoding_list_forward_and_backward_from_mapping(
            config_end, jump_pair, element_set, cluster_mapping_symmetry_mmm)
        one_hot_encodes_forward_mm2 = ces2.get_one_hot_encoding_list_forward_and_backward_from_mapping(
            config_start, jump_pair, element_set, cluster_mapping_symmetry_mm2)
        one_hot_encodes_backward_mm2 = ces2.get_one_hot_encoding_list_forward_and_backward_from_mapping(
            config_end, jump_pair, element_set, cluster_mapping_symmetry_mm2)

        bond_counting_ground_encode_start = bc.get_encode_of_config(config_start, element_set)
        bond_counting_ground_encode_end = bc.get_encode_of_config(config_end, element_set)
        bond_change_forward = []
        bond_change_backward = []
        for x, y in zip(bond_counting_ground_encode_start, bond_counting_ground_encode_end):
            bond_change_forward.append(y - x)
            bond_change_backward.append(x - y)

        cluster_expansion_start, cluster_expansion_end, \
        cluster_expansion_forward, cluster_expansion_backward, \
            = ce.get_encodes(config_start, config_end, jump_pair, element_set)

        data[ct] = [i, migration_atom, migration_system, barriers[0], barriers[0] - barriers[1],
                    0.5 * (barriers[0] + barriers[1]), ground_energies[0], ground_energies[1],
                    distance, high_dimensional_distance, distance_list[-1], force,
                    one_hot_encodes_forward_mmm[0], one_hot_encodes_backward_mmm[0],
                    one_hot_encodes_forward_mm2[0], one_hot_encodes_backward_mm2[0],
                    # bond_counting_ground_encode_start, bond_counting_ground_encode_end,
                    bond_change_forward, bond_change_backward,
                    cluster_expansion_start, cluster_expansion_end,
                    cluster_expansion_forward, cluster_expansion_backward,
                    # cluster_expansion_transition,
                    distance_list, energy_list]
        ct += 1
        data[ct] = [i, migration_atom, migration_system, barriers[1], barriers[1] - barriers[0],
                    0.5 * (barriers[0] + barriers[1]), ground_energies[1], ground_energies[0],
                    distance, high_dimensional_distance, distance_list_back[-1], force,
                    one_hot_encodes_backward_mmm[0], one_hot_encodes_forward_mmm[0],
                    one_hot_encodes_backward_mm2[0], one_hot_encodes_forward_mm2[0],
                    # bond_counting_ground_encode_end, bond_counting_ground_encode_start,
                    bond_change_backward, bond_change_forward,
                    cluster_expansion_end, cluster_expansion_start,
                    cluster_expansion_backward, cluster_expansion_forward,
                    # cluster_expansion_transition,
                    distance_list_back, energy_list_back]
        ct += 1

    return pd.DataFrame.from_dict(data, orient="index", columns=COLUMNS)


def build_pd_file(element_set: typing.Set[str], path, out_put_destination, jobs: int = 1):
    """Build the table of a folder of NEB results and write it as a gzipped pickle."""
    df = build_table(element_set, path, jobs=jobs)
    print("done!!!!!")
    df.to_pickle(out_put_destination, compression='gzip')
