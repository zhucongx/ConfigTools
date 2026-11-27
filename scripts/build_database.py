"""Build the tables of features and DFT results.

    python scripts/build_database.py

Every entry of TABLES turns one folder of NEB results under data/raw into one
table under data/processed; docs/tables.md describes both.  Comment out the
entries that are not needed.  The paths do not depend on the folder the script
is started from.
"""
from pathlib import Path

from configtools import ansys

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

#: processes that work at the same time
JOBS = 6

#: elements of the table, folder with the NEB results, file name of the table
TABLES = [
    ({"Al", "Mg", "Zn"}, "all_data_neb_AlMgZn", "AlMgZn_compiled.pkl"),
    ({"Al", "Cu", "Mg", "Zn"}, "all_data_neb_AlCuMgZn", "AlCuMgZn_compiled.pkl"),
    ({"Al", "Cu", "Mg", "Zn"}, "all_data_neb_AlMgZn", "AlMgZn_Cu_compiled.pkl"),
    ({"Al", "Mg", "Sn", "Zn"}, "all_data_neb_AlMgSnZn", "AlMgSnZn_compiled.pkl"),
    ({"Al", "Mg", "Sn", "Zn"}, "all_data_neb_AlMgZn", "AlMgZn_Sn_compiled.pkl"),
]

if __name__ == "__main__":
    for elements, folder, name in TABLES:
        print(f"{folder} -> {name}")
        ansys.build_pd_file(elements, str(RAW / folder), str(PROCESSED / name), jobs=JOBS)
