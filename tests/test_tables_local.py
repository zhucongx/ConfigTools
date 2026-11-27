"""The tables of data/processed against the NEB results they are made from.

The NEB results are not part of the public repository, so these tests only run
where they are present.  Point CONFIGTOOLS_DATA at the folder that holds raw/
and processed/:

    CONFIGTOOLS_DATA=/path/to/ConfigTools/data pytest tests/test_tables_local.py

Six configurations of every folder are rebuilt; CONFIGTOOLS_DATA_SAMPLE sets
another number, and "all" rebuilds everything, which takes hours.

Every column has to come out exactly as it is stored, with one exception: the
column "distance" is the length of a vector, and NumPy rounds its last digit
differently from one version or machine to the next, so a table built some
years ago may differ there by one unit in the last place.
"""
import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from configtools import ansys

ROOT = os.environ.get("CONFIGTOOLS_DATA")
pytestmark = pytest.mark.skipif(not ROOT, reason="set CONFIGTOOLS_DATA to the folder with raw/ and processed/")


def tables():
    script = Path(__file__).resolve().parents[1] / "scripts" / "build_database.py"
    spec = importlib.util.spec_from_file_location("build_database", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TABLES


#: columns that may differ in the last digit, see above
ROUNDED = {"distance"}


def same(a, b):
    if isinstance(a, (list, tuple, np.ndarray)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


@pytest.mark.parametrize("elements, folder, name", tables(), ids=[name for _, _, name in tables()])
def test_rows_of_a_table_are_reproduced(elements, folder, name):
    raw = Path(ROOT) / "raw" / folder
    stored = Path(ROOT) / "processed" / name
    if not (raw / "barriers.txt").exists() or not stored.exists():
        pytest.skip(f"{folder} or {name} is not there")
    table = pd.read_pickle(stored, compression="gzip")
    number = sum(1 for _ in open(raw / "barriers.txt")) - 1
    sample = os.environ.get("CONFIGTOOLS_DATA_SAMPLE", "6")
    if sample == "all":
        indices = list(range(number))
    else:
        indices = sorted({int(i) for i in np.linspace(0, number - 1, int(sample))})
    rebuilt = ansys.build_table(set(elements), str(raw), indices)
    compared = 0
    for index in indices:
        new = rebuilt[rebuilt["index"] == index]
        old = table[table["index"] == index]
        assert len(new) == len(old), f"config{index}: {len(new)} rows now, {len(old)} in the table"
        for (_, new_row), (_, old_row) in zip(new.iterrows(), old.iterrows()):
            for column in table.columns:
                if column in ROUNDED:
                    assert abs(new_row[column] - old_row[column]) <= 4 * np.spacing(abs(old_row[column])), \
                        f"config{index}, column {column}"
                else:
                    assert same(new_row[column], old_row[column]), f"config{index}, column {column}"
            compared += 1
    assert compared > 0
