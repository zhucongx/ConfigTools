"""Fit the coefficients of the energy and barrier model to a table.

    python examples/fit_coefficients.py data/processed/AlMgZn_compiled.pkl

The table is one that scripts/build_database.py has built.  The result is the
JSON file that LatticeMonteCarlo reads as json_coefficients_filename.
"""
import sys

import pandas as pd

from configtools import fit

table_file = sys.argv[1] if len(sys.argv) > 1 else "data/processed/AlMgZn_compiled.pkl"
output_file = sys.argv[2] if len(sys.argv) > 2 else "quartic_coefficients.json"

table = pd.read_pickle(table_file, compression="gzip")
result = fit.fit_coefficients(table)
print(result.summary())
fit.write_coefficients(result.coefficients, output_file)
print("written:", output_file)
