"""Compare two ways of fitting on structures that neither fit has seen.

    python examples/compare_fits.py data/processed/AlMgZn_compiled.pkl

Every row is predicted by coefficients that were fitted without the structure
it belongs to, once with all rows and once with the jumps limited to path
lengths between 2 and 6 Angstrom.
"""
import sys

from configtools import fit, table

rows = table.read(sys.argv[1] if len(sys.argv) > 1 else "data/processed/AlMgZn_compiled.pkl")
for name, options in (("all rows", {}), ("path length 2 to 6 A", {"path_length_range": (2, 6)})):
    held_out = fit.cross_validate(rows, **options)
    print(name)
    print(fit.errors_by(held_out, "migration_atom").round(4).to_string(), "\n")
