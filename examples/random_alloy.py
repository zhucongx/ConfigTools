"""Write a random solid solution as a CFG file that LatticeMonteCarlo can read.

    python examples/random_alloy.py

The cell is fcc with its axes along [100], [010] and [001].  The atoms of the
solutes are placed on random sites; the seed makes the result repeatable.
ASE writes the file, so this example needs ASE (pip install ase).
"""
import ase.io
import numpy as np

from configtools.lattice import Config, Element, generate_fcc001

LATTICE_CONSTANT = 4.046  # Angstrom
FACTOR = (20, 20, 20)  # unit cells along x, y and z: 32000 sites
SOLUTES = {"Mg": 800, "Zn": 800}  # atoms of every solute; the other sites hold Al

config = generate_fcc001(Element.Al, FACTOR, LATTICE_CONSTANT)
num_sites = config.get_num_atoms()
symbols = [symbol for symbol, number in SOLUTES.items() for _ in range(number)]
symbols += ["Al"] * (num_sites - len(symbols))
np.random.default_rng(seed=1).shuffle(symbols)

atoms = Config.to_ase(config)
atoms.set_chemical_symbols(symbols)
ase.io.write("random_alloy.cfg", atoms, format="cfg")
print(f"random_alloy.cfg: {num_sites} sites,",
      ", ".join(f"{number} {symbol}" for symbol, number in SOLUTES.items()))
