"""Write a random solid solution as a CFG file that LatticeMonteCarlo can read.

    python examples/random_alloy.py
"""
from configtools import generate

alloy = generate.random_alloy("Al", {"Mg": 800, "Zn": 800}, (20, 20, 20), 4.046, vacancies=1, seed=1)
alloy.write("random_alloy.cfg")
print("random_alloy.cfg:", alloy)
