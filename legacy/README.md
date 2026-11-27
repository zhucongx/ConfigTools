# Legacy code

Code that is kept for reference. It is not part of the installed package, it is
not maintained, and most of it no longer runs with the present package.

| Folder or file | What it was |
|---|---|
| `gnn/` | Experiments with graph neural networks for the barrier of a vacancy jump. They need PyTorch Geometric and a module that no longer exists. |
| `kmc/`, `kmc_test/` | A kinetic Monte Carlo prototype in Python with a bond-counting model, and an example for it. Kinetic Monte Carlo runs are done with [LatticeMonteCarlo](https://github.com/zhucongx/LatticeMonteCarlo). |
| `deprecated/ground_case.py` | An earlier version of the symmetry-adapted encoding of the surroundings of a jump. |
| `cluster_expansion_periodic.py` | Cluster functions of a whole periodic cell. The table of the triplets was never finished, so the encoder stops with an error. |
| `old_tests/` | Unit tests for a module that has since been replaced. The present tests are in [`tests/`](../tests). |
| `layer.cfg` | A sample configuration. |
