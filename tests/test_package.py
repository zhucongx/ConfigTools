"""The package as a whole: what it offers under which names."""
import importlib
import re
import subprocess
import sys
import warnings

import configtools


def test_version():
    assert re.fullmatch(r"\d+\.\d+\.\d+", configtools.__version__)


def test_subpackages():
    for name in ("cfg", "ansys", "lattice", "vasp", "fit", "model", "check"):
        assert importlib.import_module(f"configtools.{name}") is getattr(configtools, name)
    namespace = {}
    exec("from configtools import *", namespace)
    assert {"cfg", "ansys", "lattice", "vasp"} <= set(namespace)


def test_import_does_not_need_ase():
    code = "import sys, configtools; sys.exit('ase' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_old_name_of_the_lattice_subpackage():
    for name in [name for name in sys.modules if name.split(".")[0] == "LMClib"]:
        del sys.modules[name]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        import LMClib.cfg
    assert any(issubclass(warning.category, DeprecationWarning) for warning in caught)
    assert LMClib.cfg.Config is configtools.lattice.Config
    assert LMClib.cfg.Element is configtools.lattice.Element
    assert LMClib.cfg.generate_fcc111 is configtools.lattice.generate_fcc111
    namespace = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exec("from LMClib import *", namespace)
    assert namespace["cfg"] is LMClib.cfg
    assert namespace["integrate_fcc111_from_fcc001"] is configtools.lattice.integrate_fcc111_from_fcc001
