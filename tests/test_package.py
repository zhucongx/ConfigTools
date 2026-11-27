"""The package as a whole."""
import importlib
import re
import subprocess
import sys

import configtools


def test_version_and_contents():
    assert re.fullmatch(r"\d+\.\d+\.\d+", configtools.__version__)
    for name in ("check", "fit", "generate", "neb", "pred", "table", "vasp"):
        assert importlib.import_module(f"configtools.{name}") is getattr(configtools, name)
    assert configtools.Config is importlib.import_module("configtools.config").Config


def test_import_does_not_need_ase():
    code = "import sys, configtools; sys.exit('ase' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
