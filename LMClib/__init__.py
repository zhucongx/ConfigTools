"""Old name of :mod:`configtools.lattice`.

Kept so that scripts written for it keep working: ``from LMClib.cfg import ...``
and ``from LMClib import *`` give the same objects as ``configtools.lattice``.
New code should import from :mod:`configtools.lattice`.
"""
import warnings

from LMClib import cfg
from LMClib.cfg import *  # noqa: F401,F403

__all__ = ["cfg", *cfg.__all__]

warnings.warn("LMClib is now configtools.lattice; the old name will be removed in a later version",
              DeprecationWarning, stacklevel=2)
