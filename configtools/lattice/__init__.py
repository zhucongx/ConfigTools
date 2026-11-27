"""Whole lattices as arrays: generators of fcc, bcc and ordered structures.

A :class:`Config` of this subpackage holds the cell, the positions of all
sites as one matrix and the element of every site.  It is made for building
large cells, for putting one structure into another and for the exchange with
ASE.  The encoders in :mod:`configtools.ansys` work with the other
representation, :class:`configtools.cfg.Config`, which keeps a list of atoms
with their neighbors.
"""
from configtools.lattice.config import EPSILON, Config
from configtools.lattice.element import Element
from configtools.lattice.generate import (
    generate_b2,
    generate_bcc001,
    generate_bcc111,
    generate_fcc001,
    generate_fcc111,
    generate_l10,
    generate_l10star,
    generate_l11,
    generate_l12,
    generate_l12star,
    generate_l21,
    generate_l22,
    generate_z1,
    integrate_fcc111_from_fcc001,
    integrate_small_small_to_large,
)

__all__ = [
    "EPSILON",
    "Config",
    "Element",
    "generate_b2",
    "generate_bcc001",
    "generate_bcc111",
    "generate_fcc001",
    "generate_fcc111",
    "generate_l10",
    "generate_l10star",
    "generate_l11",
    "generate_l12",
    "generate_l12star",
    "generate_l21",
    "generate_l22",
    "generate_z1",
    "integrate_fcc111_from_fcc001",
    "integrate_small_small_to_large",
]
