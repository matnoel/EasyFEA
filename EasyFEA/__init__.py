# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import importlib
from typing import TYPE_CHECKING

from .utilities import terminal, paths, Tic, mpi
from .fem import Mesher, ElemType, Mesh, MatrixType
from . import models, simulations, io
from .solvers import SolverType
from .simulations import time_schemes
from .__about__ import __version__

if TYPE_CHECKING:
    from .viz import matplotlib as Matplotlib, pyvista as PyVista

_LAZY_VIEWERS = {"Matplotlib": "matplotlib", "PyVista": "pyvista"}


def __getattr__(name: str):
    """Viewers imported on first access (PEP 562)."""
    if name in _LAZY_VIEWERS:
        return importlib.import_module(f".viz.{_LAZY_VIEWERS[name]}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_LAZY_VIEWERS))
