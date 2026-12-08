# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Viewers: `matplotlib` and `pyvista`, both implementing `Viewer`.

The viewers import their backend: they are loaded on first access (PEP 562), so `from easyfea import viz` imports neither matplotlib nor pyvista and `viz.matplotlib.plot(...)` needs no extra import.
"""

import importlib
from typing import TYPE_CHECKING

from ._protocols import Viewer

if TYPE_CHECKING:
    from . import matplotlib, pyvista

_LAZY_VIEWERS = ("matplotlib", "pyvista")


def __getattr__(name: str):
    if name in _LAZY_VIEWERS:
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_LAZY_VIEWERS))
