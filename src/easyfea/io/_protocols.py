# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""What a format module can do; mypy checks the claims at the bottom."""

from __future__ import annotations
from typing import TYPE_CHECKING, Protocol, Sequence

if TYPE_CHECKING:
    from ..fem._mesh import Mesh
    from ..simulations._simu import _Simu


class MeshSaver(Protocol):
    def save_mesh(
        self, mesh: Mesh, folder: str, name: str, *, use_binary: bool | None = None
    ) -> str | None:
        """Writes the mesh, `use_binary=None` meaning the format's default; returns the path."""
        ...


class MeshLoader(Protocol):
    def load_mesh(self, path: str) -> Mesh:
        """Reads a mesh file."""
        ...


class SimuSaver(Protocol):
    def save_simu(
        self,
        simu: _Simu,
        folder: str,
        num_samples: int = ...,
        *,
        results: Sequence[str] = (),
    ) -> str | None:
        """Writes the saved iterations (at most `num_samples`); returns what was written."""
        ...


if TYPE_CHECKING:
    # here, outside the io import cycle, where mypy knows the decorated functions
    from . import gmsh, medit, ensight, paraview, vizir, usd, gltf

    _gmsh_saver: MeshSaver = gmsh
    _medit_saver: MeshSaver = medit
    _ensight_saver: MeshSaver = ensight
    _usd_saver: MeshSaver = usd
    _gltf_saver: MeshSaver = gltf

    _gmsh_loader: MeshLoader = gmsh
    _medit_loader: MeshLoader = medit
    _ensight_loader: MeshLoader = ensight

    _gmsh_simu: SimuSaver = gmsh
    _paraview_simu: SimuSaver = paraview
    _vizir_simu: SimuSaver = vizir
    _usd_simu: SimuSaver = usd
    _gltf_simu: SimuSaver = gltf
