# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import pytest

from easyfea import ElemType, simulations

from tests.simulations._simus import pulled_bar
from ._meshes import L, H


@pytest.fixture
def bar_simu(make_mesh_2d) -> simulations.Elastic:
    """2D QUAD4 bar, one saved iteration per load."""
    mesh = make_mesh_2d(L=L, H=H, elem_type=ElemType.QUAD4, is_organised=True)
    return pulled_bar(mesh)


@pytest.fixture
def bar_simus(make_mesh_2d, make_mesh_3d) -> list[simulations.Elastic]:
    """`bar_simu` on a QUAD4 rectangle and on a HEXA8 box."""
    rectangle = make_mesh_2d(L=L, H=H, elem_type=ElemType.QUAD4, is_organised=True)
    box = make_mesh_3d(L=L, H=H, elem_type=ElemType.HEXA8, is_organised=True)
    return [pulled_bar(rectangle), pulled_bar(box)]
