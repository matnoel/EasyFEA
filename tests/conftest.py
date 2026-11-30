# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import functools
import os
from pathlib import Path
from typing import Callable

import pytest

from EasyFEA import ElemType, Mesh
from EasyFEA.Utilities import MPI_SIZE, Bcast
from EasyFEA.Geoms import Domain, Points, Line
from EasyFEA.Utilities._mpi import MPI_COMM

# no figure window: matplotlib and pyvista read these on first use
os.environ["MPLBACKEND"] = "Agg"
os.environ["PYVISTA_OFF_SCREEN"] = "true"

# not a test file, yet it holds assertions
pytest.register_assert_rewrite("Simulations._ranks")


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """`mpi` tests run only under `mpirun` (`make test-mpi`)."""
    if MPI_SIZE > 1:
        return
    skip = pytest.mark.skip(reason="needs make test-mpi")
    for item in items:
        if "mpi" in item.keywords:
            item.add_marker(skip)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call):
    """Under `mpirun`, a failure on one rank aborts every rank: the others would wait for it in a collective forever."""
    outcome = yield
    report = outcome.get_result()
    if MPI_SIZE > 1 and report.failed:
        # pytest's global capture would swallow the report, and Abort never flushes it
        item.config.pluginmanager.getplugin("capturemanager").suspend_global_capture()
        print(f"\n{report.nodeid} FAILED\n{report.longreprtext}", flush=True)
        MPI_COMM.Abort(1)


@pytest.fixture
def petsc() -> None:
    pytest.importorskip("petsc4py")


@pytest.fixture(name="folder")
def _shared_folder(petsc: None, tmp_path: Path) -> str:
    """Rank 0's `tmp_path`, on every rank."""
    return Bcast(str(tmp_path), MPI_COMM)


L = 2
H = 1
B = 1

MakeMesh2D = Callable[..., Mesh]
MakeMesh3D = Callable[..., Mesh]


def _make_mesh_2D(
    L: float = L,
    H: float = H,
    elemType: ElemType = ElemType.TRI3,
    meshSize: float | None = None,
    isOrganised: bool = False,
) -> Mesh:
    meshSize = meshSize or H / 3
    contour = Points([(0, 0), (L, 0), (L, H), (0, H)], meshSize)
    return contour.Mesh_2D([], elemType, isOrganised=isOrganised)


def _make_mesh_3D(
    L: float = L,
    H: float = H,
    B: float = B,
    elemType: ElemType = ElemType.TETRA4,
    isOrganised: bool = False,
) -> Mesh:
    contour = Points([(0, 0), (L, 0), (L, H), (0, H)], H / 3)
    return contour.Mesh_Extrude(
        [],
        [0, 0, -B],
        [3],
        elemType,
        isOrganised=isOrganised,
    )


@pytest.fixture
def make_mesh_2D() -> MakeMesh2D:
    """Factory: build a rectangular 2D mesh."""
    return _make_mesh_2D


def _unit_square(
    meshSize: float = 1 / 3,
    elemType: ElemType = ElemType.QUAD4,
    isOrganised: bool = True,
    x0: float = 0.0,
) -> Mesh:
    contour = Points([(x0, 0), (x0 + 1, 0), (x0 + 1, 1), (x0, 1)], meshSize)
    return contour.Mesh_2D([], elemType, isOrganised=isOrganised)


@pytest.fixture(scope="session")
def unit_square() -> MakeMesh2D:
    """Factory: the square [x0, x0 + 1] × [0, 1], an organised QUAD4 mesh by default."""
    return _unit_square


def _unit_box(elemType: ElemType, z0: float = 0.0) -> Mesh:
    contour = Domain((0, 0, z0), (1, 1, z0), 0.5)
    return contour.Mesh_Extrude(
        [],
        (0, 0, 1),
        [2],
        elemType,
        isOrganised=True,
    )


@pytest.fixture(scope="session")
def unit_box() -> MakeMesh3D:
    """Factory: the box [0, 1]² × [z0, z0 + 1] of 2 × 2 × 2 cells, one interior node."""
    return _unit_box


@pytest.fixture
def make_mesh_3D() -> MakeMesh3D:
    """Factory: build an extruded 3D mesh."""
    return _make_mesh_3D


def elemType_mesh_of(elemType: ElemType) -> Mesh:
    """Organised unit line, L×H rectangle or L×H×L box of `elemType`."""
    if elemType in ElemType.Get_1D():
        line = Line((0, 0), (1, 0), H / 3)
        return line.Mesh_1D(elemType)
    if elemType in ElemType.Get_2D():
        return _make_mesh_2D(elemType=elemType, isOrganised=True)
    return _make_mesh_3D(elemType=elemType, B=L, isOrganised=True)


@pytest.fixture(scope="session")
def mesh_of() -> Callable[[ElemType], Mesh]:
    """`elemType_mesh_of`, built once per element type. Session-scoped: mutate only a `mesh.copy()`."""
    return functools.cache(elemType_mesh_of)
