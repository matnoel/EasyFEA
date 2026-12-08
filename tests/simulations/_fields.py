# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Meshes carrying one or several element groups, the per-group strain/stress fields the simulations return on them, and a homogeneous plane strain state in 2D and 3D."""

import numpy as np

from easyfea import ElemType, Mesh
from easyfea.fem import FeArray, MatrixType
from easyfea.geoms import Domain, Point

from tests._numerics import affine

L, H = 120.0, 13.0


def bar_mesh(groups: str) -> Mesh:
    """L×H bar: `TRI3` (one group), `QUAD4+TRI3` or `HEXA8+PRISM6` (two)."""
    domain = Domain(Point(), Point(L, H), H / 2)
    if groups == "TRI3":
        return domain.mesh_2d([], ElemType.TRI3)
    if groups == "QUAD4+TRI3":
        return domain.mesh_2d([], ElemType.QUAD4)
    return domain.mesh_extrude([], [0, 0, H], [2], ElemType.HEXA8)


BAR_MESHES = ["TRI3", "QUAD4+TRI3", "HEXA8+PRISM6"]


def component(
    field, mesh: Mesh, index: int, matrix_type: MatrixType = MatrixType.RIGI
) -> np.ndarray:
    """Component `index` at every Gauss point, after checking `field` is an FeArray on one group and {group_elem: FeArray} on several."""
    groups = mesh.get_list_group_elem()
    if len(groups) == 1:
        assert isinstance(field, FeArray)
        field = {groups[0]: field}
    assert isinstance(field, dict) and list(field) == groups
    for group_elem, field_e_pg in field.items():
        assert isinstance(field_e_pg, FeArray)
        nq = group_elem.get_gauss(matrix_type).num_quadrature_points
        assert field_e_pg.shape[:2] == (group_elem.num_elements, nq)
    return np.concatenate([np.ravel(f[..., index]) for f in field.values()])


# ----------------------------------------------
# A homogeneous plane strain state, in 2D and in 3D
# ----------------------------------------------

GRAD = np.array([[0.010, 0.004], [0.002, -0.006]])
"""In-plane displacement gradient: tension along x, compression along y, shear."""

STRESS_NAMES = ("Sxx", "Syy", "Szz", "Sxy", "Svm")
STRAIN_NAMES = ("Exx", "Eyy", "Ezz", "Exy", "Evm")


def unit_square() -> Mesh:
    """4 QUAD4."""
    domain = Domain((0, 0), (1, 1), 0.5)
    return domain.mesh_2d([], ElemType.QUAD4, is_organised=True)


def unit_slab() -> Mesh:
    """`unit_square` extruded by one HEXA8 layer."""
    domain = Domain((0, 0), (1, 1), 0.5)
    return domain.mesh_extrude(
        [],
        [0, 0, 1],
        [1],
        ElemType.HEXA8,
        is_organised=True,
    )


def affine_u(coord: np.ndarray, dim: int, grad: np.ndarray = GRAD) -> np.ndarray:
    """``u = grad · x`` in plane, uz = 0: a plane strain state in 3D."""
    grad3 = np.zeros((3, 3))
    grad3[:2, :2] = grad
    return affine(coord, grad3[:dim, :dim])


def inject_affine(simu, problem_type, grad: np.ndarray = GRAD) -> None:
    """`affine_u` set as the `problem_type` solution, never solved."""
    coord = simu.mesh._get_function_space(problem_type).get_mesh().coord
    simu._set_dofs_values(problem_type, affine_u(coord, simu.dim, grad))


def result_e(simu, result: str) -> np.ndarray:
    return np.asarray(simu.result(result, at_nodes=False))


def assert_same_results(simu_2d, simu_3d, names, rtol: float = 1e-10) -> None:
    """``names[0]`` the whole tensor, which scales the tolerance."""
    scale = np.abs(result_e(simu_3d, names[0])).max()
    for name in names:
        error = np.abs(result_e(simu_2d, name) - result_e(simu_3d, name)).max()
        assert error <= rtol * scale, name
