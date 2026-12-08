# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Meshes and checks of the operator tests."""

from typing import Callable

import numpy as np

from easyfea.fem import ElemType, _GroupElem

# a field's space is chosen per problem type, which only Simulations names (rule 7 exception)
from easyfea import simulations

from tests._builders import element_mesh
from tests._numerics import nearest_rows, node_dofs, rel_error


def assert_restricts(operator: Callable, elements: np.ndarray) -> None:
    """`operator(elements)` keeps the rows of `operator(None)` on `elements` and zeros every other."""
    full, restricted = operator(None), operator(elements)
    assert rel_error(restricted[elements], full[elements]) < 1e-14
    assert not np.any(np.delete(restricted, elements, axis=0))


HYPERELASTIC = simulations.HyperElastic.problem_type


def p2_faces() -> tuple[_GroupElem, _GroupElem, np.ndarray]:
    """Surface group of P2 u on a 2-layer TETRA4 cube (TRI6 over the space's points), that of the straight TETRA10 cube, and the DOF (dpn = 3) of the second at each DOF of the first."""
    mesh = element_mesh(3, ElemType.TETRA4, layers=2)
    mesh_p2 = mesh._with_function_space(HYPERELASTIC, 2)
    space = mesh_p2._get_function_space(HYPERELASTIC)
    faces = space.get_list_group_elem(2)[0]
    iso = element_mesh(3, ElemType.TETRA10, layers=2)
    rows = nearest_rows(space.coord, iso.coord)
    return faces, iso.get_list_group_elem(2)[0], node_dofs(rows, 3)


def assembled(group_elem: _GroupElem, A_e: np.ndarray, size: int) -> np.ndarray:
    """Element vectors (ne, ndof) or matrices (ne, ndof, ndof) summed into a global (size,) or (size, size) array."""
    dofs = group_elem.get_assembly(A_e.shape[-1] // group_elem.num_nodes_per_element)
    if A_e.ndim == 2:
        out = np.zeros(size)
        np.add.at(out, dofs, A_e)
    else:
        out = np.zeros((size, size))
        np.add.at(out, (dofs[:, :, None], dofs[:, None, :]), A_e)
    return out


PRESSURE = simulations.ProblemType("pressure")


def up_groups(
    dim: int, elem_type: ElemType, order: int | None = None
) -> tuple[_GroupElem, _GroupElem, np.ndarray, np.ndarray]:
    """u's and p's groups on one organised element mesh, and their DOFs (dpn = dim, 1): Taylor–Hood, p on the vertices of `elem_type`, or, given `order`, u at that order over a linear `elem_type` and p on its nodes."""
    mesh = element_mesh(dim, elem_type)
    if order is None:
        mesh = mesh._with_function_space(PRESSURE, 1)
    else:
        mesh = mesh._with_function_space(HYPERELASTIC, order)
    group_elem = mesh.group_elem
    space_u = mesh._get_function_space(HYPERELASTIC)
    space_p = mesh._get_function_space(PRESSURE)
    return (
        space_u.get_list_group_elem()[0],
        space_p.get_list_group_elem()[0],
        space_u.get_assembly(group_elem, dim),
        space_p.get_assembly(group_elem, 1),
    )
