# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from typing import NamedTuple

import numpy as np

from easyfea import ElemType
from easyfea.fem import Kinematics
from easyfea.geoms import Domain
from easyfea.models.inelastic import (
    ONE,
    MaterialPoint,
    PointUpdate,
    _Behavior,
)

from tests._numerics import affine, assert_tangent_matches_fd, mandel, rel_error

# fully populated and non-symmetric, so no component of ε or F is trivially zero
GRAD_U = np.array([[0.02, -0.01, 0.03], [0.015, -0.025, 0.01], [-0.02, 0.005, 0.04]])
F_3D = np.eye(3) + GRAD_U
"""F of the 3D `affine_kinematics`."""


ALPHA = 1e-5
"""Thermal expansion of `ThermoElastic`."""


class ThermoElastic(_Behavior):
    """Reads the temperature change T."""

    class Externals(NamedTuple):
        T: float

    def update(self, eps, z, dt, T):
        return self.stress(eps, z, T=T), z

    def stress(self, eps, z, T):
        return self.C @ (eps - ALPHA * T * ONE)


def at_every_point(actual, expected: np.ndarray) -> float:
    """`rel_error` of a (ne, nq, ...) field against one point value; absolute where `expected` vanishes."""
    actual = np.asarray(actual)
    scale = None if np.any(expected) else 1.0
    return rel_error(actual, np.broadcast_to(expected, actual.shape), scale)


def assert_point_tangent_matches_fd(
    point: MaterialPoint,
    strain: np.ndarray,
    internals: dict[str, np.ndarray] | None = None,
    dt: float = 0.0,
) -> PointUpdate:
    """Asserts the tangent of `point.update` at `strain` is its stress derivative by `assert_tangent_matches_fd`; returns that update."""
    update = point.update(strain, internals, dt)
    assert_tangent_matches_fd(
        lambda e: point.update(e, internals, dt).stress[None],
        strain,
        update.tangent[None],
        np.arange(strain.size)[None],
    )
    return update


class AffineKinematics(NamedTuple):
    """Kinematics of an affine `u = ∇u·x`, with the ε (Kelvin-Mandel) and F (3×3) it must yield."""

    kinematics: Kinematics
    epsilon: np.ndarray
    F: np.ndarray


def affine_kinematics(
    dim: int,
    ne: int = 1,
    scale: float = 1.0,
    grad_u: np.ndarray = GRAD_U,
) -> AffineKinematics:
    """`ne` QUAD4 / HEXA8 unit elements in a row, displaced by the affine `u = scale·grad_u[:dim, :dim]·x`."""
    domain = Domain((0, 0), (ne, 1), 1.0)
    if dim == 2:
        mesh = domain.create_mesh_2d([], ElemType.QUAD4, is_organised=True)
    else:
        mesh = domain.create_mesh_extrusion(
            [],
            [0, 0, 1],
            [1],
            ElemType.HEXA8,
            is_organised=True,
        )
    G = np.zeros((3, 3))
    G[:dim, :dim] = scale * np.asarray(grad_u)[:dim, :dim]
    u = affine(mesh.coord, G[:dim, :dim])
    return AffineKinematics(
        Kinematics(mesh.group_elem, u), mandel(G, dim), np.eye(3) + G
    )
