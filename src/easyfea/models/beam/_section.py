# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Section properties of a beam, on the 2D mesh of its cross-section, centred on its centroid and held whole by the rank. The section's x is the beam's z, its y the beam's y."""

from typing import TYPE_CHECKING, Callable

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

from ...fem import MatrixType
from ...fem.operators import bilinear, linear

if TYPE_CHECKING:
    from ...fem import Mesh


def _integrate(section: "Mesh", func: Callable) -> float:
    """∫_S f(x, y, z) dS."""
    return float(
        sum(
            group_elem.integrate_over_elements(func).sum()
            for group_elem in section.get_list_group_elem(2)
        )
    )


def get_area(section: "Mesh") -> float:
    return section.area


def get_second_moment_y(section: "Mesh") -> float:
    """∫_S z² dS."""
    return _integrate(section, lambda x, y, z: x**2)


def get_second_moment_z(section: "Mesh") -> float:
    """∫_S y² dS."""
    return _integrate(section, lambda x, y, z: y**2)


def get_product_moment_yz(section: "Mesh") -> float:
    """∫_S y z dS, 0 for a section with a symmetry axis."""
    return _integrate(section, lambda x, y, z: x * y)


def get_torsion_constant(section: "Mesh") -> float:
    """Polar moment ∫_S (y² + z²) dS."""
    return _integrate(section, lambda x, y, z: x**2 + y**2)


def get_shear_correction_factors(section: "Mesh") -> tuple[float, float]:
    """(ky, kz), Cowper's (1966) factor at ν = 0: k = I² / (A fᵀφ), where ∇²φ = -s on the section, ∂φ/∂n = 0 on its boundary, f = ∫_S s v dS and I = ∫_S s² dS, with s = y for ky and s = z for kz."""
    list_group_elem = section.get_list_group_elem(2)

    rows, cols, values = [], [], []
    f = np.zeros((section.num_nodes, 2))
    for group_elem in list_group_elem:
        connect = group_elem.connect
        npe = connect.shape[1]
        rows.append(np.repeat(connect, npe, axis=1).ravel())
        cols.append(np.tile(connect, npe).ravel())
        # the MASS rule: RIGI under-integrates curved and serendipity elements
        K_e = bilinear.grad_u_grad_v(group_elem, matrix_type=MatrixType.MASS)
        values.append(K_e.ravel())
        coord_e_q = group_elem.get_quadrature_coordinates(MatrixType.MASS)
        # s = y, then s = z
        for column, axis in enumerate((1, 0)):
            f_e = linear.v(group_elem, coord_e_q[..., axis])
            np.add.at(f[:, column], connect, f_e)

    K = csr_matrix(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
        shape=(section.num_nodes, section.num_nodes),
    )
    # pinning one node removes the constant mode, which fᵀφ does not see (∫_S s dS = 0)
    nodes = np.unique(
        np.concatenate([group_elem.connect.ravel() for group_elem in list_group_elem])
    )[1:]
    phi = spsolve(K[nodes][:, nodes], f[nodes])
    energy = (f[nodes] * phi).sum(axis=0)

    inertia = np.array([get_second_moment_z(section), get_second_moment_y(section)])
    ky, kz = inertia**2 / (get_area(section) * energy)
    return float(ky), float(kz)
