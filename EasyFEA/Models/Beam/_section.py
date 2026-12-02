# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Section properties of a beam, on the 2D mesh of its cross-section, centred on its centroid and held whole by the rank. The section's x is the beam's z, its y the beam's y."""

from typing import TYPE_CHECKING, Callable

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

from ...FEM import MatrixType
from ...FEM.Operators import Bilinear, Linear

if TYPE_CHECKING:
    from ...FEM import Mesh


def _Integrate(section: "Mesh", func: Callable) -> float:
    """∫_S f(x, y, z) dS."""
    return float(
        sum(
            groupElem.Integrate_e(func).sum()
            for groupElem in section.Get_list_groupElem(2)
        )
    )


def Get_area(section: "Mesh") -> float:
    return section.area


def Get_Iy(section: "Mesh") -> float:
    """∫_S z² dS."""
    return _Integrate(section, lambda x, y, z: x**2)


def Get_Iz(section: "Mesh") -> float:
    """∫_S y² dS."""
    return _Integrate(section, lambda x, y, z: y**2)


def Get_Iyz(section: "Mesh") -> float:
    """∫_S y z dS, 0 for a section with a symmetry axis."""
    return _Integrate(section, lambda x, y, z: x * y)


def Get_J(section: "Mesh") -> float:
    """Polar moment ∫_S (y² + z²) dS."""
    return _Integrate(section, lambda x, y, z: x**2 + y**2)


def Get_shear_correction_factors(section: "Mesh") -> tuple[float, float]:
    """(ky, kz), Cowper's (1966) factor at ν = 0: k = I² / (A fᵀφ), where ∇²φ = -s on the section, ∂φ/∂n = 0 on its boundary, f = ∫_S s v dS and I = ∫_S s² dS, with s = y for ky and s = z for kz."""
    list_groupElem = section.Get_list_groupElem(2)

    rows, cols, values = [], [], []
    f = np.zeros((section.Nn, 2))
    for groupElem in list_groupElem:
        connect = groupElem.connect
        nPe = connect.shape[1]
        rows.append(np.repeat(connect, nPe, axis=1).ravel())
        cols.append(np.tile(connect, nPe).ravel())
        # the mass rule: rigi under-integrates curved and serendipity elements
        K_e = Bilinear.GradUGradV(groupElem, matrixType=MatrixType.mass)
        values.append(K_e.ravel())
        coord_e_pg = groupElem.Get_GaussCoordinates_e_pg(MatrixType.mass)
        # s = y, then s = z
        for column, axis in enumerate((1, 0)):
            f_e = Linear.V(groupElem, coord_e_pg[..., axis])
            np.add.at(f[:, column], connect, f_e)

    K = csr_matrix(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
        shape=(section.Nn, section.Nn),
    )
    # pinning one node removes the constant mode, which fᵀφ does not see (∫_S s dS = 0)
    nodes = np.unique(np.concatenate([g.connect.ravel() for g in list_groupElem]))[1:]
    phi = spsolve(K[nodes][:, nodes], f[nodes])
    energy = (f[nodes] * phi).sum(axis=0)

    inertia = np.array([Get_Iz(section), Get_Iy(section)])
    ky, kz = inertia**2 / (Get_area(section) * energy)
    return float(ky), float(kz)
