# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Rotation of Kelvin–Mandel stiffness matrices from a material frame to the global one."""

import numpy as np

from ..fem._kelvin_mandel import R2
from ..fem.operators._utils import compute_einsum
from ..utilities import _types


def normalise_axes(
    axis_1: _types.FloatArray, axis_2: _types.FloatArray
) -> tuple[_types.FloatArray, _types.FloatArray]:
    """Unit ``axis_1, axis_2``; ``ValueError`` unless same shape and perpendicular at every point."""
    axis_1 = np.asarray(axis_1, dtype=float)
    axis_2 = np.asarray(axis_2, dtype=float)
    if axis_1.shape != axis_2.shape:
        raise ValueError(
            f"Both axes must have the same shape, not {axis_1.shape} and {axis_2.shape}."
        )
    if axis_1.shape[-1] not in (2, 3) or axis_1.ndim > 3:
        raise ValueError("An axis must be a (dim,), (ne, dim) or (ne, nq, dim) array.")
    axis_1 = axis_1 / np.linalg.norm(axis_1, axis=-1, keepdims=True)
    axis_2 = axis_2 / np.linalg.norm(axis_2, axis=-1, keepdims=True)
    if np.abs(np.sum(axis_1 * axis_2, axis=-1)).max() > 1e-12:
        raise ValueError("The axes must be perpendicular.")
    return axis_1, axis_2


def get_pmat(axis_1: _types.FloatArray, axis_2: _types.FloatArray, use_mandel=True):
    """Rotation from the material frame to the global one (Chevalier 1988), (…, 3, 3) in 2D or (…, 6, 6) in 3D.

    Kelvin–Mandel ``Pm``: ``C_global = Pm C_material Pmᵀ``, ``σ_global = Pm σ_material``, ``Pm⁻¹ = Pmᵀ``. Voigt (``use_mandel=False``) returns ``Ps, Pe``: ``C_global = Ps C_material Psᵀ``, ``S_global = Pe S_material Peᵀ``, ``Ps⁻¹ = Peᵀ``.
    """
    axis_1, axis_2 = normalise_axes(axis_1, axis_2)
    frame = [axis_1, axis_2]
    if axis_1.shape[-1] == 3:
        frame.append(np.cross(axis_1, axis_2))

    dim = axis_1.shape[-1]
    # (k, …, i) -> (k, i, …)
    axes = np.moveaxis(np.stack(frame), -1, 1)
    transpose_p = [*range(2, axes.ndim), 0, 1]  # (dim, dim, …) -> (…, dim, dim)

    axis_1, axis_2 = axes[0], axes[1]
    if dim == 2:
        p11, p12 = axis_1
        p21, p22 = axis_2
    else:
        p11, p12, p13 = axis_1
        p21, p22, p23 = axis_2
        p31, p32, p33 = axes[2]

    # p[i, k] = axis_k[i]
    p = np.swapaxes(axes, 0, 1)

    D1 = p**2

    if dim == 2:
        A = np.array([[p11 * p21], [p12 * p22]])

        B = np.array([[p11 * p12, p21 * p22]])

        D2 = np.array([[p11 * p22 + p21 * p12]])

    else:
        A = np.array(
            [
                [p21 * p31, p11 * p31, p11 * p21],
                [p22 * p32, p12 * p32, p12 * p22],
                [p23 * p33, p13 * p33, p13 * p23],  # type: ignore
            ]
        )

        B = np.array(
            [
                [p12 * p13, p22 * p23, p32 * p33],  # type: ignore
                [p11 * p13, p21 * p23, p31 * p33],  # type: ignore
                [p11 * p12, p21 * p22, p31 * p32],  # type: ignore
            ]
        )

        D2 = np.array(
            [
                [p22 * p33 + p32 * p23, p12 * p33 + p32 * p13, p12 * p23 + p22 * p13],  # type: ignore
                [p21 * p33 + p31 * p23, p11 * p33 + p31 * p13, p11 * p23 + p21 * p13],  # type: ignore
                [p21 * p32 + p31 * p22, p11 * p32 + p31 * p12, p11 * p22 + p21 * p12],
            ]
        )

    if use_mandel:
        pmat = np.concatenate(
            (
                np.concatenate((D1, R2 * A), axis=1),
                np.concatenate((R2 * B, D2), axis=1),
            ),
            axis=0,
        )

        pmat = np.transpose(pmat, transpose_p)
        return pmat
    else:
        Ps = np.concatenate(
            (np.concatenate((D1, 2 * A), axis=1), np.concatenate((B, D2), axis=1)),
            axis=0,
        ).transpose(transpose_p)

        Pe = np.concatenate(
            (np.concatenate((D1, A), axis=1), np.concatenate((2 * B, D2), axis=1)),
            axis=0,
        ).transpose(transpose_p)

        return Ps, Pe


def apply_pmat(
    P: _types.FloatArray, M: _types.FloatArray, to_global=True
) -> _types.FloatArray:
    """``P M Pᵀ`` (material → global) or ``Pᵀ M P`` (``to_global=False``), P a Kelvin–Mandel ``get_pmat``; leading axes of P and M may differ (``()``, ``(ne,)``, ``(ne, nq)``)."""
    assert isinstance(M, np.ndarray), "Matrix must be an array"
    assert M.shape[-2:] == P.shape[-2:], (
        "Must give an matrix of shape (e,dim,dim) or (e,p,dim,dim) or (dim,dim)"
    )

    # Get P indices
    p_dim = P.ndim
    if p_dim == 2:
        pi = ""
    elif p_dim == 3:
        pi = "e"
    elif p_dim == 4:
        pi = "eq"

    # Get P last indices
    if to_global:
        i1 = "ij"
        id2 = "lk"
    else:
        i1 = "ji"
        id2 = "kl"

    # Get matrix indices
    mat_dim = M.ndim
    if mat_dim == 2:
        mi = ""
    elif mat_dim == 3:
        mi = "e"
    elif mat_dim == 4:
        mi = "eq"
    else:
        raise Exception("The matrix must be of dimension (ij) or (eij) or (epij).")

    ii = mi if mat_dim > p_dim else pi
    new_m = compute_einsum(f"{pi}{i1},{mi}jk,{pi}{id2}->{ii}il", P, M, P)

    return new_m
