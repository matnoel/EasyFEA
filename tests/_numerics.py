# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from typing import Callable

import numpy as np
from scipy import sparse

from easyfea.fem import _GroupElem


def rel_error(actual, expected, scale: float | None = None) -> float:
    """Largest |actual - expected| over `scale` (default: largest |expected|); pass `scale` where `expected` may vanish. Shapes must match unless `expected` is a scalar."""
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert expected.ndim == 0 or actual.shape == expected.shape, (
        f"shape {actual.shape} != expected {expected.shape}"
    )
    if scale is None:
        scale = float(np.abs(expected).max())
    return float(np.abs(actual - expected).max() / scale)


FD_TOL = 1e-6
"""Relative tolerance of every finite-difference tangent check."""


def assert_tangent_matches_fd(
    residual: Callable[[np.ndarray], np.ndarray],
    u: np.ndarray,
    tangent: np.ndarray,
    assembly: np.ndarray,
    tol: float = FD_TOL,
) -> None:
    """`tangent` (ne, ndof, ndof) is ∂residual/∂u by central differences, to `tol`; `residual(u)` gives (ne, ndof), `assembly` (ne, ndof) the global dof of each element column."""
    eps = 1e-6
    fd = np.zeros_like(tangent, dtype=float)
    for dof in np.unique(assembly):
        du = np.zeros_like(u, dtype=float)
        du[dof] = eps
        diff = (residual(u + du) - residual(u - du)) / (2 * eps)
        for e, j in zip(*np.nonzero(assembly == dof)):
            fd[e, :, j] = diff[e]
    assert rel_error(tangent, fd) < tol


G3 = np.array([[0.1, 0.2, -0.05], [0.03, -0.1, 0.07], [0.02, 0.05, 0.15]])
"""A full, non-symmetric displacement gradient: no strain component vanishes."""

H3 = np.array([[0.3, -0.1, 0.2], [0.4, 0.1, -0.2], [-0.1, 0.25, 0.05]])
"""A second one, for virtual displacements and velocities."""

R2 = np.sqrt(2)

_PAIRS = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
_KEEP = {1: [0], 2: [0, 1, 5], 3: [0, 1, 2, 3, 4, 5]}


def mandel(A, dim: int | None = None) -> np.ndarray:
    """Kelvin–Mandel `[xx, yy, zz, √2 yz, √2 xz, √2 xy]` of the symmetric part of a (…, n, n) `A`, its `dim` components (`n` by default); written apart from `easyfea.fem` so it can check it."""
    A = np.asarray(A, dtype=float)
    n = A.shape[-1]
    S = np.zeros((*A.shape[:-2], 3, 3))
    S[..., :n, :n] = (A + np.swapaxes(A, -1, -2)) / 2
    vector = np.stack([(1 if i == j else R2) * S[..., i, j] for i, j in _PAIRS], -1)
    return vector[..., _KEEP[dim or n]]


def unmandel(vector) -> np.ndarray:
    """Inverse of `mandel`: a (…, 1), (…, 3) or (…, 6) vector → its symmetric (…, 3, 3), zero out of plane."""
    vector = np.asarray(vector, dtype=float)
    dim = {1: 1, 3: 2, 6: 3}[vector.shape[-1]]
    S = np.zeros((*vector.shape[:-1], 3, 3))
    for k, a in enumerate(_KEEP[dim]):
        i, j = _PAIRS[a]
        S[..., i, j] = S[..., j, i] = vector[..., k] / (1 if i == j else R2)
    return S


def isotropic_stiffness(dim: int = 3) -> np.ndarray:
    """Kelvin–Mandel λ I⊗I + 2μ 𝕀 (λ = 1.2, μ = 0.8): (3, 3) in 2D, plane strain, or (6, 6) in 3D."""
    lmbda, mu = 1.2, 0.8
    n = 3 if dim == 2 else 6
    C = 2 * mu * np.eye(n)
    C[:dim, :dim] += lmbda
    return C


def affine(coord: np.ndarray, G) -> np.ndarray:
    """Nodal values of x ↦ G x, node by node; a (n,) `G` gives the scalar x ↦ G · x."""
    G = np.asarray(G)
    if G.ndim == 1:
        return coord[:, : G.size] @ G
    return (coord[:, : G.shape[1]] @ G.T).ravel()


def nearest_rows(coord: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Row of `points` nearest to each row of `coord`."""
    return np.argmin(np.linalg.norm(coord[:, None] - points, axis=2), axis=1)


def node_dofs(rows: np.ndarray, dof_n: int) -> np.ndarray:
    """DOFs of the nodes `rows`, node by node."""
    return (rows[:, None] * dof_n + np.arange(dof_n)).ravel()


def scatter(
    A_e: np.ndarray, rows_e: np.ndarray, cols_e: np.ndarray, shape: tuple[int, int]
) -> sparse.csr_matrix:
    """Element matrices (ne, nRows, nCols) summed at their global rows and columns."""
    rows = np.repeat(rows_e, cols_e.shape[1], axis=1).ravel()
    cols = np.tile(cols_e, (1, rows_e.shape[1])).ravel()
    return sparse.csr_matrix((np.ravel(A_e), (rows, cols)), shape=shape)


def element_dot(group_elem, R_e: np.ndarray, u: np.ndarray) -> float:
    """Σₑ R_e · u_e, `u` gathered on each element: the work of element vectors against a global field."""
    dof_n = R_e.shape[-1] // group_elem.num_nodes_per_element
    return float(np.einsum("ei,ei->", R_e, u[group_elem.get_assembly(dof_n)]))


def quadratic_form(group_elem, K_e: np.ndarray, u: np.ndarray) -> float:
    """Σₑ u_eᵀ K_e u_e, `u` gathered on each element."""
    dof_n = K_e.shape[-1] // group_elem.num_nodes_per_element
    u_e = u[group_elem.get_assembly(dof_n)]
    return float(np.einsum("ei,eij,ej->", u_e, K_e, u_e))


def assert_operator_tangent_matches_fd(
    operator: Callable[[np.ndarray], tuple],
    u: np.ndarray,
    group_elem: _GroupElem,
    tol: float = FD_TOL,
) -> None:
    """`operator(u)` returns `(K, R, …)`: `K` is ∂R/∂u at `u`, by `assert_tangent_matches_fd`."""
    K = operator(u)[0]
    assembly = group_elem.get_assembly(K.shape[-1] // group_elem.num_nodes_per_element)
    assert_tangent_matches_fd(
        lambda u_: operator(u_)[1],
        u,
        K,
        assembly,
        tol=tol,
    )
