# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Mapping module.\n
The geometry map x(ξ) = Σ Nᵢ(ξ) xᵢ of an element group."""

from typing import TYPE_CHECKING

import numpy as np

from . import _fearray
from ._fearray import FeArray, det, inv, normalize
from ._utils import MatrixType

from ..utilities import _types
from ..utilities._cache import cache_computed_values

if TYPE_CHECKING:
    from ._group_elem import _GroupElem


class _Mapping:
    """Geometry map of a group's elements: x(ξ), Jacobians, normals, element frame and ξ(x); reference configuration cached, deformed per call."""

    def __init__(self, group_elem: "_GroupElem"):
        self.__group_elem = group_elem

    @cache_computed_values
    def __get_reference_coord_e(self) -> _types.FloatArray:
        """Node coordinates of each element (ne, npe, 3)."""
        group_elem = self.__group_elem
        return group_elem.coord[group_elem._nodes_idx[group_elem.connect]]

    def __get_coord_e(
        self, displacement_matrix: _types.AnyArray | None = None
    ) -> _types.FloatArray:
        """Node coordinates of each element (ne, npe, 3), displaced if ``displacement_matrix`` is given."""
        if displacement_matrix is None:
            return self.__get_reference_coord_e()
        group_elem = self.__group_elem
        displacement_matrix = np.asarray(displacement_matrix, dtype=float)
        shape = (group_elem.num_nodes, 3)
        assert displacement_matrix.shape == shape, (
            f"displacmentMatrix must be of shape {shape}"
        )
        coord = group_elem.coord + displacement_matrix[group_elem.nodes]
        return coord[group_elem._nodes_idx[group_elem.connect]]

    # --------------------------------------------------------------------------------------------
    # Element frame and normals
    # --------------------------------------------------------------------------------------------

    def get_frame(
        self, displacement_matrix: _types.AnyArray | None = None
    ) -> _types.FloatArray:
        """Element frame (ne, 3, 3), columns (i, j, k): i along the first edge, k normal to a face."""

        group_elem = self.__group_elem
        dim, ne = group_elem.dim, group_elem.num_elements
        coord_e = self.__get_coord_e(displacement_matrix)

        if dim in [0, 3]:
            return np.eye(3)[np.newaxis, :].repeat(ne, axis=0)

        if dim == 2:
            # Ensure outward-facing normals for all mesh faces.
            coord_e = coord_e[:, group_elem.faces]

        points1 = coord_e[:, 0]
        points2 = coord_e[:, 1]

        i = normalize(points2 - points1)

        if dim == 1:
            # Segments

            e1 = np.array([1, 0, 0])[np.newaxis, :].repeat(i.shape[0], axis=0)
            e2 = np.array([0, 1, 0])[np.newaxis, :].repeat(i.shape[0], axis=0)
            e3 = np.array([0, 0, 1])[np.newaxis, :].repeat(i.shape[0], axis=0)

            in_dim = group_elem.in_dim
            if in_dim == 1:
                j = e2
                k = e3

            elif in_dim == 2:
                j = np.cross((0, 0, 1), i)
                k = np.cross(i, j, axis=1)

            elif in_dim == 3:
                j = np.cross(i, e1, axis=1)

                rep2 = np.where(np.linalg.norm(j, axis=1) < 1e-12)
                rep1 = np.setdiff1d(range(i.shape[0]), rep2)

                k1 = j.copy()
                j1 = np.cross(k1, i, axis=1)

                j2 = np.cross(e2, i, axis=1)
                k2 = np.cross(i, j2, axis=1)

                j = np.zeros_like(i)
                j[rep1] = j1[rep1]
                j[rep2] = j2[rep2]
                j = normalize(j)

                k = np.zeros_like(i, dtype=float)
                k[rep1] = k1[rep1]
                k[rep2] = k2[rep2]
                k = normalize(k)

        else:
            if group_elem.topology == "TRI":
                points3 = coord_e[:, 2]
            elif group_elem.topology == "QUAD":
                points3 = coord_e[:, 3]
            else:
                raise TypeError("unknown type")

            j = normalize(points3 - points1)
            k = normalize(np.cross(i, j, axis=1))
            j = normalize(np.cross(k, i, axis=1))

        frame_e = np.zeros((ne, 3, 3), dtype=float)

        frame_e[:, :, 0] = i
        frame_e[:, :, 1] = j
        frame_e[:, :, 2] = k

        return frame_e

    def get_normals(
        self,
        matrix_type: MatrixType,
        displacement_matrix: _types.FloatArray | None = None,
        normalize: bool = True,
    ) -> FeArray:
        """Normals (ne, nq, 3): cross product of the tangents, unit if ``normalize``."""

        group_elem = self.__group_elem
        dim = group_elem.dim
        assert dim in [1, 2], "You can't compute normals for 0D or 3D elements."

        coord_e = self.__get_coord_e(displacement_matrix)

        # get the first derivatives of the shape functions as a (nq, dim, npe) array
        dN_q = group_elem.get_shape_derivatives_ref(matrix_type, 1)
        dNdr_q = dN_q[:, 0]

        dxdr_e_q = np.einsum("qn,end->eqd", dNdr_q, coord_e, optimize="optimal")

        if dim == 1:
            normals_e_q = np.cross((0, 0, 1), dxdr_e_q)
        else:
            dNds_q = dN_q[:, 1]
            dxds_e_q = np.einsum("qn,end->eqd", dNds_q, coord_e, optimize="optimal")
            normals_e_q = np.cross(dxdr_e_q, dxds_e_q)

        if normalize:
            normals_e_q = _fearray.normalize(normals_e_q)

        return FeArray.asfearray(normals_e_q)

    # --------------------------------------------------------------------------------------------
    # Forward map
    # --------------------------------------------------------------------------------------------

    def get_physical_coordinates(
        self,
        matrix_type: MatrixType,
        elements: _types.IntArray | None = None,
        displacement_matrix: _types.FloatArray | None = None,
    ) -> FeArray:
        """x(ξ) at the integration points (ne, nq, 3)."""

        N_q = self.__group_elem.get_shape_functions_ref(matrix_type)

        coord_e = self.__get_coord_e(displacement_matrix)
        if elements is not None and elements.size != 0:
            coord_e = coord_e[elements]

        x_e_q = np.einsum("qin,end->eqd", N_q, coord_e, optimize="optimal")

        return FeArray.asfearray(x_e_q)

    def get_physical_nodes(
        self, xi_n: _types.FloatArray, elements_n: _types.IntArray
    ) -> _types.FloatArray:
        """x(ξ) of each (ξ, element) pair (nn, 3)."""
        group_elem = self.__group_elem
        coord_n = self.__get_coord_e()[elements_n]  # (nn, npe, 3)
        if group_elem.dim == 0:
            return coord_n[:, 0]
        N_n = group_elem._eval_functions(group_elem._shape_functions(), xi_n)[
            :, 0
        ]  # (nn, npe)
        return np.einsum("np,npd->nd", N_n, coord_n)

    def __get_physical_node_tangents(
        self, xi_n: _types.FloatArray, elements_n: _types.IntArray
    ) -> _types.FloatArray:
        """∂x/∂ξ of each (ξ, element) pair (nn, dim, 3), one row per reference axis."""
        group_elem = self.__group_elem
        coord_n = self.__get_coord_e()[elements_n]  # (nn, npe, 3)
        dN_n = group_elem._eval_functions(
            group_elem._shape_derivatives(1), xi_n
        )  # (nn, dim, npe)
        return np.einsum("nkp,npd->nkd", dN_n, coord_n)

    # --------------------------------------------------------------------------------------------
    # Jacobians
    # --------------------------------------------------------------------------------------------

    def __get_lengths(self) -> tuple[_types.FloatArray, _types.FloatArray]:
        """L = [ξᵢ, 1] (npe, dim+1) and L⁺: x = ξ J + b at every node is L [J; b] = xᵢ."""
        group_elem = self.__group_elem
        L = np.column_stack(
            [group_elem.get_local_coords(), np.ones(group_elem.num_nodes_per_element)]
        )
        return L, np.linalg.pinv(L)

    @cache_computed_values
    def __elements_are_affine(self) -> _types.BoolArray:
        """Whether each element's map is affine (ne,): always on a linear simplex, else (I - L L⁺) xᵢ = 0."""
        group_elem = self.__group_elem
        dim, npe = group_elem.dim, group_elem.num_nodes_per_element
        if npe == dim + 1:
            return np.ones(group_elem.num_elements, dtype=bool)

        coord_e = self.__get_coord_e()[..., : group_elem.in_dim]  # (ne, npe, in_dim)
        L, invL = self.__get_lengths()
        # part of the node coordinates that no affine map gives: (I - L L⁺) x_i
        non_affine_e = (np.eye(npe) - L @ invL) @ coord_e  # (ne, npe, in_dim)
        size_e = np.ptp(coord_e, axis=1).max(1)  # (ne,)
        return np.abs(non_affine_e).max((1, 2)) <= 1e-12 * size_e

    @cache_computed_values
    def __get_affine_inverse(self) -> tuple[_types.FloatArray, _types.FloatArray]:
        """(invJ_e, b_e) of x = ξ J + b, [J; b] = L⁺ xᵢ in the first in_dim coordinates: J⁻¹, or J⁺ for a line or face in space; nan off affine elements."""
        group_elem = self.__group_elem
        dim = group_elem.dim
        coord_e = self.__get_coord_e()[..., : group_elem.in_dim]  # (ne, npe, in_dim)
        affine_e = self.__elements_are_affine()

        Jb_e = self.__get_lengths()[1] @ coord_e  # (ne, dim+1, in_dim)
        J_e, b_e = Jb_e[:, :dim], Jb_e[:, dim]  # (ne, dim, in_dim), (ne, in_dim)
        invJ_e = np.full(J_e.transpose(0, 2, 1).shape, np.nan)
        if J_e.shape[1] == J_e.shape[2]:
            invJ_e[affine_e] = np.linalg.inv(J_e[affine_e])
        else:
            invJ_e[affine_e] = np.linalg.pinv(J_e[affine_e])

        return invJ_e, b_e

    def __get_tangents(
        self, matrix_type: MatrixType, coord_e: _types.FloatArray
    ) -> _types.FloatArray:
        """∂(coord_e)/∂ξ at the integration points (ne, nq, dim, ncols), once per affine element."""
        dN_q = self.__group_elem.get_shape_derivatives_ref(
            matrix_type, 1
        )  # (nq, dim, npe)
        affine_e = self.__elements_are_affine()
        if affine_e.all():
            dx_e = dN_q[0] @ coord_e  # (ne, dim, ncols)
            return np.broadcast_to(
                dx_e[:, None], (dx_e.shape[0], *dN_q.shape[:2], dx_e.shape[2])
            )
        if not affine_e.any():
            return dN_q @ coord_e[:, None]
        dx_e_q = np.empty((coord_e.shape[0], *dN_q.shape[:2], coord_e.shape[2]))
        dx_e_q[affine_e] = (dN_q[0] @ coord_e[affine_e])[:, None]
        dx_e_q[~affine_e] = dN_q @ coord_e[~affine_e, None]
        return dx_e_q

    def __get_frame_coord_e(self) -> _types.FloatArray:
        """Node coordinates (ne, npe, dim): global, or in the element frame for a line or face in space."""
        group_elem = self.__group_elem
        coord_e = self.__get_coord_e()
        if group_elem.dim != group_elem.in_dim:
            coord_e = coord_e @ self.get_frame()
        return coord_e[:, :, : group_elem.dim]

    def __is_simplex(self) -> bool:
        """Whether the group is a linear simplex (SEG2, TRI3, TETRA4): ∂N/∂ξ and the Jacobian are constant."""
        group_elem = self.__group_elem
        return (
            group_elem.elem_type.topology in ("SEG", "TRI", "TETRA")
            and group_elem.num_nodes_per_element == group_elem.dim + 1
        )

    @cache_computed_values
    def __get_simplex_jacobian_matrix(self) -> _types.FloatArray:
        """Jacobian matrix of each linear simplex (ne, dim, ncols), plain."""
        group_elem = self.__group_elem
        dN = group_elem.get_shape_derivatives_ref(MatrixType.RIGI, 1)[0]  # (dim, npe)
        if group_elem.dim == group_elem.in_dim:
            # nodes first, so the product needs no transposed copy
            coord_p = group_elem.coord[group_elem._nodes_idx[group_elem.connect.T]][
                ..., : group_elem.dim
            ]
        else:
            coord_p = self.__get_frame_coord_e().transpose(1, 0, 2)
        npe, ne, ncols = coord_p.shape
        J = dN @ coord_p.reshape(npe, ne * ncols)
        return J.reshape(dN.shape[0], ne, ncols).transpose(1, 0, 2)

    @cache_computed_values
    def __get_inverse_jacobian_plain(self) -> _types.FloatArray:
        """J⁻¹ of each linear simplex (ne, dim, dim), plain."""
        return inv(self.__get_simplex_jacobian_matrix())

    @cache_computed_values
    def __get_det_e(self) -> FeArray:
        """det J of each linear simplex (ne, 1)."""
        return FeArray.asfearray(det(self.__get_simplex_jacobian_matrix())[:, None])

    @cache_computed_values
    def __get_simplex_inverse_jacobian_matrix(self) -> FeArray:
        """J⁻¹ of each linear simplex (ne, 1, dim, dim)."""
        return FeArray.asfearray(self.__get_inverse_jacobian_plain()[:, None])

    @cache_computed_values
    def __get_shape_gradients(self) -> FeArray:
        """∂N/∂x of each linear simplex (ne, 1, dim, npe)."""
        dN = self.__group_elem.get_shape_derivatives_ref(MatrixType.RIGI, 1)[
            0
        ]  # (dim, npe)
        invJ = self.__get_inverse_jacobian_plain()  # (ne, dim, dim)
        ne, dim = invJ.shape[:2]
        dN_e = (invJ.reshape(ne * dim, dim) @ dN).reshape(ne, 1, dim, dN.shape[1])
        return FeArray.asfearray(dN_e)

    def __broadcast_q(
        self, array_e: FeArray.FeArrayALike, matrix_type: MatrixType
    ) -> FeArray.FeArrayALike:
        """A per-element (ne, 1, ...) array viewed on the Gauss points of `matrix_type`."""
        return FeArray.broadcast(
            np.asarray(array_e)[:, 0],
            array_e.shape[0],
            self.__group_elem.get_gauss(matrix_type).num_quadrature_points,
            tensor_shape=array_e.shape[2:],
        )

    @cache_computed_values
    def get_jacobian_matrix(self, matrix_type: MatrixType) -> FeArray.FeArrayALike:
        """Jacobian matrix, one row per reference axis: ``J[k, d] = ∂x_d/∂ξ_k``, in the element frame for a line or face in space."""
        if self.__group_elem.dim == 0:
            return None  # type: ignore [return-value]
        if self.__is_simplex():
            return self.__broadcast_q(
                self.__get_simplex_jacobian_matrix()[:, None], matrix_type
            )
        return FeArray.asfearray(
            self.__get_tangents(matrix_type, self.__get_frame_coord_e())
        )

    @cache_computed_values
    def get_jacobian(
        self, matrix_type: MatrixType, absolute_values: bool = True
    ) -> FeArray.FeArrayALike:
        """Jacobian: actual over reference length, area or volume; √det(T Tᵀ) of the tangents T = ∂x/∂ξ for a line or face in space, so a curved one keeps its curvature."""
        group_elem = self.__group_elem
        if group_elem.dim == 0:
            return None  # type: ignore [return-value]

        if group_elem.dim == group_elem.in_dim:
            if self.__is_simplex():
                det_e = self.__get_det_e()
                if absolute_values:
                    det_e = np.abs(det_e)
                return self.__broadcast_q(det_e, matrix_type)
            jacobian_e_q = det(self.get_jacobian_matrix(matrix_type))
            if absolute_values:
                jacobian_e_q = np.abs(jacobian_e_q)
        else:
            T_e_q = self.__get_tangents(matrix_type, self.__get_coord_e())
            jacobian_e_q = np.sqrt(det(T_e_q @ T_e_q.swapaxes(-1, -2)))

        return FeArray.asfearray(jacobian_e_q)

    @cache_computed_values
    def get_inverse_jacobian_matrix(
        self, matrix_type: MatrixType
    ) -> FeArray.FeArrayALike:
        """Inverse Jacobian matrix: ``dN_e_q = invJ_e_q @ dN_q``."""
        if self.__group_elem.dim == 0:
            return None  # type: ignore [return-value]
        if self.__is_simplex():
            return self.__broadcast_q(
                self.__get_simplex_inverse_jacobian_matrix(), matrix_type
            )
        return inv(self.get_jacobian_matrix(matrix_type))

    @cache_computed_values
    def get_shape_derivatives(
        self, matrix_type: MatrixType, order: int
    ) -> FeArray.FeArrayALike:
        """Derivatives of ``order`` (1 or 2) of the shape functions in physical coordinates, ``(ne, nq, dim, npe)``: order 1 through the inverse Jacobian matrix (a linear simplex's is constant), order 2 by the chain rule on the full reference Hessian."""
        group_elem = self.__group_elem

        if order == 1:
            if self.__is_simplex() and group_elem.dim > 0:
                return self.__broadcast_q(self.__get_shape_gradients(), matrix_type)
            invJ_e_q = self.get_inverse_jacobian_matrix(matrix_type)
            dN_q = group_elem.get_shape_derivatives_ref(matrix_type, 1)
            return invJ_e_q @ FeArray.from_q(dN_q, invJ_e_q.shape[0])

        invJ_e_q = self.get_inverse_jacobian_matrix(matrix_type)  # (ne, nq, dim, dim)
        dN_e_q = self.get_shape_derivatives(matrix_type, 1)  # (ne, nq, dim, npe)
        hessian_q = self.__get_hessian_ref(matrix_type)  # (nq, dim, dim, npe)

        # kl on one axis, so that stacked matmuls do the contractions, the fastest measured (nq, dim², npe)
        ne, nq, dim = group_elem.num_elements, hessian_q.shape[0], group_elem.dim
        hessian_q = hessian_q.reshape(nq, dim * dim, -1)

        # ∂²x_m/∂ξ_k∂ξ_l (ne, nq, dim², dim)
        coord_e = self.__get_frame_coord_e()
        ddx_e_q = FeArray.asfearray(hessian_q @ coord_e[:, None])
        # N,kl - ∂²x_m/∂ξ_k∂ξ_l N,m (ne, nq, dim², npe)
        hessian_e_q = FeArray.from_q(hessian_q, ne) - ddx_e_q @ dN_e_q
        # invJ_ak invJ_al (ne, nq, dim, dim²)
        invJ2_e_q = (invJ_e_q[..., None] * invJ_e_q[..., None, :]).reshape(
            ne, nq, dim, dim * dim
        )

        # N,aa = invJ_ak invJ_al (...)_kl
        return invJ2_e_q @ hessian_e_q

    def __get_hessian_ref(self, matrix_type: MatrixType) -> _types.FloatArray:
        """Reference second derivatives ``N,kl`` (nq, dim, dim, npe): pure ones from ``_shape_derivatives(2)``, mixed ones by a 5-point stencil on ``_shape_derivatives(1)``, exact on these ≤ quartic bases."""
        group_elem = self.__group_elem
        dim = group_elem.dim
        xi_q = group_elem.get_gauss(matrix_type).coord
        ddN_q = group_elem.get_shape_derivatives_ref(matrix_type, 2)  # (nq, dim, npe)

        hessian_q = np.zeros((ddN_q.shape[0], dim, dim, ddN_q.shape[2]))
        dN = group_elem._shape_derivatives(1)
        h = 0.5
        for d in range(dim):
            dN_s = [
                group_elem._eval_functions(dN, xi_q + s * h * np.eye(dim)[d])
                for s in (-2, -1, 1, 2)
            ]
            ddN_d = (dN_s[0] - 8 * dN_s[1] + 8 * dN_s[2] - dN_s[3]) / (12 * h)
            hessian_q[:, :, d] = ddN_d
            hessian_q[:, d, d] = ddN_q[:, d]

        return hessian_q

    # --------------------------------------------------------------------------------------------
    # Inverse map
    # --------------------------------------------------------------------------------------------

    def get_xi(
        self, coordinates_n: _types.NumberArray, elements_n: _types.IntArray
    ) -> _types.FloatArray:
        """(ξ, η, ζ) of each node in its element by inverse mapping, outside the reference element if the node is outside, inf if Newton fails; the closest point for a line or face in space."""

        group_elem = self.__group_elem
        dim, in_dim = group_elem.dim, group_elem.in_dim
        coordinates_n = np.asarray(coordinates_n, dtype=float)  # (nn, 3)
        nn = coordinates_n.shape[0]
        if dim == 0 or nn == 0:
            return np.zeros((nn, dim))

        x_n = coordinates_n[:, :in_dim]  # (nn, in_dim)
        invJ_e, b_e = self.__get_affine_inverse()
        affine_n = self.__elements_are_affine()[elements_n]
        iterative_n = ~affine_n

        # affine: ξ = (x - b) J⁻¹
        xi_n = np.empty((nn, dim))
        xi_n[affine_n] = np.einsum(
            "nd,ndk->nk",
            x_n[affine_n] - b_e[elements_n[affine_n]],
            invJ_e[elements_n[affine_n]],
        )
        if not iterative_n.any():
            return xi_n

        # iterative: Newton (Gauss-Newton in space) on x(ξ) = x, from the reference element's center
        # _i = per iterative node, inf where it does not converge
        elements_i = elements_n[iterative_n]
        x_i = x_n[iterative_n]  # (num_iterative_points, in_dim)
        num_iterative_points = x_i.shape[0]
        xi_i = np.tile(
            group_elem.get_local_coords().mean(0), (num_iterative_points, 1)
        )  # (num_iterative_points, dim)
        active_i = np.ones(num_iterative_points, dtype=bool)
        with np.errstate(all="ignore"):
            for _ in range(20):
                # _a = per active node
                nodes_a = np.flatnonzero(active_i)
                if nodes_a.size == 0:
                    break
                xi_a = xi_i[nodes_a]
                elements_a = elements_i[nodes_a]
                residual_a = (
                    self.get_physical_nodes(xi_a, elements_a)[:, :in_dim] - x_i[nodes_a]
                )
                # Jᵀ[d, k] = ∂x_d/∂ξ_k (Na, in_dim, dim)
                Jt_a = self.__get_physical_node_tangents(xi_a, elements_a)[
                    ..., :in_dim
                ].swapaxes(1, 2)
                delta_a = np.full_like(xi_a, np.inf)
                if dim == in_dim:
                    regular_a = np.isfinite(Jt_a).all((1, 2)) & (
                        np.abs(np.linalg.det(Jt_a)) > 0
                    )
                    # Jᵀ δ = -r
                    delta_a[regular_a] = np.linalg.solve(
                        Jt_a[regular_a], -residual_a[regular_a, :, None]
                    )[..., 0]
                else:
                    JJt_a = Jt_a.swapaxes(1, 2) @ Jt_a  # (Na, dim, dim)
                    regular_a = np.isfinite(JJt_a).all((1, 2)) & (
                        np.abs(np.linalg.det(JJt_a)) > 0
                    )
                    # δ = -(Jᵀ)⁺ r
                    delta_a[regular_a] = -(
                        np.linalg.pinv(Jt_a[regular_a]) @ residual_a[regular_a, :, None]
                    )[..., 0]
                xi_i[nodes_a] = xi_a + delta_a
                # stops once converged or diverged
                active_i[nodes_a] = ~(np.abs(delta_a).max(1) <= 1e-12)
                active_i[nodes_a[~np.isfinite(delta_a).all(1)]] = False
        xi_i[active_i | ~np.isfinite(xi_i).all(1)] = np.inf
        xi_n[iterative_n] = xi_i

        return xi_n
