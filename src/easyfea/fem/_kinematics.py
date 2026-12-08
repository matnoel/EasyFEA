# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Kinematics module: strain measures of a displacement on a group of elements."""

import numpy as np

from ._utils import MatrixType
from ._group_elem import _GroupElem
from ._fearray import FeArray, transpose, det
from . import _kelvin_mandel
from ..utilities import _types, _params
from ..utilities._cache import cache_computed_values


class Kinematics:
    """Displacement on a group of elements and its strain measures, each cached on first use."""

    @staticmethod
    def _check_format(group_elem: _GroupElem, u: _types.FloatArray) -> None:
        assert isinstance(group_elem, _GroupElem)
        nn = group_elem.num_nodes
        error_dim = "wrong displacement field dimension"
        assert isinstance(u, np.ndarray) and u.size % nn == 0, error_dim
        # values per node a displacement can have: beams on lines, a face may sit in 3D
        dpn = {1: (1, 2, 3, 6), 2: (2, 3), 3: (3,)}[group_elem.dim]
        assert u.size // nn in dpn, error_dim

    def __init__(
        self,
        group_elem: _GroupElem,
        displacement: _types.FloatArray,
        matrix_type: MatrixType = MatrixType.RIGI,
    ):
        """
        Kinematics — the displacement configuration at which a constitutive law is evaluated.

        Parameters
        ----------
        group_elem : _GroupElem
            group of elements
        displacement : _types.FloatArray
            displacement field in (xi,yi,zi,...,xn,yn,zn) format
        matrix_type : MatrixType, optional
            matrix type, by default MatrixType.RIGI
        """

        self._check_format(group_elem, displacement)

        self.__group_elem = group_elem
        self.__displacement = displacement
        self.__matrix_type = matrix_type

    @property
    def group_elem(self) -> _GroupElem:
        """group of elements."""
        return self.__group_elem

    @property
    def displacement(self) -> _types.FloatArray:
        """displacement field in (xi,yi,zi,...,xn,yn,zn) format."""
        return self.__displacement

    @property
    def matrix_type(self) -> MatrixType:
        """matrix type."""
        return self.__matrix_type

    @property
    def displacement_e_q(self) -> FeArray.FeArrayALike:
        """Element displacements of shape (ne, nq, npe*dpn), recomputed on each access."""
        group_elem = self.__group_elem
        dpn = self.__displacement.size // group_elem.num_nodes
        u_e = group_elem.locates_sol_e(self.__displacement, dpn)
        nq = group_elem.get_gauss(self.__matrix_type).num_quadrature_points
        return FeArray.from_e(u_e, nq)

    def _get_dims(
        self,
    ) -> tuple[int, int, int]:
        """return ne, nq, dim"""
        ne = self.__group_elem.num_elements
        dim = self.__displacement.size // self.__group_elem.num_nodes
        nq = self.__group_elem.get_shape_functions_ref(self.__matrix_type).shape[0]
        return (ne, nq, dim)

    def get_parameter(
        self,
        value: float | _types.FloatArray,
        tensor_shape: tuple[int, ...] = (),
    ) -> FeArray.FeArrayALike:
        """Model parameter at the integration points, ``(ne, nq, *tensor_shape)``: a 0-d scalar stays a float, else its lead is ``()``, ``(ne,)`` or ``(ne, nq)``."""
        ne, nq, _ = self._get_dims()
        return FeArray.broadcast(value, ne, nq, tensor_shape=tensor_shape)

    @cache_computed_values
    def compute_grad_u(self) -> FeArray.FeArrayALike:
        """Displacement gradient ``∇u`` at the Gauss points, padded to ``3×3``, shape ``(ne, nq, 3, 3)``."""
        return self.__group_elem.get_gradient(self.__displacement, self.__matrix_type)

    @cache_computed_values
    def compute_jacobian_matrix(self) -> FeArray.FeArrayALike:
        """Deformation gradient ``F(u) = I + ∇u`` at the Gauss points, padded to ``3×3``.

        Returns
        -------
        FeArray
            Layout depends on ``dim`` (unused off-diagonal terms are zero; missing diagonal terms stay at 1, so the result is always ``3×3``):

            ``dim == 1``:
            ```
            [ 1+dxux    0       0    ]
            [   0       1       0    ]
            [   0       0       1    ]
            ```

            ``dim == 2``:
            ```
            [ 1+dxux   dyux     0    ]
            [  dxuy   1+dyuy    0    ]
            [   0       0       1    ]
            ```

            ``dim == 3``:
            ```
            [ 1+dxux   dyux    dzux  ]
            [  dxuy   1+dyuy   dzuy  ]
            [  dxuz    dyuz   1+dzuz ]
            ```

            Shape: ``(ne, nq, 3, 3)``.
        """

        F_e_q = np.eye(3) + self.compute_grad_u()

        return F_e_q

    @cache_computed_values
    def compute_jacobian(self) -> FeArray.FeArrayALike:
        """Computes the deformation gradient J = det(F)

        Returns
        -------
        FeArray
            J_e_q of shape (ne, nq)
        """

        F_e_q = self.compute_jacobian_matrix()

        J_e_q = det(F_e_q)

        return J_e_q

    @cache_computed_values
    def compute_c(self) -> FeArray.FeArrayALike:
        """Right Cauchy-Green tensor ``C(u) = F(u)ᵀ · F(u)`` at the Gauss points, padded to ``3×3``.

        Returns
        -------
        FeArray
            Layout depends on ``dim`` (unused off-diagonal terms are zero; missing diagonal terms stay at 1, so the result is always ``3×3``):

            ``dim == 1``:
            ```
            [ cxx   0    0  ]
            [  0    1    0  ]
            [  0    0    1  ]
            ```

            ``dim == 2``:
            ```
            [ cxx  cxy   0  ]
            [ cyx  cyy   0  ]
            [  0    0    1  ]
            ```

            ``dim == 3``:
            ```
            [ cxx  cxy  cxz ]
            [ cyx  cyy  cyz ]
            [ czx  czy  czz ]
            ```

            Shape: ``(ne, nq, 3, 3)``.
        """

        F_e_q = self.compute_jacobian_matrix()

        C_e_q = transpose(F_e_q) @ F_e_q

        return C_e_q

    @cache_computed_values
    def _compute_c(self) -> list[FeArray.FeArrayALike]:
        """Computes the right Cauchy-Green tensor components C(u) = F(u)'.F(u) \n

        returns [cxx, cxy, cxz, cyx, cyy, cyz, czx, czy, czz]"""

        C_e_q = self.compute_c()
        vectC_e_q = np.reshape(C_e_q, (*C_e_q.shape[:2], -1))

        cxx, cxy, cxz, cyx, cyy, cyz, czx, czy, czz = [
            vectC_e_q[:, :, i] for i in range(9)
        ]

        return [cxx, cxy, cxz, cyx, cyy, cyz, czx, czy, czz]

    @cache_computed_values
    def compute_green_lagrange(self) -> FeArray.FeArrayALike:
        """Green-Lagrange strain ``E = 1/2 (C - I)`` at the Gauss points, padded to ``3×3``.

        Returns
        -------
        FeArray
            Layout depends on ``dim`` (unused components are zeroed so the result is always ``3×3``):

            ``dim == 1``:
            ```
            [ Exx   0    0  ]
            [  0    0    0  ]
            [  0    0    0  ]
            ```

            ``dim == 2``:
            ```
            [ Exx  Exy   0  ]
            [ Eyx  Eyy   0  ]
            [  0    0    0  ]
            ```

            ``dim == 3``:
            ```
            [ Exx  Exy  Exz ]
            [ Eyx  Eyy  Eyz ]
            [ Ezx  Ezy  Ezz ]
            ```

            Shape: ``(ne, nq, 3, 3)``.
        """

        C_e_q = self.compute_c()

        E_e_q = 1 / 2 * (C_e_q - np.eye(3))

        return E_e_q

    @cache_computed_values
    def compute_epsilon(self) -> FeArray.FeArrayALike:
        """Linearized strain ``ε = 1/2 (∇uᵀ + ∇u)`` in Kelvin-Mandel vector form at the Gauss points.

        Returns
        -------
        FeArray
            Layout depends on ``dim`` (off-diagonal components carry the Kelvin-Mandel ``√2`` factor):

            ``dim == 2``:
            ```
            [ εxx,  εyy,  √2·εxy ]
            ```
            Shape: ``(ne, nq, 3)``.

            ``dim == 3``:
            ```
            [ εxx,  εyy,  εzz,  √2·εyz,  √2·εxz,  √2·εxy ]
            ```
            Shape: ``(ne, nq, 6)``.
        """

        B_e_q = self.__group_elem.get_strain_matrix(self.__matrix_type)
        return B_e_q @ self.displacement_e_q

    def compute_epsilon_3d(self) -> FeArray.FeArrayALike:
        """``compute_epsilon`` as a (ne, nq, 6) Kelvin-Mandel vector, out-of-plane components 0."""
        return _kelvin_mandel.expand_vector(self.compute_epsilon(), self.dim)

    def compute_edot_vec(self, velocity: _types.FloatArray) -> FeArray.FeArrayALike:
        """Green–Lagrange strain rate Ė in Kelvin–Mandel vector form.

        Uses the identity::

            Ė = sym(Fᵀ · ∇v) = De(u) · flat(∇v)

        — the same kinematic operator :meth:`compute_de` that maps flat(∇u̇) to
        the small-strain rate also maps flat(∇v) to Ė_vec evaluated at the
        current u.

        Parameters
        ----------
        velocity : _types.FloatArray
            velocity field, same (xi, yi, zi, ...) layout as the displacement.

        Returns
        -------
        FeArray
            (ne, nq, nstrain) — nstrain = 3 in 2D, 6 in 3D.
        """
        ne, nq, dim = self._get_dims()
        De_e_q = self.compute_de()
        grad_v_e_q = self.__group_elem.get_gradient(velocity, self.__matrix_type)[
            ..., :dim, :dim
        ]
        grad_v_flat = np.reshape(grad_v_e_q, (ne, nq, -1))
        return De_e_q @ grad_v_flat

    def __build_de(self, G_e_q: FeArray.FeArrayALike) -> FeArray.FeArrayALike:
        r"""Builds the operator mapping ``flat(δ∇)`` → ``sym(Gᵀ·δ∇)`` in Kelvin-Mandel vector form, from a ``(ne, nq, 3, 3)`` matrix field ``G``.

        Backs both :meth:`compute_de` (``G = F = I + ∇u``, so ``De·flat(∇v) = sym(Fᵀ∇v) = Ė``) and :meth:`compute_deta` (``G = ∇v``, so ``Deta·flat(∇δu) = sym(∇vᵀ∇δu) = ∂Ė``): the two operators differ only in which matrix plays the role of ``G``.

        With ``c = 1/√2`` (Kelvin-Mandel scaling on shear rows) and ``Gij = G[i, j]`` the row ``r`` holds the components of ``G`` so that row ``r`` · ``flat(δ∇)`` is the ``r``-th Kelvin-Mandel component of ``sym(Gᵀ·δ∇)``. Shape: ``(ne, nq, 3, 4)`` in 2D, ``(ne, nq, 6, 9)`` in 3D.
        """
        ne, nq, dim = self._get_dims()
        assert dim in [2, 3]

        # Built on a plain ndarray, filled per strain row over *all* Gauss points
        # at once (no Python `for p` loop), then wrapped as a FeArray. `Add`
        # assigns each row's columns; the 0 placeholders are skipped (D stays 0).
        G = np.asarray(G_e_q)  # (ne, nq, 3, 3) — avoids per-entry FeArray cost
        D_e_q = np.zeros((ne, nq, 3, 4) if dim == 2 else (ne, nq, 6, 9))

        def add(line: int, values: list, coef=1.0):
            for column, value in enumerate(values):
                if not np.isscalar(value):  # 0 placeholder -> slot already 0
                    D_e_q[:, :, line, column] = value * coef

        cM = 2 ** (-1 / 2)

        if dim == 2:
            g00, g01 = (G[:, :, 0, i] for i in range(2))
            g10, g11 = (G[:, :, 1, i] for i in range(2))

            add(0, [g00, 0, g10, 0])  # xx
            add(1, [0, g01, 0, g11])  # yy
            add(2, [g01, g00, g11, g10], cM)  # √2·xy

        else:
            g00, g01, g02 = (G[:, :, 0, i] for i in range(3))
            g10, g11, g12 = (G[:, :, 1, i] for i in range(3))
            g20, g21, g22 = (G[:, :, 2, i] for i in range(3))

            add(0, [g00, 0, 0, g10, 0, 0, g20, 0, 0])  # xx
            add(1, [0, g01, 0, 0, g11, 0, 0, g21, 0])  # yy
            add(2, [0, 0, g02, 0, 0, g12, 0, 0, g22])  # zz
            add(3, [0, g02, g01, 0, g12, g11, 0, g22, g21], cM)  # √2·yz
            add(4, [g02, 0, g00, g12, 0, g10, g22, 0, g20], cM)  # √2·xz
            add(5, [g01, g00, 0, g11, g10, 0, g21, g20, 0], cM)  # √2·xy

        return FeArray.asfearray(D_e_q)

    @cache_computed_values
    def compute_de(self) -> FeArray.FeArrayALike:
        """Kinematic operator such that ``Ė_vec = De(u) · flat(∇v)`` where ``Ė_vec`` is the Green-Lagrange strain rate in **Kelvin-Mandel** vector form.

        It is ``__build_de`` with ``G = F = I + ∇u`` the deformation gradient (so ``De · flat(∇v) = sym(Fᵀ∇v) = Ė``).

        With ``c = 1/√2`` (Kelvin-Mandel scaling on shear rows):

        2D — 3 strain components ``(Ėxx, Ėyy, √2·Ėxy)``, columns index ``flat(∇v) = [dxux, dyux, dxuy, dyuy]``:
        ```
        [ 1+dxux       0         dxuy         0      ]
        [    0       dyux         0        1+dyuy    ]
        [ c·dyux  c·(1+dxux)  c·(1+dyuy)   c·dxuy   ]
        ```

        3D — 6 strain components ``(Ėxx, Ėyy, Ėzz, √2·Ėyz, √2·Ėxz, √2·Ėxy)``, columns index ``flat(∇v) = [dxux, dyux, dzux, dxuy, dyuy, dzuy, dxuz, dyuz, dzuz]``:
        ```
        [ 1+dxux      0          0         dxuy        0          0          dxuz        0          0      ]
        [    0      dyux         0           0       1+dyuy       0            0        dyuz        0      ]
        [    0        0        dzux          0          0        dzuy          0          0       1+dzuz   ]
        [    0    c·dzux     c·dyux          0       c·dzuy   c·(1+dyuy)       0     c·(1+dzuz)  c·dyuz   ]
        [ c·dzux     0      c·(1+dxux)   c·dzuy        0       c·dxuy     c·(1+dzuz)     0       c·dxuz   ]
        [ c·dyux c·(1+dxux)    0       c·(1+dyuy)   c·dxuy       0          c·dyuz     c·dxuz        0    ]
        ```

        Shape: ``(ne, nq, 3, 4)`` in 2D, ``(ne, nq, 6, 9)`` in 3D.
        """
        return self.__build_de(self.compute_jacobian_matrix())

    def compute_deta(self, velocity: _types.FloatArray) -> FeArray.FeArrayALike:
        r"""Configuration derivative of the Green-Lagrange strain rate.

        Returns the operator Deta such that ∂Ė_vec = Deta · flat(∇δu) at fixed
        velocity, built from::

            Ė_vec = De(u) · flat(∇v) = sym(Fᵀ∇v)        (bilinear in ∇u, ∇v)
            ∂Ė/∂(∇u) = sym(∇vᵀ∇δu) = __build_de(G = ∇v)

        i.e. the same builder as :meth:`compute_de` with ∇v in place of F. It
        feeds the material-like piece η · Bᵀ · (Deta · grad) of the viscous
        configuration tangent (Kgeo) returned by
        :func:`operators.nonlinear.kelvin_voigt_damping`.

        Parameters
        ----------
        velocity : _types.FloatArray
            velocity field, same (xi, yi, zi, ...) layout as the displacement.

        Returns
        -------
        FeArray
            (ne, nq, 3, 4) in 2D, (ne, nq, 6, 9) in 3D — same layout as
            :meth:`compute_de`.
        """
        grad_v_e_q = self.__group_elem.get_gradient(velocity, self.__matrix_type)
        return self.__build_de(grad_v_e_q)

    # --------------------------------------------------------------------------
    # Compute invariants
    # --------------------------------------------------------------------------

    @property
    def dim(self) -> int:
        """Displacement dimension."""
        return self._get_dims()[2]

    # -------------------------------------
    # Compute I1
    # -------------------------------------

    @cache_computed_values
    def compute_i1(self) -> FeArray.FeArrayALike:
        """Computes I1(u)

        Returns
        -------
        FeArray
            I1_e_q of shape (ne, nq)
        """

        cxx, _, _, _, cyy, _, _, _, czz = self._compute_c()

        I1_e_q = cxx + cyy + czz

        return I1_e_q

    def compute_dI1dC(self) -> FeArray.FeArrayALike:
        """Computes dI1dC(u)

        Returns
        -------
        FeArray
            dI1dC of shape (d), where `d = 1, 3, 6` depending on whether the solution dimension is `1D`, `2D`, or `3D`.
        """

        dI1dC = np.array([1, 1, 1, 0, 0, 0])

        ne, nq = self._get_dims()[:2]
        return _kelvin_mandel.reduce_vector(
            FeArray.broadcast(dI1dC, ne, nq, tensor_shape=dI1dC.shape), self.dim
        )

    def compute_d2I1dC(self) -> FeArray.FeArrayALike:
        """Computes d2I1dC(u)

        Returns
        -------
        FeArray
            d2I1dC of shape (d, d), where `d = 1, 3, 6` depending on whether the solution dimension is `1D`, `2D`, or `3D`.
        """

        return _kelvin_mandel.reduce_matrix(FeArray.zeros(1, 1, 6, 6), self.dim)

    # -------------------------------------
    # Compute I2
    # -------------------------------------

    @cache_computed_values
    def compute_i2(self) -> FeArray.FeArrayALike:
        """Computes I2(u)

        Returns
        -------
        FeArray
            I2_e_q of shape (ne, nq)
        """

        cxx, cxy, cxz, _, cyy, cyz, _, _, czz = self._compute_c()

        I2_e_q = cxx * cyy + cyy * czz + cxx * czz - cxy**2 - cyz**2 - cxz**2

        return I2_e_q

    @cache_computed_values
    def compute_dI2dC(self) -> FeArray.FeArrayALike:
        """Computes dI2dC(u)

        Returns
        -------
        FeArray
            dI2dC_e_q of shape (ne, nq, d), where `d = 1, 3, 6` depending on whether the solution dimension is `1D`, `2D`, or `3D`.
        """

        ne, nq, _ = self._get_dims()

        cxx, cxy, cxz, _, cyy, cyz, _, _, czz = self._compute_c()

        dI2dC_e_q = FeArray.zeros(ne, nq, 6, dtype=float)

        coef = -_kelvin_mandel.R2

        dI2dC_e_q[:, :, 0] = cyy + czz
        dI2dC_e_q[:, :, 1] = cxx + czz
        dI2dC_e_q[:, :, 2] = cxx + cyy
        dI2dC_e_q[:, :, 3] = coef * cyz
        dI2dC_e_q[:, :, 4] = coef * cxz
        dI2dC_e_q[:, :, 5] = coef * cxy

        return _kelvin_mandel.reduce_vector(dI2dC_e_q, self.dim)

    def compute_d2I2dC(self) -> FeArray.FeArrayALike:
        """Computes d2I2dC(u)

        Returns
        -------
        FeArray
            d2I2dC of shape (d, d), where `d = 1, 3, 6` depending on whether the solution dimension is `1D`, `2D`, or `3D`.
        """

        d2I2dC = np.array(
            [
                [0, 1, 1, 0, 0, 0],
                [1, 0, 1, 0, 0, 0],
                [1, 1, 0, 0, 0, 0],
                [0, 0, 0, -1, 0, 0],
                [0, 0, 0, 0, -1, 0],
                [0, 0, 0, 0, 0, -1],
            ]
        )

        ne, nq = self._get_dims()[:2]
        return _kelvin_mandel.reduce_matrix(
            FeArray.broadcast(d2I2dC, ne, nq, tensor_shape=d2I2dC.shape), self.dim
        )

    # -------------------------------------
    # Compute I3
    # -------------------------------------

    @cache_computed_values
    def compute_i3(self) -> FeArray.FeArrayALike:
        """Computes I3(u)

        Returns
        -------
        FeArray
            I3_e_q of shape (ne, nq)
        """

        cxx, cxy, cxz, _, cyy, cyz, _, _, czz = self._compute_c()

        I3_e_q = (
            cxx * cyy * czz
            - cxx * cyz**2
            - cxy**2 * czz
            + 2 * cxy * cxz * cyz
            - cxz**2 * cyy
        )

        return I3_e_q

    @cache_computed_values
    def compute_dI3dC(self) -> FeArray.FeArrayALike:
        """Computes dI3dC(u)

        Returns
        -------
        FeArray
            dI3dC_e_q of shape (ne, nq, d), where `d = 1, 3, 6` depending on whether the solution dimension is `1D`, `2D`, or `3D`.
        """

        cxx, cxy, cxz, _, cyy, cyz, _, _, czz = self._compute_c()

        ne, nq, _ = self._get_dims()

        dI3dC_e_q = FeArray.zeros(ne, nq, 6)

        coef = _kelvin_mandel.R2

        dI3dC_e_q[:, :, 0] = cyy * czz - cyz**2
        dI3dC_e_q[:, :, 1] = cxx * czz - cxz**2
        dI3dC_e_q[:, :, 2] = cxx * cyy - cxy**2
        dI3dC_e_q[:, :, 3] = coef * (-cxx * cyz + cxy * cxz)
        dI3dC_e_q[:, :, 4] = coef * (cxy * cyz - cxz * cyy)
        dI3dC_e_q[:, :, 5] = coef * (-cxy * czz + cxz * cyz)

        return _kelvin_mandel.reduce_vector(dI3dC_e_q, self.dim)

    @cache_computed_values
    def compute_d2I3dC(self) -> FeArray.FeArrayALike:
        """Computes d2I3dC(u)

        Returns
        -------
        FeArray
            d2I3dC_e_q of shape (ne, nq, d, d), where `d = 1, 3, 6` depending on whether the solution dimension is `1D`, `2D`, or `3D`.
        """

        cxx, cxy, cxz, _, cyy, cyz, _, _, czz = self._compute_c()

        ne, nq, _ = self._get_dims()

        d2I3dC_e_q = FeArray.zeros(ne, nq, 6, 6)

        d2I3dC_e_q[:, :, 0, 1] = d2I3dC_e_q[:, :, 1, 0] = czz
        d2I3dC_e_q[:, :, 0, 2] = d2I3dC_e_q[:, :, 2, 0] = cyy
        d2I3dC_e_q[:, :, 1, 2] = d2I3dC_e_q[:, :, 2, 1] = cxx

        c = -_kelvin_mandel.R2
        d2I3dC_e_q[:, :, 0, 3] = d2I3dC_e_q[:, :, 3, 0] = c * cyz
        d2I3dC_e_q[:, :, 1, 4] = d2I3dC_e_q[:, :, 4, 1] = c * cxz
        d2I3dC_e_q[:, :, 2, 5] = d2I3dC_e_q[:, :, 5, 2] = c * cxy

        d2I3dC_e_q[:, :, 3, 3] = -cxx
        d2I3dC_e_q[:, :, 4, 4] = -cyy
        d2I3dC_e_q[:, :, 5, 5] = -czz

        d2I3dC_e_q[:, :, 3, 4] = d2I3dC_e_q[:, :, 4, 3] = cxy
        d2I3dC_e_q[:, :, 3, 5] = d2I3dC_e_q[:, :, 5, 3] = cxz
        d2I3dC_e_q[:, :, 4, 5] = d2I3dC_e_q[:, :, 5, 4] = cyz

        return _kelvin_mandel.reduce_matrix(d2I3dC_e_q, self.dim)

    # -------------------------------------
    # Compute Anisotropic Invariants
    # -------------------------------------

    def _get_normalized_components(
        self, T: _types.FloatArray
    ) -> tuple[FeArray.FeArrayALike, FeArray.FeArrayALike, FeArray.FeArrayALike]:
        """Unpack a **unit** direction into per-Gauss components (Tx, Ty, Tz).

        The direction must already be normalized: fiber/sheet directions are
        normalized once when the material is built (see :class:`HolzapfelOgden`),
        so there is no per-call ``T/||T||`` here — only the component split, with
        the entries above ``dim`` zeroed.
        """
        _params._check_is_vector(T)
        _, nq, dim = self._get_dims()
        if isinstance(T, FeArray) and T.ndim == 3 and T.shape[1] != nq:
            raise ValueError(
                f"The direction is given at {T.shape[1]} points per element, the term integrates at {nq}: "
                "sample it at the integration rule of the field's space, `space.get_rule(space.get_list_group_elem()[0], matrix_type)`."
            )
        T = self.get_parameter(T, tensor_shape=(3,)).astype(float)

        Tx, Ty, Tz = T[..., 0], T[..., 1], T[..., 2]

        if dim == 1:
            Ty = Tz = 0
        elif dim == 2:
            Tz = 0

        return Tx, Ty, Tz

    def _compute_anisotropic_invariants(
        self, T1: _types.FloatArray, T2: _types.FloatArray
    ):

        cxx, cxy, cxz, _, cyy, cyz, _, _, czz = self._compute_c()

        T1x, T1y, T1z = self._get_normalized_components(T1)
        T2x, T2y, T2z = self._get_normalized_components(T2)

        value = (
            T1x * T2x * cxx
            + T1x * T2y * cxy
            + T1x * T2z * cxz
            + T1y * T2x * cxy
            + T1y * T2y * cyy
            + T1y * T2z * cyz
            + T1z * T2x * cxz
            + T1z * T2y * cyz
            + T1z * T2z * czz
        )

        return value

    def _compute_anisotropic_invariants_first_derivatives(
        self, T1: _types.FloatArray, T2: _types.FloatArray
    ):

        T1x, T1y, T1z = self._get_normalized_components(T1)
        T2x, T2y, T2z = self._get_normalized_components(T2)

        ne, nq = T1x.shape
        first_derivatives = FeArray.zeros(ne, nq, 6)

        coef = _kelvin_mandel.R2 / 2

        first_derivatives[:, :, 0] = T1x * T2x
        first_derivatives[:, :, 1] = T1y * T2y
        first_derivatives[:, :, 2] = T1z * T2z
        first_derivatives[:, :, 3] = coef * (T1y * T2z + T1z * T2y)
        first_derivatives[:, :, 4] = coef * (T1x * T2z + T1z * T2x)
        first_derivatives[:, :, 5] = coef * (T1x * T2y + T1y * T2x)

        return _kelvin_mandel.reduce_vector(first_derivatives, self.dim)

    # -------------------------------------
    # Compute I4
    # -------------------------------------
    # compute_i4, compute_i6, and compute_i8 are not cacheable,
    # because the given numpy arrays are not hashable.
    def compute_i4(
        self,
        T: _types.FloatArray,
    ) -> FeArray.FeArrayALike:
        """Computes I4(u)

        Parameters
        ----------
        T : _types.FloatArray
            direction(s)

        Returns
        -------
        FeArray
            I4_e_q of shape (ne, nq)
        """

        return self._compute_anisotropic_invariants(T, T)

    def compute_dI4dC(self, T: _types.FloatArray) -> FeArray.FeArrayALike:
        """Computes dI4dC(u)

        Parameters
        ----------
        T : _types.FloatArray
            direction(s)

        Returns
        -------
        FeArray
            dI4dC_e_q of shape (ne, nq, d), where `d = 1, 3, 6` depending on whether the solution dimension is `1D`, `2D`, or `3D`.
        """

        return self._compute_anisotropic_invariants_first_derivatives(T, T)

    def compute_d2I4dC(self) -> FeArray.FeArrayALike:
        """Computes d2I4dC(u)

        Returns
        -------
        FeArray
            d2I4dC of shape (d, d), where `d = 1, 3, 6` depending on whether the solution dimension is `1D`, `2D`, or `3D`.
        """

        return _kelvin_mandel.reduce_matrix(FeArray.zeros(1, 1, 6, 6), self.dim)

    # -------------------------------------
    # Compute I6
    # -------------------------------------
    def compute_i6(
        self,
        T: _types.FloatArray,
    ) -> FeArray.FeArrayALike:
        """Computes I6(u)

        Parameters
        ----------
        T : _types.FloatArray
            direction(s)

        Returns
        -------
        FeArray
            I6_e_q of shape (ne, nq)
        """

        return self._compute_anisotropic_invariants(T, T)

    def compute_dI6dC(self, T: _types.FloatArray) -> FeArray.FeArrayALike:
        """Computes dI6dC(u)

        Parameters
        ----------
        T : _types.FloatArray
            direction(s)

        Returns
        -------
        FeArray
            dI6dC_e_q of shape (ne, nq, d), where `d = 1, 3, 6` depending on whether the solution dimension is `1D`, `2D`, or `3D`.
        """

        return self.compute_dI4dC(T)

    def compute_d2I6dC(self) -> FeArray.FeArrayALike:
        """Computes d2I6dC(u)

        Returns
        -------
        FeArray
            d2I6dC of shape (d, d), where `d = 1, 3, 6` depending on whether the solution dimension is `1D`, `2D`, or `3D`.
        """

        return self.compute_d2I4dC()

    # -------------------------------------
    # Compute I8
    # -------------------------------------
    def compute_i8(
        self,
        T1: _types.FloatArray,
        T2: _types.FloatArray,
    ) -> FeArray.FeArrayALike:
        """Computes I8(u)

        Parameters
        ----------
        T1 : _types.FloatArray
            direction(s) 1
        T2 : _types.FloatArray
            direction(s) 2

        Returns
        -------
        FeArray
            I8_e_q of shape (ne, nq)
        """

        return self._compute_anisotropic_invariants(T1, T2)

    def compute_dI8dC(
        self, T1: _types.FloatArray, T2: _types.FloatArray
    ) -> FeArray.FeArrayALike:
        """Computes dI8dC(u)

        Parameters
        ----------
        T1 : _types.FloatArray
            direction(s) 1
        T2 : _types.FloatArray
            direction(s) 2

        Returns
        -------
        FeArray
            dI8dC_e_q of shape (ne, nq, d), where `d = 1, 3, 6` depending on whether the solution dimension is `1D`, `2D`, or `3D`.
        """

        return self._compute_anisotropic_invariants_first_derivatives(T1, T2)

    def compute_d2I8dC(self) -> FeArray.FeArrayALike:
        """Computes d2I8dC(u)

        Returns
        -------
        FeArray
            d2I8dC of shape (d, d), where `d = 1, 3, 6` depending on whether the solution dimension is `1D`, `2D`, or `3D`.
        """

        return self.compute_d2I4dC()


class _Kinematics3D(Kinematics):
    """A kinematics whose C derivatives keep their 6 Kelvin components, zz included; below 3D C is padded with ``czz = 1`` (plane strain), fibres stay in the solution dimension. ``compute_epsilon_3d`` does not apply."""

    @property
    def dim(self) -> int:
        return 3
