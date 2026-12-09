# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from typing import TYPE_CHECKING

import numpy as np

from .._fearray import FeArray, tensor_prod
from .._utils import MatrixType
from .._kelvin_mandel import vector_to_matrix
from .._kinematics import Kinematics

if TYPE_CHECKING:
    from .._group_elem import _GroupElem
    from ...models.hyperelastic._laws import _Hyperelastic


# ----------------------------------------------------------------------------
# Shared block-assembly kinematics
# ----------------------------------------------------------------------------
# These helpers back both the hyperelastic and Kelvin–Voigt operators: the block gradient / strain-displacement operator and the geometric-tangent stress block are the same machinery regardless of which stress drives them.


from ._utils import compute_einsum

_BLOCK_GRAD_B_ATTR = "_block_grad_B_cache"


def __block_grad_b(
    kinematics: "Kinematics",
) -> tuple["FeArray", "FeArray"]:
    """Block gradient operator ``grad`` and ``B = De(u)·grad``.

    ``grad`` maps nodal dofs (laid out ``xi,yi,zi,...,xn,yn,zn``) to the flat displacement gradient; ``B`` is the nonlinear (Green-Lagrange) strain- displacement operator. Shared by :func:`second_piola_kirchhoff_stress_tensor` and :func:`kelvin_voigt_damping`.

    Within one assembly the same ``kinematics`` is handed to both operators, so the
    result is memoized **on the kinematics object** (not in any module-level
    container): the cache lives and dies with that transient kinematics, which both
    avoids rebuilding the identical ``grad``/``B`` twice and cannot accumulate.
    """
    cached = getattr(kinematics, _BLOCK_GRAD_B_ATTR, None)
    if cached is not None:
        return cached

    group_elem = kinematics.group_elem
    matrix_type = kinematics.matrix_type
    dN_e_q = group_elem.get_shape_derivatives(matrix_type, 1)
    De_e_q = kinematics.compute_de()

    ne, nq = dN_e_q.shape[:2]
    npe = group_elem.num_nodes_per_element
    dim = group_elem.dim
    n_cols = De_e_q.shape[-1]  # = dim², the flat-grad dimension

    grad_e_q = FeArray.zeros(ne, nq, n_cols, dim * npe)
    rows = np.arange(n_cols).reshape((dim, dim))
    cols = np.arange(dim * npe).reshape(npe, dim).T
    for i in range(dim):
        grad_e_q._assemble(rows[i], cols[i], value=dN_e_q)

    B_e_q = De_e_q @ grad_e_q
    result = (grad_e_q, B_e_q)
    setattr(kinematics, _BLOCK_GRAD_B_ATTR, result)
    return result


def __add_geometric_tangent(
    K_e: np.ndarray,
    wj_e_q: FeArray.FeArrayALike,
    kinematics: "Kinematics",
    dWde_e_q: FeArray.FeArrayALike,
) -> None:
    r"""Adds the geometric tangent ``∫ gradᵀ · Sig · grad dΩ`` to `K_e` in place, block-diagonal since ``Sig = I_dim ⊗ dWde``."""
    group_elem = kinematics.group_elem
    dim = group_elem.dim
    sig_e_q = vector_to_matrix(dWde_e_q)  # (ne, nq, dim, dim)
    dN_e_q = group_elem.get_shape_derivatives(
        kinematics.matrix_type, 1
    )  # (ne, nq, dim, npe)
    g_e = compute_einsum("eq,eqab,eqac,eqcd->ebd", wj_e_q, dN_e_q, sig_e_q, dN_e_q)
    for j in range(dim):
        K_e[:, j::dim, j::dim] += g_e


def __second_piola_block(
    wj_e_q: FeArray.FeArrayALike,
    kinematics: "Kinematics",
    dWde_e_q: FeArray.FeArrayALike,
    d2Wde_e_q: FeArray.FeArrayALike,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Residual and material+geometric d2Wde for a Kelvin-Mandel dWde / d2Wde sampled at ``kinematics`` — the shared core of the hyperelastic dWde operators::

        R_e     = ∫ Bᵀ · dWde dΩ
        K_block = ∫ Bᵀ · d2Wde · B dΩ  +  ∫ gradᵀ (I ⊗ dWde) grad dΩ

    Both in ``(xi,yi,zi,...,xn,yn,zn)``.
    """
    _, B_e_q = __block_grad_b(kinematics)
    K_e = compute_einsum(
        "eq,eqji,eqjk,eqkl->eil",
        wj_e_q,
        B_e_q,
        d2Wde_e_q,
        B_e_q,
    )
    __add_geometric_tangent(K_e, wj_e_q, kinematics, dWde_e_q)
    residual_e = compute_einsum("eq,eqi,eqij->ej", wj_e_q, dWde_e_q, B_e_q)
    return K_e, residual_e


def second_piola_kirchhoff_stress_tensor(
    material: "_Hyperelastic",
    kinematics: "Kinematics",
) -> tuple[np.ndarray, np.ndarray]:
    """Tangent and residual for a hyperelastic constitutive law.

    Returns ``(K_e, R_e)`` in ``(xi,yi,zi,...,xn,yn,zn)``.

    The operator pulls

    - ``De_e_q`` from ``kinematics.compute_de()`` — kinematic operator,
    - ``dWde_e_q`` from ``material.compute_dWde(kinematics)`` — PK2 in Kelvin-Mandel vector form (strictly ``∂W/∂e``; the non-conservative stresses have their own operators),
    - ``d2Wde_e_q`` from ``material.compute_d2Wde(kinematics)`` — consistent tangent in Kelvin-Mandel matrix form,

    and assembles::

        B_e_q  = De · grad                       (strain-displacement)
        Sig_e_q = block(P(dWde_e_q))            (geometric tangent kernel)

        K_e = ∫ Bᵀ · d2Wde · B dΩ  +  ∫ gradᵀ · Sig · grad dΩ
        R_e = ∫ Bᵀ · dWde dΩ

    where ``P(·)`` is the Kelvin-Mandel vector → symmetric matrix projection.

    Parameters
    ----------
    material
        Hyperelastic constitutive law — supplies ``compute_dWde(kinematics)`` and ``compute_d2Wde(kinematics)``.
    kinematics
        Hyperelastic kinematics — owns the mesh and the current displacement.

    Returns
    -------
    A_e : ndarray of shape ``(ne, npe·dim, npe·dim)``
        Consistent tangent — sum of the linear (material) and nonlinear (geometric) pieces.
    r_e : ndarray of shape ``(ne, npe·dim)``
        Internal residual force.
    """

    group_elem = kinematics.group_elem
    matrix_type = kinematics.matrix_type
    wj_e_q = group_elem.get_weighted_jacobian(matrix_type)

    return __second_piola_block(
        wj_e_q,
        kinematics,
        material.compute_dWde(kinematics),
        material.compute_d2Wde(kinematics),
    )


def active_stress_tensor(
    material: "_Hyperelastic",
    kinematics: "Kinematics",
) -> tuple[np.ndarray, np.ndarray]:
    r"""Active-stress contributions ``(Kgeo_e, R_e)`` for the fiber stress :math:`\Sigma_{act} = \tau \, \hat{T} \otimes \hat{T}`.

    A contractile stress of magnitude ``τ`` (``material.active_stress``) along the unit fiber direction ``T̂``, typical of cardiac mechanics. It is **not** a derivative of the stored energy ``W``, so it is assembled here instead of being folded into ``material.compute_dWde`` — the same separation Kelvin–Voigt viscosity gets in :func:`kelvin_voigt_damping`, and for the same reason: it keeps ``compute_dWde == ∂(compute_strain_energy)/∂e``, which every energy-based algorithm relies on.

    Since ``Σ_act`` is independent of ``e`` there is **no material tangent**; it does however stiffen the structure geometrically::

        R_e    = ∫ Bᵀ · Σ_act dΩ                    internal force
        Kgeo_e = ∫ gradᵀ (I ⊗ Σ_act) grad dΩ        = ∂R_e/∂u

    The simulation adds both to the elastic ``K_e`` / residual, so ``Kgeo_e`` rides ``coefK`` exactly like the elastic geometric tangent.

    Parameters
    ----------
    material
        Hyperelastic constitutive law — supplies ``active_stress`` and ``compute_active_stress(kinematics)``.
    kinematics
        Hyperelastic kinematics at the evaluation point of the time scheme (the midpoint kinematics ``ū`` for :class:`~easyfea.time_schemes.hyperbolic.Midpoint`), owning the mesh and that displacement.

    Returns
    -------
    tuple
        ``(None, None)`` when ``material.active_stress`` is nowhere non-zero. Otherwise ``Kgeo_e`` of shape ``(ne, npe·dim, npe·dim)`` and ``R_e`` of shape ``(ne, npe·dim)``, in ``(xi, yi, zi, ..., xn, yn, zn)``.
    """
    # `np.all` rather than `== 0.0`: the magnitude may be an (ne, nq) field, and a partly-active
    # body still has to be assembled
    if np.all(material.active_stress == 0.0):
        return None, None  # type: ignore [return-value]

    group_elem = kinematics.group_elem
    wj_e_q = group_elem.get_weighted_jacobian(kinematics.matrix_type)
    ndof = group_elem.num_nodes_per_element * group_elem.dim

    sig_e_q = material.compute_active_stress(kinematics)

    _, B_e_q = __block_grad_b(kinematics)
    R_e = compute_einsum("eq,eqi,eqij->ej", wj_e_q, sig_e_q, B_e_q)
    K_e = np.zeros((group_elem.num_elements, ndof, ndof))
    __add_geometric_tangent(K_e, wj_e_q, kinematics, sig_e_q)

    return K_e, R_e


def mixed_incompressibility(
    kinematics: "Kinematics",
    p_group_elem: "_GroupElem",
    p_n: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r"""Tangents and residuals of the constraint ``∫ p (1 - J) dΩ`` of an incompressible u/p formulation.

    With p > 0 in compression and ``S_p = -p J C⁻¹``::

        K_uu = -∫ Bᵀ p ∂²J/∂E² B dΩ  +  ∫ gradᵀ (I ⊗ S_p) grad dΩ
        R_u  = ∫ Bᵀ S_p dΩ
        K_up = -∫ Bᵀ ∂J/∂E N_p dΩ
        K_pu = K_upᵀ
        R_p  = ∫ N_pᵀ (1 - J) dΩ

    ``kinematics`` at an explicit rule, ``MatrixType.order(n)``, both groups share; ``p_n`` by node id of ``p_group_elem``; returns ``(K_uu, R_u, K_up, K_pu, R_p)``, u's DOFs in ``(xi, yi, zi, ..., xn, yn, zn)``, p's in ``p_group_elem``'s node order.
    """
    group_elem = kinematics.group_elem
    matrix_type = kinematics.matrix_type
    wj_e_q = group_elem.get_weighted_jacobian(matrix_type)
    N_q = p_group_elem.get_shape_functions_ref(matrix_type)[:, 0]
    if N_q.shape[0] != wj_e_q.shape[1]:
        raise ValueError(
            f"p's {p_group_elem.elem_type} has {N_q.shape[0]} points at "
            f"{matrix_type}, u's {group_elem.elem_type} {wj_e_q.shape[1]}: build the "
            "kinematics at an explicit rule, MatrixType.order(n), that both share."
        )

    J_e_q = kinematics.compute_jacobian()
    # ∂J/∂I3 = 1/(2J), ∂I3/∂E = 2 ∂I3/∂C
    dJdE_e_q = kinematics.compute_dI3dC() / J_e_q
    d2JdE_e_q = (
        2 * kinematics.compute_d2I3dC() - tensor_prod(dJdE_e_q, dJdE_e_q)
    ) / J_e_q
    p_e_q = p_group_elem.interpolate_at_quadrature_points(p_n, matrix_type)

    K_uu, R_u = __second_piola_block(
        wj_e_q, kinematics, -p_e_q * dJdE_e_q, -p_e_q * d2JdE_e_q
    )

    _, B_e_q = __block_grad_b(kinematics)
    K_up = -compute_einsum(
        "eq,eqji,eqj,qk->eik",
        wj_e_q,
        B_e_q,
        dJdE_e_q,
        N_q,
    )
    R_p = compute_einsum("eq,eq,qk->ek", wj_e_q, 1 - J_e_q, N_q)
    return K_uu, R_u, K_up, K_up.transpose(0, 2, 1), R_p


def kelvin_voigt_damping(
    material: "_Hyperelastic",
    kinematics: "Kinematics",
    velocity: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Kelvin–Voigt viscous element contributions (Kgeo_e, R_e, C_e) for the
    large-strain viscous force F_visco(u) = C(u)·v, with Σ_visco = η·Ė
    (Green-Lagrange strain rate of velocity) and B = De(u)·grad.

    Ordered ``(tangent, residual, extra)`` like the rest of this module.

    - Kgeo_e — the configuration tangent ∂(C·v)/∂u at fixed velocity (geometric
      stiffening from Σ_visco plus the ∂Ė/∂u term); the simulation adds it to
      K_e so it rides coefK.
    - R_e = η · ∫ Bᵀ Ė dΩ — the viscous residual, which the simulation
      subtracts from F_e.
    - C_e = η · ∫ Bᵀ B dΩ — the damping matrix; the simulation puts it
      in slot 2 of (K, C, M, F), where it rides the coefC·C tangent.

    Parameters
    ----------
    material
        Hyperelastic constitutive law — supplies the viscosity eta.
    kinematics
        Hyperelastic kinematics — owns the mesh and the current displacement.
    velocity
        Velocity field (same (xi, yi, zi, ...) layout as the displacement), or
        None for a quasi-static evaluation.

    Returns
    -------
    tuple
        (None, None, None) when material.eta == 0 or velocity is None. Kgeo_e and C_e
        are (ne, npe·dim, npe·dim) and R_e is (ne, npe·dim), all in
        (xi, yi, zi, ..., xn, yn, zn).
    """
    if material.eta == 0.0 or velocity is None:
        return None, None, None  # type: ignore [return-value]

    group_elem = kinematics.group_elem
    matrix_type = kinematics.matrix_type
    wj_e_q = group_elem.get_weighted_jacobian(matrix_type)

    grad_e_q, B_e_q = __block_grad_b(kinematics)
    beta_e_q = kinematics.compute_deta(velocity) @ grad_e_q
    sig_e_q = material.eta * kinematics.compute_edot_vec(velocity)  # Σ_visco = η·Ė

    # damping matrix C = η · ∫ Bᵀ B (fused einsum, see SPK above)
    subscripts = "eq,eqji,eqjl->eil"
    C_e = material.eta * compute_einsum(subscripts, wj_e_q, B_e_q, B_e_q)

    # viscous residual ∫ Bᵀ Σ_visco — same contraction as the active stress
    R_e = compute_einsum("eq,eqji,eqj->ei", wj_e_q, B_e_q, sig_e_q)

    # configuration tangent ∂(C·v)/∂u = geometric (∫ gradᵀ Sig grad) + material-like
    # (η ∫ Bᵀ (∂Ė/∂u)) pieces
    K_e = material.eta * compute_einsum(subscripts, wj_e_q, B_e_q, beta_e_q)
    __add_geometric_tangent(K_e, wj_e_q, kinematics, sig_e_q)

    return K_e, R_e, C_e


def __skew(v: np.ndarray) -> np.ndarray:
    """Skew-symmetric "cross-product" matrix: ``S(v) · w = v × w``.

    Input ``v`` of shape ``(..., 3)`` → output ``(..., 3, 3)``.

    ::

        S(v) = |  0   -v_2   v_1 |
               | v_2    0   -v_0 |
               |-v_1   v_0    0  |
    """
    zero = np.zeros_like(v[..., 0])
    return np.stack(
        [
            np.stack([zero, -v[..., 2], v[..., 1]], axis=-1),
            np.stack([v[..., 2], zero, -v[..., 0]], axis=-1),
            np.stack([-v[..., 1], v[..., 0], zero], axis=-1),
        ],
        axis=-2,
    )


def following_pressure(
    group_elem: "_GroupElem",
    u: np.ndarray,
    pressure: float | np.ndarray,
    elements: np.ndarray | None = None,
    matrix_type: "MatrixType" = MatrixType.MASS,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Follower-pressure contribution on a 2D surface group in a 3D mesh.

    The load tracks the deformed normal ``n = ∂x/∂r × ∂x/∂s`` with ``x = X + u``, so its Jacobian feeds a non-symmetric tangent.

    Returned ``(K_e, R_e)`` follow the same convention as every other nonlinear operator — ``R`` is the **internal** force, which the assembly subtracts — so the term is declared ``"KR"``:

    ```
    R_e = -F_follower(u)     → slot R, subtracted: the residual of A·Δu = -R(u)
    K_e = +∂R_e/∂u           → slot K, non-symmetric because the normal follows u
    ```

    Outside ``elements`` the returned arrays are exact zero so the surface connectivity can scatter ``(Ne_surf, ...)`` uniformly.
    """
    assert group_elem.dim in [1, 2], "group_elem must be 1D or 2D."

    dim = 3
    ne, npe = group_elem.num_elements, group_elem.num_nodes_per_element
    ndof = npe * dim

    K_e = np.zeros((ne, ndof, ndof))
    R_e = np.zeros((ne, ndof))

    if elements is None:
        active = np.arange(ne)
    else:
        active = np.asarray(elements, dtype=int).ravel()
        if active.size == 0:
            return K_e, R_e
    num_active_elements = active.size

    if np.isscalar(pressure) and pressure == 0.0:
        return K_e, R_e

    quadrature = group_elem.get_quadrature(matrix_type)
    weights = quadrature.weights

    # Reference-frame shape functions and r-/s-derivatives
    N_q = group_elem.get_shape_functions_ref(matrix_type)[:, 0, :]  # (nq, npe)
    dN_q = group_elem.get_shape_derivatives_ref(matrix_type, 1)  # (nq, 2, npe)
    dNr_q = dN_q[:, 0, :]
    dNs_q = dN_q[:, 1, :]

    # Deformed node coordinates x = X + u (num_active_elements, npe, 3)
    connect = group_elem.connect
    connect_local = group_elem._nodes_idx[connect]
    X_e = group_elem.coord[connect_local][active]
    u_e = u.reshape(-1, dim)[connect][active]
    x_e = X_e + u_e

    # Deformed tangents dxdr_e_q = ∂x/∂r, dxds_e_q = ∂x/∂s at quadrature points
    dxdr_e_q = compute_einsum("qn,enc->eqc", dNr_q, x_e)  # (num_active_elements, nq, 3)
    dxds_e_q = compute_einsum("qn,enc->eqc", dNs_q, x_e)  # (num_active_elements, nq, 3)
    n_e_q = np.cross(dxdr_e_q, dxds_e_q)  # area-weighted deformed normal

    # F[e, i, c] = Σ_p w·p · φ_i · n_c
    factor = weights[None, :] * pressure  # (1, nq)
    F_active = compute_einsum("eq,qn,eqc->enc", factor, N_q, n_e_q).reshape(
        num_active_elements, dim * npe
    )  # (xi, yi, zi, ...)

    # Chain rule on n = a × b (with a = ∂x/∂r, b = ∂x/∂s) gives, at each quadrature point, the 3×3 matrix
    #     ∂n / ∂u_{j, :} = ∂φ_j/∂s · S(a)  -  ∂φ_j/∂r · S(b)
    # where S(v) is the skew-symmetric "cross-product" matrix:
    #     S(v) = | 0    −v_2   v_1 |     so that  S(v) · w = v × w.
    #            | v_2   0    −v_0 |
    #            |−v_1   v_0   0   |
    # The local tangent is then a Kronecker product over components × nodes:
    #     K_e_q  =  factor · [ S(a) ⊗ (φ ⊗ ∂φ/∂sᵀ)  -  S(b) ⊗ (φ ⊗ ∂φ/∂rᵀ) ]
    # i.e. block (c_a, c_b) carries S(a)[c_a,c_b]·φ_iᵀ∂φ_j/∂s - S(b)[c_a,c_b]·φ_iᵀ∂φ_j/∂r.
    S_a = __skew(dxdr_e_q)  # S(a),  shape (num_active_elements, nq, 3, 3)
    S_b = __skew(dxds_e_q)  # S(b),  shape (num_active_elements, nq, 3, 3)
    K_active = (
        compute_einsum(
            "eq,eqcd,qi,qj->eicjd",
            factor,
            S_a,
            N_q,
            dNs_q,
        )
        - compute_einsum(
            "eq,eqcd,qi,qj->eicjd",
            factor,
            S_b,
            N_q,
            dNr_q,
        )
    ).reshape(num_active_elements, dim * npe, dim * npe)

    K_e[active] = -K_active
    R_e[active] = -F_active  # internal force: the assembly subtracts it

    return K_e, R_e


def penalty_contact(
    group_elem: "_GroupElem",
    penalty: float,
    gap_e_q: FeArray,
    normal_e_q: FeArray,
    elements: np.ndarray | None = None,
    matrix_type: "MatrixType" = MatrixType.MASS,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Penalty-contact tangent/residual on a contact surface group.

    Integrated over ``group_elem`` — the contact surface group of the deformable body, so it assembles onto the body dofs — from a precomputed signed normal gap ``gap_e_q`` and outward unit normal ``normal_e_q`` at its integration points. Contact is active only where ``gap < 0``.

    The operator is agnostic to **how** the gap / normal are obtained — by projecting the deformed contact-surface quadrature points onto a rigid obstacle surface (:meth:`_GroupElem._get_gap_and_normal`), by an analytic signed-distance obstacle (plane, sphere, …), etc. They only have to be sampled at the contact-surface quadrature points of ``matrix_type``, the same rule used here for the surface integral.

    With penalty ``εₙ``, signed gap ``gₙ``, outward normal ``n`` and test / trial fields ``v`` / ``u``, the weak-form contributions are::

        R_e = -εₙ ∫_Γ  ⟨-gₙ⟩ (v·n) dΓ      slot R: **internal** force, subtracted by the assembly
        K_e = +εₙ ∫_Γc      (u·n)(v·n) dΓ   slot K: tangent ∂R/∂u on the active set Γc (gₙ < 0)

    where ``⟨·⟩`` is the Macaulay bracket. Linearising the ramp ``⟨-gₙ⟩`` collapses it to the active-set restriction ``Γc``, so ``K_e`` is :func:`~easyfea.fem.operators.bilinear.mass_along_normal` scaled by ``εₙ`` where contact is active (the small change-of-normal / closest-point curvature terms are dropped).

    Returned ``(K_e, R_e)`` follow the same convention as every other nonlinear operator, so the term is declared ``"KR"``: the assembly subtracts ``R_e``, leaving the outward force that pushes the body out of the obstacle. Outside ``elements`` both are exact zero.

    Parameters
    ----------
    group_elem : _GroupElem
        Contact surface group (1D edges in 2D, 2D faces in 3D).
    penalty : float
        Penalty stiffness ``εₙ``.
    gap_e_q : FeArray
        Signed normal gap at the contact-surface ``matrix_type`` quadrature points, shape ``(ne, nq)`` — full-group, negative under penetration. Rows outside ``elements`` are never read, so an expensive projection may leave them at zero.
    normal_e_q : FeArray
        Outward unit normal at the same quadrature points, shape ``(ne, nq, 3)``. Must share its ``nq`` with ``gap_e_q``.
    elements : np.ndarray, optional
        Candidate contact elements of ``group_elem``, by default all. Outside them the returned arrays are exact zero.
    matrix_type : MatrixType, optional
        Integration scheme for the surface integral; ``gap_e_q`` / ``normal_e_q`` must be sampled with the same one, by default ``MatrixType.MASS``.
    """
    assert group_elem.dim in [1, 2], "group_elem must be a 1D or 2D boundary group."
    assert isinstance(gap_e_q, FeArray) and isinstance(normal_e_q, FeArray), (
        "gap_e_q and normal_e_q must be FeArrays."
    )
    assert gap_e_q.shape[1] == normal_e_q.shape[1], (
        "gap_e_q and normal_e_q must share the same nq."
    )

    dim = group_elem.in_dim  # ambient (world) dimension
    ne, npe = group_elem.num_elements, group_elem.num_nodes_per_element
    ndof = npe * dim

    K_e = np.zeros((ne, ndof, ndof))
    R_e = np.zeros((ne, ndof))

    if elements is None:
        active = np.arange(ne)
    else:
        active = np.asarray(elements, dtype=int).ravel()
        if active.size == 0:
            return K_e, R_e

    if penalty == 0.0:
        return K_e, R_e

    # surface integration measure and shape functions
    wj_e_q = group_elem.get_weighted_jacobian(matrix_type)[
        active
    ]  # (num_active_elements, nq)
    N_q = group_elem.get_shape_functions_ref(matrix_type)[:, 0, :]  # (nq, npe)
    assert gap_e_q.shape[1] == wj_e_q.shape[1], (
        "gap_e_q / normal_e_q must be sampled at the `matrix_type` quadrature points."
    )

    # precomputed gap / outward normal, restricted to the candidate elements
    gap_e_q = gap_e_q[active]  # (num_active_elements, nq)
    normal_e_q = normal_e_q[active][..., :dim]  # (num_active_elements, nq, dim)

    # active set: penetration only (gap < 0)
    pen_e_q = np.where(gap_e_q < 0, -gap_e_q, 0.0)  # ⟨-gₙ⟩ ≥ 0
    H_e_q = (gap_e_q < 0).astype(float)  # active-set indicator

    # The einsum node/component index order (...i,c...) yields the interleaved
    # (xi, yi, zi, ...) dof layout directly, so no reorder is needed.
    factor = penalty * wj_e_q  # (num_active_elements, nq)

    # R_e = -εₙ ∫ ⟨-gₙ⟩ Nᵢ n dΓ   (internal force → slot R, subtracted; the outward push is what survives)
    R_active = -compute_einsum(
        "eq,eq,qi,eqc->eic",
        factor,
        pen_e_q,
        N_q,
        normal_e_q,
    ).reshape(active.size, npe * dim)

    # K_e = +εₙ ∫ H Nᵢ Nⱼ (n⊗n) dΓ   (tangent → slot K)
    K_active = compute_einsum(
        "eq,eq,qi,qj,eqc,eqd->eicjd",
        factor,
        H_e_q,
        N_q,
        N_q,
        normal_e_q,
        normal_e_q,
    ).reshape(active.size, npe * dim, npe * dim)

    K_e[active] = K_active
    R_e[active] = R_active

    return K_e, R_e
