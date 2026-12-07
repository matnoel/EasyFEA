# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Energies of the patch-test fields are exact on distorted, tilted elements: uᵀ K u = area · (closed-form energy density)."""

import pickle

import numpy as np
import pytest

from EasyFEA.FEM import ElemType
from EasyFEA.Models.Shell import Formulations
from EasyFEA.Models.Shell.Formulations import (
    DKQ,
    DKQ_PLATE,
    ITW,
    MITC4,
    MITC4_PLATE,
    PlateFormulation,
    ShellFormulation,
)

from _builders import SHELL_FRAME, element_mesh, shell_patch_mesh
from _numerics import quadratic_form, rel_error

E, v, t = 210.0, 0.3, 0.1
G = E / (2 * (1 + v))
AREA = 4.0
ORIGIN = np.array([0.3, -0.2, 0.5])
SHELLS = {"DKQ": DKQ, "MITC4": MITC4}


def _plane_stress() -> np.ndarray:
    return E / (1 - v**2) * np.array([[1, v, 0], [v, 1, 0], [0, 0, (1 - v) / 2]])


def _field(mesh, u_local, theta_local) -> np.ndarray:
    """Global dofs [ux, uy, uz, rx, ry, rz] of fields ``u_local(x, y)``, ``theta_local(x, y)`` (each (Nn, 3)) in the patch's plane."""
    local = (mesh.coord - ORIGIN) @ SHELL_FRAME.T
    x, y = local[:, 0], local[:, 1]
    return np.hstack(
        [u_local(x, y) @ SHELL_FRAME, theta_local(x, y) @ SHELL_FRAME]
    ).ravel()


def _K_e(formulation: ShellFormulation, mesh=None, **kwargs) -> np.ndarray:
    mesh = shell_patch_mesh() if mesh is None else mesh
    return formulation.Compute_K_e(mesh.groupElem, E, v, t, **kwargs)


def test_Formulations_compare_with_eq_and_pickle():
    assert DKQ == ShellFormulation(ITW, DKQ_PLATE)
    assert DKQ != MITC4
    assert not DKQ.isThick and MITC4.isThick
    for formulation in SHELLS.values():
        assert pickle.loads(pickle.dumps(formulation)) == formulation


def test_Formulation_functions_must_be_module_level():
    with pytest.raises(TypeError):
        PlateFormulation(lambda r, s, x_e, y_e: None, None)


def test_Compute_K_e_rigid_motions_are_its_only_kernel(subtests):
    """Rigid translations and rotations (u = ω × x, θ = ω) store no energy, and no other element mode is free."""
    groupElem = shell_patch_mesh().groupElem
    coord_e = groupElem.coord[groupElem._nodesIdx[groupElem.connect]]
    for name, formulation in SHELLS.items():
        with subtests.test(formulation=name):
            K_e = formulation.Compute_K_e(groupElem, E, v, t)

            assert rel_error(K_e, np.swapaxes(K_e, 1, 2)) < 1e-12
            scale = np.abs(K_e).max()
            for axis in np.eye(3):
                translation = np.tile(np.concatenate([axis, np.zeros(3)]), 4)
                rotation = np.concatenate(
                    [np.cross(axis, coord_e), np.broadcast_to(axis, coord_e.shape)],
                    axis=-1,
                ).reshape(groupElem.Ne, 24)
                assert np.abs(K_e @ translation).max() < 1e-12 * scale
                assert (
                    np.abs(np.einsum("eij,ej->ei", K_e, rotation)).max() < 1e-10 * scale
                )
            eigenvalues = np.linalg.eigvalsh(K_e) / scale
            assert np.all(np.sum(np.abs(eigenvalues) < 1e-10, axis=1) == 6)


def test_Compute_K_e_membrane_patch_test(subtests):
    """An affine in-plane field, its normal rotation the infinitesimal rotation ω, stores t · εᵀ C ε · area."""
    mesh = shell_patch_mesh()
    a, b, c, d = 0.3, -0.2, 0.5, 0.1
    u = _field(
        mesh,
        lambda x, y: np.column_stack([a * x + b * y, c * x + d * y, 0 * x]),
        lambda x, y: np.column_stack([0 * x, 0 * x, 0.5 * (c - b) + 0 * x]),
    )
    eps = np.array([a, d, b + c])
    expected = t * eps @ _plane_stress() @ eps * AREA
    for name, formulation in SHELLS.items():
        with subtests.test(formulation=name):
            assert (
                rel_error(
                    quadratic_form(mesh.groupElem, _K_e(formulation, mesh), u), expected
                )
                < 1e-12
            )


def test_Compute_K_e_bending_patch_test(subtests):
    """A quadratic deflection, θx = ∂w/∂y and θy = -∂w/∂x, stores t³/12 · κᵀ C κ · area: no transverse shear, also for MITC4."""
    mesh = shell_patch_mesh()
    kxx, kyy, kxy = 0.4, -0.3, 0.25
    u = _field(
        mesh,
        lambda x, y: np.column_stack(
            [0 * x, 0 * x, 0.5 * kxx * x**2 + 0.5 * kyy * y**2 + kxy * x * y]
        ),
        lambda x, y: np.column_stack([kyy * y + kxy * x, -(kxx * x + kxy * y), 0 * x]),
    )
    kappa = np.array([kxx, kyy, 2 * kxy])
    expected = t**3 / 12 * kappa @ _plane_stress() @ kappa * AREA
    for name, formulation in SHELLS.items():
        with subtests.test(formulation=name):
            assert (
                rel_error(
                    quadratic_form(mesh.groupElem, _K_e(formulation, mesh), u), expected
                )
                < 1e-12
            )


def test_MITC4_Compute_K_e_energy_of_a_constant_transverse_shear():
    """A tilted plane w = gx·x + gy·y without rotations is a constant shear γ = ∇w: k G t · |γ|² · area; DKQ has no shear energy."""
    mesh = shell_patch_mesh()
    gx, gy = 0.03, -0.02
    u = _field(
        mesh,
        lambda x, y: np.column_stack([0 * x, 0 * x, gx * x + gy * y]),
        lambda x, y: np.zeros((x.size, 3)),
    )
    for k in (5 / 6, 1.0):
        energy = quadratic_form(mesh.groupElem, _K_e(MITC4, mesh, shearFactor=k), u)
        assert rel_error(energy, k * G * t * (gx**2 + gy**2) * AREA) < 1e-12


def test_MITC4_assumed_shear_is_constant_along_each_edge():
    """Dvorkin-Bathe: γ_r is linear in s only and γ_s in r only, so the covariant shear along an edge is the value tied at its mid-point."""
    rng = np.random.default_rng(1)
    x_e = np.array([[0.0, 4.0, 3.5, 0.5]]) + 0.1 * rng.normal(size=(1, 4))
    y_e = np.array([[0.0, 0.0, 3.0, 2.5]]) + 0.1 * rng.normal(size=(1, 4))
    u = rng.normal(size=12)

    def covariant(r, s):
        J = np.array(
            [
                [
                    x_e[0]
                    @ (
                        0.25
                        * np.array([-1, 1, 1, -1])
                        * (1 + np.array([-1, -1, 1, 1]) * s)
                    ),
                    y_e[0]
                    @ (
                        0.25
                        * np.array([-1, 1, 1, -1])
                        * (1 + np.array([-1, -1, 1, 1]) * s)
                    ),
                ],
                [
                    x_e[0]
                    @ (
                        0.25
                        * np.array([-1, -1, 1, 1])
                        * (1 + np.array([-1, 1, 1, -1]) * r)
                    ),
                    y_e[0]
                    @ (
                        0.25
                        * np.array([-1, -1, 1, 1])
                        * (1 + np.array([-1, 1, 1, -1]) * r)
                    ),
                ],
            ]
        )
        return J @ (MITC4_PLATE.Bs(r, s, x_e, y_e)[0] @ u)

    for r in (-1.0, -0.3, 0.6, 1.0):
        # along s = -1 (edge A), γ_r is the tied value
        assert abs(covariant(r, -1.0)[0] - covariant(0.0, -1.0)[0]) < 1e-12
    for s in (-1.0, 0.2, 1.0):
        # along r = 1 (edge D), γ_s is the tied value
        assert abs(covariant(1.0, s)[1] - covariant(1.0, 0.0)[1]) < 1e-12


def test_Compute_K_e_drilling_penalty_only_stiffens_the_normal_rotation():
    """γ only weighs ω(u) - θz: positive on a free normal rotation, growing with γ."""
    mesh = shell_patch_mesh()
    spin = _field(
        mesh,
        lambda x, y: np.zeros((x.size, 3)),
        lambda x, y: np.column_stack([0 * x, 0 * x, 1 + 0 * x]),
    )
    soft = quadratic_form(mesh.groupElem, _K_e(DKQ, mesh, drillingPenalty=0.1), spin)
    stiff = quadratic_form(mesh.groupElem, _K_e(DKQ, mesh, drillingPenalty=10.0), spin)
    assert 0 < soft < stiff


def test_Compute_K_e_and_M_e_restricted_to_elements():
    groupElem = shell_patch_mesh().groupElem
    elements = np.array([0, groupElem.Ne - 1])
    for full, restricted in [
        (
            MITC4.Compute_K_e(groupElem, E, v, t),
            MITC4.Compute_K_e(groupElem, E, v, t, elements=elements),
        ),
        (
            MITC4.Compute_M_e(groupElem, t, 2.0),
            MITC4.Compute_M_e(groupElem, t, 2.0, elements=elements),
        ),
    ]:
        assert rel_error(restricted[elements], full[elements]) < 1e-14
        assert np.abs(np.delete(restricted, elements, axis=0)).max() == 0


def test_Compute_K_e_only_on_QUAD4():
    groupElem = element_mesh(2, ElemType.TRI3).groupElem
    with pytest.raises(NotImplementedError):
        DKQ.Compute_K_e(groupElem, E, v, t)


def test_Compute_M_e_of_rigid_motions():
    """A unit translation weighs ρ t · area; a unit in-plane rotation without translation, the rotary inertia ρ t³/12 · area."""
    mesh = shell_patch_mesh()
    rho = 7.8
    M_e = DKQ.Compute_M_e(mesh.groupElem, t, rho)
    for axis in np.eye(3):
        translation = np.tile(np.concatenate([axis, np.zeros(3)]), mesh.Nn)
        assert (
            rel_error(quadratic_form(mesh.groupElem, M_e, translation), rho * t * AREA)
            < 1e-12
        )
    tilt = _field(
        mesh,
        lambda x, y: np.zeros((x.size, 3)),
        lambda x, y: np.column_stack([1 + 0 * x, 0 * x, 0 * x]),
    )
    assert (
        rel_error(quadratic_form(mesh.groupElem, M_e, tilt), rho * t**3 / 12 * AREA)
        < 1e-12
    )


def test_Compute_InternalForces_of_the_patch_test_fields(subtests):
    """Constant membrane strain and curvature give N = t C ε and M = t³/12 C κ at every point, κ = -∇∇w; no shear."""
    mesh = shell_patch_mesh()
    a, b, c, d = 0.3, -0.2, 0.5, 0.1
    kxx, kyy, kxy = 0.4, -0.3, 0.25
    u = _field(
        mesh,
        lambda x, y: np.column_stack(
            [
                a * x + b * y,
                c * x + d * y,
                0.5 * kxx * x**2 + 0.5 * kyy * y**2 + kxy * x * y,
            ]
        ),
        lambda x, y: np.column_stack(
            [kyy * y + kxy * x, -(kxx * x + kxy * y), 0.5 * (c - b) + 0 * x]
        ),
    )
    u_e = u[mesh.groupElem.Get_assembly_e(6)]
    # every element of the patch shares its frame's normal; in-plane axes may turn, so compare invariants
    for name, formulation in SHELLS.items():
        with subtests.test(formulation=name):
            forces = formulation.Compute_InternalForces(mesh.groupElem, u_e, E, v, t)
            assert forces.shape == (mesh.groupElem.Ne, 4, 8)
            N, M, Q = forces[..., :3], forces[..., 3:6], forces[..., 6:]
            eps = np.array([a, d, b + c])
            # κ = [β_x,x, β_y,y, β_x,y + β_y,x] with β = (θy, -θx) = -∇w: κ = -(w,xx, w,yy, 2 w,xy)
            kappa = -np.array([kxx, kyy, 2 * kxy])
            N_ref = t * _plane_stress() @ eps
            M_ref = t**3 / 12 * _plane_stress() @ kappa
            # trace and determinant of the resultant tensors are frame-invariant
            for X, X_ref in ((N, N_ref), (M, M_ref)):
                trace = X[..., 0] + X[..., 1]
                det = X[..., 0] * X[..., 1] - X[..., 2] ** 2
                assert (
                    rel_error(trace, X_ref[0] + X_ref[1], scale=np.abs(X_ref).max())
                    < 1e-10
                )
                assert (
                    rel_error(
                        det,
                        X_ref[0] * X_ref[1] - X_ref[2] ** 2,
                        scale=np.abs(X_ref).max() ** 2,
                    )
                    < 1e-10
                )
            assert np.abs(Q).max() < 1e-10 * np.abs(M_ref).max() / t


def test_Formulations_module_exposes_both_shells():
    assert Formulations.DKQ is DKQ and Formulations.MITC4 is MITC4
