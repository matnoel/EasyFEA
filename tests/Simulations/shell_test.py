# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

import numpy as np
import pytest

from EasyFEA import ElemType, Models, Simulations
from EasyFEA.Geoms import Domain

from _builders import SHELL_FRAME, element_mesh, shell_patch_mesh
from _numerics import rel_error

E, v, t, rho = 210.0, 0.3, 0.1, 7.8
PATCH_AREA = 4.0
ORIGIN = np.array([0.3, -0.2, 0.5])
UNKNOWNS = ["x", "y", "z", "rx", "ry", "rz"]


_ELEMTYPES = {"QUAD": ElemType.QUAD4, "TRI": ElemType.TRI3}


def _shell(formulation=Models.Shell.Formulations.DKQ) -> Simulations.Shell:
    simu = Simulations.Shell(
        shell_patch_mesh(_ELEMTYPES[formulation.topology]),
        Models.Shell.Isotropic(E, v, t, formulation),
    )
    simu.rho = rho
    return simu


def _exact_field(coord: np.ndarray) -> np.ndarray:
    """(Nn, 6) global dofs of an affine membrane field with its infinitesimal normal rotation plus a quadratic deflection with its Kirchhoff rotations, in the patch's plane: every patch test at once."""
    local = (coord - ORIGIN) @ SHELL_FRAME.T
    x, y = local[:, 0], local[:, 1]
    a, b, c, d = 0.3, -0.2, 0.5, 0.1
    kxx, kyy, kxy = 0.4, -0.3, 0.25
    u = np.column_stack(
        [
            a * x + b * y,
            c * x + d * y,
            0.5 * kxx * x**2 + 0.5 * kyy * y**2 + kxy * x * y,
        ]
    )
    theta = np.column_stack(
        [kyy * y + kxy * x, -(kxx * x + kxy * y), 0.5 * (c - b) + 0 * x]
    )
    return np.hstack([u @ SHELL_FRAME, theta @ SHELL_FRAME])


def test_Shell_needs_a_mesh_of_its_formulation_and_a_shell_model():
    shell = Models.Shell.Isotropic(E, v, t)
    with pytest.raises(NotImplementedError):
        Simulations.Shell(element_mesh(2, ElemType.TRI3), shell)
    with pytest.raises(NotImplementedError):
        Simulations.Shell(element_mesh(2, ElemType.QUAD8), shell)
    with pytest.raises(ValueError):
        Simulations.Shell(element_mesh(3, ElemType.HEXA8), shell)
    with pytest.raises(TypeError):
        Simulations.Shell(
            shell_patch_mesh(), Models.Elastic.Isotropic(2, E, v, planeStress=True)
        )
    with pytest.raises(TypeError):
        Models.Shell.Isotropic(E, v, t, formulation="MITC4")


def test_Shell_Get_unknowns_are_three_translations_and_three_rotations():
    simu = _shell()
    assert simu.Get_unknowns() == UNKNOWNS
    assert simu.Get_dof_n() == 6
    assert simu.inDim == 3


def test_Shell_thickness_is_carried_by_the_operators():
    simu = _shell()
    assert simu.thickness == 1.0
    assert simu.shell.thickness == t


@pytest.mark.parametrize("formulation", ["DKQ", "DKT"])
def test_Shell_mass_is_rho_t_area(formulation):
    simu = _shell(getattr(Models.Shell.Formulations, formulation))
    assert rel_error(simu.mass, rho * t * PATCH_AREA) < 1e-12


def test_Shell_model_changes_flag_reassembly(subtests, assert_change_flags_reassembly):
    for name, value in [
        ("formulation", Models.Shell.Formulations.MITC4),
        ("drillingPenalty", 2.0),
        ("thickness", 0.2),
        ("E", 100.0),
    ]:
        with subtests.test(parameter=name):
            simu = _shell()

            def change() -> None:
                setattr(simu.shell, name, value)

            assert_change_flags_reassembly(simu, change)
    with pytest.raises(AssertionError):
        _shell().shell.drillingPenalty = 0.0


@pytest.mark.parametrize("formulation", ["DKQ", "DKT"])
def test_Shell_Assembly_is_symmetric_with_six_rigid_modes(formulation):
    simu = _shell(getattr(Models.Shell.Formulations, formulation))

    K, _, M, _ = simu.Assembly()

    K, M = K.toarray(), M.toarray()
    assert rel_error(K, K.T) < 1e-12
    assert rel_error(M, M.T) < 1e-12
    eigenvalues = np.linalg.eigvalsh(K) / np.abs(K).max()
    assert np.sum(np.abs(eigenvalues) < 1e-10) == 6


def test_Shell_add_surfLoad_resultant(subtests):
    for name, value, expected in [
        ("uniform", -3.0, -3.0 * PATCH_AREA),
        ("function", lambda x, y, z: 0 * x + 2.0, 2.0 * PATCH_AREA),
    ]:
        with subtests.test(load=name):
            simu = _shell()
            simu.add_surfLoad(simu.mesh.nodes, [value], ["z"])
            F = simu.Bc_vector_Neumann().reshape(-1, 6)
            assert rel_error(F[:, 2].sum(), expected) < 1e-12
            assert np.abs(np.delete(F, 2, axis=1)).max() == 0


def test_Shell_add_surfLoad_of_node_values():
    """A linear pressure given at the nodes integrates to its mean times the area."""
    simu = _shell()
    coord = simu.mesh.coord
    values = 1.0 + coord[:, 0]

    simu.add_surfLoad(simu.mesh.nodes, [values], ["x"])

    F = simu.Bc_vector_Neumann().reshape(-1, 6)
    # ∫ (1 + X) dA with X affine on the flat patch: area · (1 + X at the centroid)
    centroid = np.array([1.0, 1.0, 0.0]) @ SHELL_FRAME + ORIGIN
    assert rel_error(F[:, 0].sum(), PATCH_AREA * (1 + centroid[0])) < 1e-12


def test_Shell_Solve_passes_the_membrane_and_bending_patch_test(subtests):
    """The exact field on the boundary nodes of 4 distorted, tilted elements: the free centre node recovers all six dofs."""
    for name in ["DKQ", "MITC4", "DKT", "MITC3"]:
        with subtests.test(formulation=name):
            _Solve_patch_test(_shell(getattr(Models.Shell.Formulations, name)))


def _Solve_patch_test(simu: Simulations.Shell) -> None:
    mesh = simu.mesh
    exact = _exact_field(mesh.coord)
    local = (mesh.coord - ORIGIN) @ SHELL_FRAME.T
    boundary = np.where(
        (np.abs(local[:, 0]) < 1e-9)
        | (np.abs(local[:, 0] - 2) < 1e-9)
        | (np.abs(local[:, 1]) < 1e-9)
        | (np.abs(local[:, 1] - 2) < 1e-9)
    )[0]
    centre = np.setdiff1d(mesh.nodes, boundary)
    assert centre.size == 1
    for i, unknown in enumerate(UNKNOWNS):
        simu.add_dirichlet(boundary, [exact[boundary, i]], [unknown])

    simu.Solve()

    u = simu.displacement.reshape(-1, 6)
    assert rel_error(u[centre], exact[centre], scale=np.abs(exact).max()) < 1e-10


def test_Shell_Results_translations_and_rotations():
    simu = _shell()
    exact = _exact_field(simu.mesh.coord)
    simu._Set_dofsValues(simu.problemType, exact.ravel())

    assert rel_error(simu.Result("displacement_matrix"), exact[:, :3]) < 1e-14
    assert rel_error(simu.Result("rotation_matrix"), exact[:, 3:]) < 1e-14
    assert (
        rel_error(
            simu.Result("displacement_norm"), np.linalg.norm(exact[:, :3], axis=1)
        )
        < 1e-14
    )
    assert rel_error(simu.Result("urz"), exact[:, 5]) < 1e-14


def test_Shell_Results_internal_forces_of_a_uniform_bending(subtests):
    """The patch-test field: element resultants N = t C ε, M = t³/12 C κ (frame invariants), no shear."""
    for name in ["DKQ", "MITC4", "DKT", "MITC3"]:
        with subtests.test(formulation=name):
            simu = _shell(getattr(Models.Shell.Formulations, name))
            simu._Set_dofsValues(
                simu.problemType, _exact_field(simu.mesh.coord).ravel()
            )
            M = np.column_stack(
                [simu.Result(r, nodeValues=False) for r in ("Mxx", "Myy", "Mxy")]
            )
            C = E / (1 - v**2) * np.array([[1, v, 0], [v, 1, 0], [0, 0, (1 - v) / 2]])
            # κ = -∇∇w in the formulation's convention
            M_ref = -(t**3) / 12 * C @ np.array([0.4, -0.3, 0.5])
            assert (
                rel_error(
                    M[:, 0] + M[:, 1], M_ref[0] + M_ref[1], scale=np.abs(M_ref).max()
                )
                < 1e-10
            )
            assert np.abs(simu.Result("Qx", nodeValues=False)).max() < 1e-10
            assert simu.Result("InternalForces", nodeValues=False).shape == (
                simu.mesh.Ne,
                8,
            )


def _Navier_center_deflection(a, q, D, kGt=np.inf, terms=199) -> float:
    """Simply supported square plate under uniform pressure, Navier series; with transverse shear (Mindlin-Reissner) when kGt is finite."""
    w = 0.0
    for m in range(1, terms + 1, 2):
        for n in range(1, terms + 1, 2):
            q_mn = 16 * q / (np.pi**2 * m * n)
            alpha2 = (m**2 + n**2) * (np.pi / a) ** 2
            w += (q_mn / (D * alpha2**2) + q_mn / (kGt * alpha2)) * (-1) ** (
                (m + n) // 2 - 1
            )
    return w


def _Solve_square_plate(
    formulation, thickness: float, N: int = 8, clamped: bool = False
) -> float:
    """Center deflection of the unit square plate, hard simple support (or clamped), unit pressure."""
    mesh = Domain((0, 0), (1, 1), 1 / N).Mesh_2D(
        [], _ELEMTYPES[formulation.topology], isOrganised=True
    )
    simu = Simulations.Shell(
        mesh, Models.Shell.Isotropic(1e7, 0.3, thickness, formulation)
    )
    x, y = mesh.coord[:, 0], mesh.coord[:, 1]
    sides_x = np.where((x < 1e-9) | (x > 1 - 1e-9))[0]
    sides_y = np.where((y < 1e-9) | (y > 1 - 1e-9))[0]
    if clamped:
        for sides in (sides_x, sides_y):
            simu.add_dirichlet(sides, [0, 0, 0], ["z", "rx", "ry"])
    simu.add_dirichlet(sides_x, [0, 0], ["z", "rx"])
    simu.add_dirichlet(sides_y, [0, 0], ["z", "ry"])
    simu.add_dirichlet(mesh.nodes, [0, 0, 0], ["x", "y", "rz"])
    simu.add_surfLoad(mesh.nodes, [-1.0], ["z"])
    simu.Solve()
    return -simu.Result("uz")[mesh.Nodes_Point((0.5, 0.5))][0]


def test_Shell_MITC4_thick_plate_converges_to_the_Mindlin_solution():
    """t/a = 1/10: MITC4 tends to the Navier series with shear in O(h²); DKQ misses the shear deflection (~5 %)."""
    t_ = 0.1
    D = 1e7 * t_**3 / (12 * (1 - 0.3**2))
    kGt = 5 / 6 * 1e7 / 2.6 * t_
    reference = _Navier_center_deflection(1.0, 1.0, D, kGt)
    errors = [
        abs(_Solve_square_plate(Models.Shell.Formulations.MITC4, t_, N) / reference - 1)
        for N in (4, 8)
    ]
    assert errors[1] < 0.005
    assert 3.5 < errors[0] / errors[1] < 5  # O(h²)
    dkq = _Solve_square_plate(Models.Shell.Formulations.DKQ, t_, 8)
    assert 0.04 < 1 - dkq / reference < 0.06


def test_Shell_MITC4_does_not_lock_as_the_plate_gets_thin():
    """w / w_Kirchhoff on a coarse 8 × 8 mesh stays the same from t/a = 1e-2 to 1e-5, and close to DKQ."""
    ratios = []
    for t_ in (1e-2, 1e-3, 1e-5):
        D = 1e7 * t_**3 / (12 * (1 - 0.3**2))
        kGt = 5 / 6 * 1e7 / 2.6 * t_
        reference = _Navier_center_deflection(1.0, 1.0, D, kGt)
        ratios.append(
            _Solve_square_plate(Models.Shell.Formulations.MITC4, t_) / reference
        )
    assert np.ptp(ratios) < 1e-3
    assert ratios[-1] > 0.99
    dkq = _Solve_square_plate(Models.Shell.Formulations.DKQ, 1e-5)
    mitc4 = _Solve_square_plate(Models.Shell.Formulations.MITC4, 1e-5)
    assert abs(mitc4 / dkq - 1) < 0.01


@pytest.mark.parametrize(
    "clamped, coefficient",
    # Timoshenko & Woinowsky-Krieger, w = α q a⁴ / D: Navier series, table 35
    [(False, None), (True, 0.00126532)],
)
def test_Shell_DKT_thin_plate_converges_to_the_Kirchhoff_solution(clamped, coefficient):
    """t/a = 1/1000, uniform pressure: DKT tends to the Kirchhoff center deflection in O(h²), within 1 % on 16 × 16 squares (512 triangles): from below simply supported, from above clamped, as DKQ."""
    t_ = 1e-3
    D = 1e7 * t_**3 / (12 * (1 - 0.3**2))
    if coefficient is None:
        reference = _Navier_center_deflection(1.0, 1.0, D)
    else:
        reference = coefficient / D
    errors = [
        abs(
            _Solve_square_plate(Models.Shell.Formulations.DKT, t_, N, clamped)
            / reference
            - 1
        )
        for N in (8, 16)
    ]
    assert errors[1] < 0.01
    assert 3.5 < errors[0] / errors[1] < 4.5  # O(h²)


def test_Shell_MITC3_thick_plate_converges_to_the_Mindlin_solution():
    """t/a = 1/10: MITC3 tends to the Navier series with shear in O(h²), within 1.5 % on 16 × 16 squares (512 triangles)."""
    t_ = 0.1
    D = 1e7 * t_**3 / (12 * (1 - 0.3**2))
    kGt = 5 / 6 * 1e7 / 2.6 * t_
    reference = _Navier_center_deflection(1.0, 1.0, D, kGt)
    errors = [
        abs(_Solve_square_plate(Models.Shell.Formulations.MITC3, t_, N) / reference - 1)
        for N in (8, 16)
    ]
    assert errors[1] < 0.015
    assert 3.5 < errors[0] / errors[1] < 4.5  # O(h²)
