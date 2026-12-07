# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Energies of affine beam fields are exact: uᵀ K u = L · (closed-form energy density)."""

import functools
import pickle

import numpy as np

from EasyFEA import Models
from EasyFEA.fem import ElemType, FeArray, MatrixType, Mesher
from EasyFEA.fem._structural import get_frame_e
from EasyFEA.geoms import Domain, Line
import pytest

from EasyFEA.Models.Beam.Formulations import BeamFormulation, EulerBernoulli, Timoshenko

from _numerics import quadratic_form, rel_error

L = 2.0
E, v = 210.0, 0.3


class Beam:
    """A straight beam of length L at `angle` degrees from x, in the xy plane, on a plain `elemType` group."""

    def __init__(
        self,
        dim: int,
        formulation,
        elemType: ElemType = ElemType.SEG3,
        angle: float = 0.0,
    ):
        contour = Domain((-0.05, -0.1), (0.05, 0.1))
        section = contour.mesh_2d([], ElemType.QUAD4, is_organised=True)
        axis = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
        line = Line((0, 0), tuple(L * axis), L / 4)
        self.beam = Models.Beam.Isotropic(
            dim,
            line,
            section,
            E,
            v,
            formulation=formulation,
        )
        self.beam.ky = self.beam.kz = 5 / 6
        mesh = Mesher().mesh_beams([self.beam], elem_type=elemType)
        self.dim = dim
        self.groupElem = mesh.group_elem
        self.x = mesh.coord[:, :2] @ axis
        self.frame_e = get_frame_e(self.groupElem, self.beam.yAxis)

    def K_e(self) -> np.ndarray:
        formulation = self.beam.formulation
        return formulation.Compute_K_e(self.groupElem, self.beam.Get_D(), self.frame_e)

    def M_e(self, rho: float) -> np.ndarray:
        formulation = self.beam.formulation
        M = self.beam.Get_M()
        return formulation.Compute_M_e(self.groupElem, M, self.frame_e, rho)

    def field(self, **components) -> np.ndarray:
        """Nodal dofs, each named component in the beam's frame a function of the abscissa x."""
        names = {1: ["u"], 2: ["u", "v", "rz"], 3: ["u", "v", "w", "rx", "ry", "rz"]}
        names = names[self.dim]
        values = np.zeros((self.x.size, len(names)))
        for name, func in components.items():
            values[:, names.index(name)] = func(self.x)
        if self.dim > 1:
            frame = self.frame_e[0]
            values = (values.reshape(self.x.size, -1, 3) @ frame.T).reshape(
                values.shape
            )
        return values.ravel()

    def energy(self, K_e: np.ndarray, u: np.ndarray) -> float:
        return quadratic_form(self.groupElem, K_e, u)


BEAMS = {
    "1D": (1, EulerBernoulli),
    "2D Euler-Bernoulli": (2, EulerBernoulli),
    "2D Timoshenko": (2, Timoshenko),
    "3D Euler-Bernoulli": (3, EulerBernoulli),
    "3D Timoshenko": (3, Timoshenko),
}


@functools.cache
def _beam(name: str) -> Beam:
    return Beam(*BEAMS[name])


def _forces(
    beam: Beam, u: np.ndarray, matrixType: MatrixType = MatrixType.beam
) -> np.ndarray:
    """The formulation's internal forces (Ne, nPg, dof_n) of the nodal field `u`, at `matrixType`'s rule."""
    groupElem = beam.groupElem
    nPg = groupElem.get_gauss(matrixType).num_quadrature_points
    u_e_pg = FeArray.from_e(
        groupElem.locates_sol_e(u, len(BeamFormulation.UNKNOWNS[beam.dim])), nPg
    )
    forces = beam.beam.formulation.Compute_InternalForces(
        groupElem, beam.beam.Get_D(), beam.frame_e, u_e_pg, matrixType
    )
    return np.asarray(forces)


def _bending(
    beam: Beam, a: float = 0.01, kappa: float = 0.02
) -> tuple[np.ndarray, float]:
    """Stretch u = a x and uniform curvature v = κx²/2, rz = κx, shear free: its energy EA a² L + EI κ² L."""
    model = beam.beam
    if beam.dim == 1:
        return beam.field(u=lambda x: a * x), E * model.area * a**2 * L
    u = beam.field(
        u=lambda x: a * x, v=lambda x: kappa * x**2 / 2, rz=lambda x: kappa * x
    )
    return u, (E * model.area * a**2 + E * model.Iz * kappa**2) * L


def test_Compute_K_e_energy_of_stretch_and_uniform_curvature(subtests):
    for name in BEAMS:
        with subtests.test(beam=name):
            beam = _beam(name)
            u, expected = _bending(beam)

            assert rel_error(beam.energy(beam.K_e(), u), expected) < 1e-9


def test_Timoshenko_Compute_K_e_energy_of_a_uniform_shear(subtests):
    """v = γ x without rotation: uniform shear, its energy kGA γ² L."""
    gamma = 0.01
    for name in ("2D Timoshenko", "3D Timoshenko"):
        with subtests.test(beam=name):
            beam = _beam(name)
            model = beam.beam
            u = beam.field(v=lambda x: gamma * x)
            expected = model.ky * model.mu * model.area * gamma**2 * L

            assert rel_error(beam.energy(beam.K_e(), u), expected) < 1e-9


_TIMOSHENKO_STRAINS = {
    1: [[(0, "dN", 1.0)]],
    2: [[(0, "dN", 1.0)], [(2, "dN", 1.0)], [(1, "dN", 1.0), (2, "N", -1.0)]],
    3: [
        [(0, "dN", 1.0)],
        [(3, "dN", 1.0)],
        [(4, "dN", -1.0)],
        [(5, "dN", 1.0)],
        [(1, "dN", 1.0), (5, "N", -1.0)],
        [(2, "dN", 1.0), (4, "N", 1.0)],
    ],
}
"""Timoshenko strains as (unknown, N or dN, sign) terms: 1D [u'], 2D [u', rz', v' - rz], 3D [u', rx', -ry', rz', v' - rz, w' + ry]."""


def _Integrate_BtDB(groupElem, B_e_pg, D: np.ndarray, matrixType) -> np.ndarray:
    """``∫ Bᵀ D B`` at `matrixType`'s points, (Ne, n, n)."""
    wJ_e_pg = groupElem.get_weighted_jacobian(matrixType)
    Ne, nPg = wJ_e_pg.shape
    D_e_pg = FeArray.broadcast(D, Ne, nPg, tensor_shape=D.shape)
    return (wJ_e_pg * (B_e_pg.T @ D_e_pg @ B_e_pg)).integrate()


def _Get_selective_reduced_K_e(groupElem, D: np.ndarray, dim: int) -> np.ndarray:
    """Local Timoshenko K with the strains taken straight from N and dN: bending rows at ``MatrixType.beam``, shear rows at ``MatrixType.beam_shear``."""
    strains = _TIMOSHENKO_STRAINS[dim]
    dof_n = len(strains)
    nBending = {1: 1, 2: 2, 3: 4}[dim]
    parts = {
        MatrixType.beam: list(range(nBending)),
        MatrixType.beam_shear: list(range(nBending, dof_n)),
    }
    K_e = np.zeros(
        (
            groupElem.num_elements,
            dof_n * groupElem.num_nodes_per_element,
            dof_n * groupElem.num_nodes_per_element,
        )
    )
    for matrixType, rows in parts.items():
        if not rows:
            continue
        values = {
            "N": groupElem.get_shape_functions_ref(matrixType)[np.newaxis, :, 0],
            "dN": np.asarray(groupElem.get_shape_derivatives(matrixType, 1))[:, :, 0],
        }
        nPg = values["dN"].shape[1]
        B_e_pg = np.zeros((groupElem.num_elements, nPg, len(rows), K_e.shape[-1]))
        for r, row in enumerate(rows):
            for unknown, name, sign in strains[row]:
                B_e_pg[:, :, r, unknown::dof_n] += sign * values[name]
        B_e_pg = FeArray.asfearray(B_e_pg)
        K_e += _Integrate_BtDB(groupElem, B_e_pg, D[np.ix_(rows, rows)], matrixType)
    return K_e


@functools.cache
def _timoshenko(dim: int, elemType: ElemType) -> Beam:
    return Beam(dim, Timoshenko, elemType)


def test_Timoshenko_Compute_K_e_is_the_selective_reduced_K(subtests):
    for elemType in ElemType.get_1d():
        for dim in (1, 2, 3):
            with subtests.test(elemType=elemType.name, dim=dim):
                beam = _timoshenko(dim, elemType)
                D = beam.beam.Get_D()

                expected = _Get_selective_reduced_K_e(beam.groupElem, D, dim)

                assert rel_error(beam.K_e(), expected) < 1e-12


def test_Timoshenko_B_gives_the_selective_reduced_K_at_any_exact_rule(subtests):
    """Its shear rows are an assumed strain: sampled at the ``beam_shear`` points, interpolated to the rule's."""
    for elemType in ElemType.get_1d():
        for dim in (1, 2, 3):
            beam = _timoshenko(dim, elemType)
            groupElem = beam.groupElem
            D = beam.beam.Get_D()
            expected = _Get_selective_reduced_K_e(groupElem, D, dim)
            rules = (MatrixType.beam_shear, MatrixType.mass, MatrixType.beam)
            for matrixType in rules:
                with subtests.test(elemType=elemType.name, dim=dim, rule=matrixType):
                    B_e_pg = Timoshenko.B(groupElem, dim, matrixType)

                    K_e = _Integrate_BtDB(groupElem, B_e_pg, D, matrixType)

                    assert rel_error(K_e, expected) < 1e-12


def test_Compute_K_e_leaves_rigid_motions_free(subtests):
    for name in BEAMS:
        with subtests.test(beam=name):
            beam = _beam(name)
            translation = beam.field(u=lambda x: 0 * x + 1)
            if beam.dim > 1:
                translation += beam.field(v=lambda x: 0 * x + 1)
                rotation = beam.field(v=lambda x: 0.1 * x, rz=lambda x: 0 * x + 0.1)
            else:
                rotation = translation

            K_e = beam.K_e()

            scale = np.abs(K_e).max()
            assert abs(beam.energy(K_e, translation)) < 1e-10 * scale
            assert abs(beam.energy(K_e, rotation)) < 1e-10 * scale


UNKNOWNS = {1: ["x"], 2: ["x", "y", "rz"], 3: ["x", "y", "z", "rx", "ry", "rz"]}


def _fields(dim: int) -> list[tuple[str, int | None, dict]]:
    """(name, strained row or None, {unknown: function of x}) of each rigid body motion and constant strain state."""
    if dim == 1:
        return [
            ("x translation", None, {"x": np.ones_like}),
            ("constant ux'", 0, {"x": lambda x: x}),
        ]
    elif dim == 2:
        return [
            ("x translation", None, {"x": np.ones_like}),
            ("y translation", None, {"y": np.ones_like}),
            ("z rotation", None, {"y": lambda x: x, "rz": np.ones_like}),
            ("constant ux'", 0, {"x": lambda x: x}),
            ("constant rz'", 1, {"y": lambda x: x**2 / 2, "rz": lambda x: x}),
            ("constant gy", 2, {"y": lambda x: x}),
        ]
    return [
        ("x translation", None, {"x": np.ones_like}),
        ("y translation", None, {"y": np.ones_like}),
        ("z translation", None, {"z": np.ones_like}),
        ("x rotation", None, {"rx": np.ones_like}),
        ("y rotation", None, {"z": lambda x: -x, "ry": np.ones_like}),
        ("z rotation", None, {"y": lambda x: x, "rz": np.ones_like}),
        ("constant ux'", 0, {"x": lambda x: x}),
        ("constant rx'", 1, {"rx": lambda x: x}),
        ("constant ry'", 2, {"z": lambda x: x**2 / 2, "ry": lambda x: -x}),
        ("constant rz'", 3, {"y": lambda x: x**2 / 2, "rz": lambda x: x}),
        ("constant gy", 4, {"y": lambda x: x}),
        ("constant gz", 5, {"z": lambda x: x}),
    ]


@functools.cache
def _two_elements(elemType: ElemType):
    """(groupElem, x): two elements along x, of lengths 1 and 2.5, so that a hard-coded length shows."""
    contour = Domain((-0.05, -0.1), (0.05, 0.1))
    section = contour.mesh_2d([], ElemType.QUAD4, is_organised=True)
    lines = [Line((0, 0), (1, 0), 1.0), Line((1, 0), (3.5, 0), 2.5)]
    list_beam = [Models.Beam.Isotropic(1, line, section, E, v) for line in lines]
    mesh = Mesher().mesh_beams(list_beam, elem_type=elemType)
    assert mesh.num_elements == 2
    return mesh.group_elem, mesh.coord[:, 0]


def test_B_is_zero_on_rigid_motions_and_one_on_a_constant_strain(subtests):
    """Rigid body motions give ``B·u = 0``; a constant strain gives 1 on its row and 0 on the others, for every row not identically zero (patch test)."""
    for formulation in (EulerBernoulli, Timoshenko):
        for elemType in ElemType.get_1d():
            groupElem, x = _two_elements(elemType)
            for dim, unknowns in UNKNOWNS.items():
                for matrixType in (MatrixType.beam, MatrixType.mass):
                    B_e_pg = formulation.B(groupElem, dim, matrixType)
                    for name, row, field in _fields(dim):
                        if row is not None and not np.any(B_e_pg[:, :, row]):
                            continue
                        with subtests.test(
                            formulation=formulation,
                            elemType=elemType.name,
                            dim=dim,
                            rule=matrixType,
                            field=name,
                        ):
                            u_n = np.zeros((x.size, len(unknowns)))
                            for unknown, func in field.items():
                                u_n[:, unknowns.index(unknown)] = func(x)
                            u_e = groupElem.locates_sol_e(u_n.ravel(), len(unknowns))
                            u_e_pg = FeArray.from_e(u_e, B_e_pg.shape[1])

                            strains = np.asarray(B_e_pg @ u_e_pg)

                            expected = np.zeros(len(unknowns))
                            if row is not None:
                                expected[row] = 1.0
                            assert np.abs(strains - expected).max() < 1e-8


def test_Compute_K_e_and_M_e_of_an_inclined_beam(subtests):
    """At 30° from x: the energy of `_bending`, and the mass of a lateral translation, in the beam's frame."""
    rho = 7.8
    for name in BEAMS:
        if name == "1D":
            continue
        with subtests.test(beam=name):
            beam = Beam(*BEAMS[name], angle=30.0)
            u, expected = _bending(beam)
            lateral = beam.field(v=np.ones_like)

            assert rel_error(beam.energy(beam.K_e(), u), expected) < 1e-9
            mass = rho * beam.beam.area * L
            assert rel_error(beam.energy(beam.M_e(rho), lateral), mass) < 1e-12


def test_Compute_M_e_of_a_translation_is_the_beam_mass(subtests):
    for name in BEAMS:
        with subtests.test(beam=name):
            beam = _beam(name)
            rho = 7.8
            mass = rho * beam.beam.area * L

            M_e = beam.M_e(rho)

            translation = beam.field(u=lambda x: 0 * x + 1)
            assert rel_error(beam.energy(M_e, translation), mass) < 1e-12
            if beam.dim > 1:
                lateral = beam.field(v=lambda x: 0 * x + 1)
                assert rel_error(beam.energy(M_e, lateral), mass) < 1e-12


def _local_N(groupElem, dim: int, matrixType):
    return EulerBernoulli.N(groupElem, dim, matrixType)


def test_BeamFormulation_compares_by_value():
    rebuilt = BeamFormulation(EulerBernoulli.N, EulerBernoulli.B)

    assert rebuilt == EulerBernoulli and rebuilt != Timoshenko
    assert BeamFormulation(_local_N, EulerBernoulli.B) != EulerBernoulli


def test_BeamFormulation_pickles_to_an_equal_value(subtests):
    for formulation in (EulerBernoulli, Timoshenko):
        with subtests.test(formulation=formulation):
            assert pickle.loads(pickle.dumps(formulation)) == formulation


def test_BeamFormulation_refuses_a_function_that_is_not_module_level(subtests):
    def nested(groupElem, dim, matrixType):
        return EulerBernoulli.B(groupElem, dim, matrixType)

    for name, B in (
        ("lambda", lambda *args: EulerBernoulli.B(*args)),
        ("nested", nested),
    ):
        with subtests.test(B=name):
            with pytest.raises(TypeError, match="module-level"):
                BeamFormulation(EulerBernoulli.N, B)


def test_Compute_InternalForces_of_a_stretch_is_E_A_eps(subtests):
    a = 0.01
    for name in BEAMS:
        with subtests.test(beam=name):
            beam = _beam(name)
            forces = _forces(beam, beam.field(u=lambda x: a * x))

            expected = np.zeros(forces.shape[-1])
            expected[0] = E * beam.beam.area * a
            assert np.abs(forces - expected).max() < 1e-9 * expected[0]


def test_Euler_Bernoulli_Compute_InternalForces_recovers_the_shear_by_equilibrium(
    subtests,
):
    """A tip-load deflection v = c x² (3L - x): Mz = EI v'', Ty = -dMz/dx = 6 c EI, exact on SEG2 and SEG3; likewise Tz = -dMy/dx."""
    c = 0.01
    for dim in (2, 3):
        for elemType in (ElemType.SEG2, ElemType.SEG3):
            with subtests.test(dim=dim, elemType=str(elemType)):
                beam = Beam(dim, EulerBernoulli, elemType)
                model = beam.beam
                deflection = lambda x: c * x**2 * (3 * L - x)
                slope = lambda x: c * x * (6 * L - 3 * x)
                field = {"v": deflection, "rz": slope}
                if dim == 3:
                    field |= {"w": deflection, "ry": lambda x: -slope(x)}
                forces = _forces(beam, beam.field(**field))

                Ty = 6 * c * E * model.Iz
                if dim == 2:
                    rows = {"Mz": 1, "Ty": 2}
                else:
                    rows = {"My": 2, "Mz": 3, "Ty": 4, "Tz": 5}
                scale = 6 * c * E * model.Iz * L
                assert np.abs(forces[:, :, rows["Ty"]] - Ty).max() < 1e-9 * scale
                if dim == 3:
                    Tz = 6 * c * E * model.Iy
                    assert (
                        np.abs(forces[:, :, rows["Tz"]] - Tz).max() < 1e-9 * scale * 2
                    )


def test_Euler_Bernoulli_Compute_InternalForces_refuses_a_one_point_rule(subtests):
    """The shear is -dM/dx through a fit of M at the rule's points: one point has no slope."""
    for dim in (2, 3):
        with subtests.test(dim=dim):
            beam = Beam(dim, EulerBernoulli, ElemType.SEG2)
            u = beam.field(v=lambda x: x**2)
            with pytest.raises(ValueError, match="at least 2"):
                _forces(beam, u, MatrixType.rigi)


def test_Timoshenko_Compute_InternalForces_of_a_uniform_shear_is_k_G_A_gamma(subtests):
    gamma = 0.01
    for name in ("2D Timoshenko", "3D Timoshenko"):
        with subtests.test(beam=name):
            beam = _beam(name)
            model = beam.beam
            forces = _forces(beam, beam.field(v=lambda x: gamma * x))

            Ty = forces[:, :, BeamFormulation.STRAINS[beam.dim].index("gy")]
            expected = model.ky * model.mu * model.area * gamma
            assert np.abs(Ty - expected).max() < 1e-9 * expected
