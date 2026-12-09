# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Energies of affine beam fields are exact: uᵀ K u = L · (closed-form energy density)."""

import functools
import pickle

import numpy as np

from easyfea import models
from easyfea.fem import ElemType, FeArray, MatrixType, Mesher
from easyfea.fem._structural import get_frame
from easyfea.geoms import Domain, Line
import pytest

from easyfea.models.beam.formulations import BeamFormulation, EulerBernoulli, Timoshenko

from tests._numerics import quadratic_form, rel_error

L = 2.0
E, v = 210.0, 0.3


class Beam:
    """A straight beam of length L at `angle` degrees from x, in the xy plane, on a plain `elem_type` group."""

    def __init__(
        self,
        dim: int,
        formulation,
        elem_type: ElemType = ElemType.SEG3,
        angle: float = 0.0,
    ):
        contour = Domain((-0.05, -0.1), (0.05, 0.1))
        section = contour.create_mesh_2d([], ElemType.QUAD4, is_organised=True)
        axis = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
        line = Line((0, 0), tuple(L * axis), L / 4)
        self.beam = models.beam.Isotropic(
            dim,
            line,
            section,
            E,
            v,
            formulation=formulation,
        )
        self.beam.ky = self.beam.kz = 5 / 6
        mesh = Mesher().create_mesh_beams([self.beam], elem_type=elem_type)
        self.dim = dim
        self.groupElem = mesh.group_elem
        self.x = mesh.coord[:, :2] @ axis
        self.frame_e = get_frame(self.groupElem, self.beam.y_axis)

    def k_e(self) -> np.ndarray:
        formulation = self.beam.formulation
        return formulation.compute_element_stiffness(
            self.groupElem, self.beam.get_stiffness_matrix(), self.frame_e
        )

    def m_e(self, rho: float) -> np.ndarray:
        formulation = self.beam.formulation
        M = self.beam.get_mass_matrix()
        return formulation.compute_element_mass(self.groupElem, M, self.frame_e, rho)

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

    def energy(self, k_e: np.ndarray, u: np.ndarray) -> float:
        return quadratic_form(self.groupElem, k_e, u)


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
    beam: Beam, u: np.ndarray, matrix_type: MatrixType = MatrixType.BEAM
) -> np.ndarray:
    """The formulation's internal forces (ne, nq, dpn) of the nodal field `u`, at `matrix_type`'s rule."""
    group_elem = beam.groupElem
    nq = group_elem.get_quadrature(matrix_type).num_quadrature_points
    u_e_q = FeArray.repeat_over_quadrature_points(
        group_elem.locate_sol(u, len(BeamFormulation.UNKNOWNS[beam.dim])), nq
    )
    forces = beam.beam.formulation.compute_internal_forces(
        group_elem, beam.beam.get_stiffness_matrix(), beam.frame_e, u_e_q, matrix_type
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


def test_compute_element_stiffness_energy_of_stretch_and_uniform_curvature(subtests):
    for name in BEAMS:
        with subtests.test(beam=name):
            beam = _beam(name)
            u, expected = _bending(beam)

            assert rel_error(beam.energy(beam.k_e(), u), expected) < 1e-9


def test_timoshenko_compute_element_stiffness_energy_of_a_uniform_shear(subtests):
    """v = γ x without rotation: uniform shear, its energy kGA γ² L."""
    gamma = 0.01
    for name in ("2D Timoshenko", "3D Timoshenko"):
        with subtests.test(beam=name):
            beam = _beam(name)
            model = beam.beam
            u = beam.field(v=lambda x: gamma * x)
            expected = model.ky * model.mu * model.area * gamma**2 * L

            assert rel_error(beam.energy(beam.k_e(), u), expected) < 1e-9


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


def _integrate_bt_db(group_elem, B_e_q, D: np.ndarray, matrix_type) -> np.ndarray:
    """``∫ Bᵀ D B`` at `matrix_type`'s points, (ne, n, n)."""
    wj_e_q = group_elem.get_weighted_jacobian(matrix_type)
    ne, nq = wj_e_q.shape
    D_e_q = FeArray.broadcast(D, ne, nq, tensor_shape=D.shape)
    return (wj_e_q * (B_e_q.T @ D_e_q @ B_e_q)).integrate()


def _get_selective_reduced_k_e(group_elem, D: np.ndarray, dim: int) -> np.ndarray:
    """Local Timoshenko K with the strains taken straight from N and dN: bending rows at ``MatrixType.BEAM``, shear rows at ``MatrixType.BEAM_SHEAR``."""
    strains = _TIMOSHENKO_STRAINS[dim]
    dof_n = len(strains)
    num_bending = {1: 1, 2: 2, 3: 4}[dim]
    parts = {
        MatrixType.BEAM: list(range(num_bending)),
        MatrixType.BEAM_SHEAR: list(range(num_bending, dof_n)),
    }
    k_e = np.zeros(
        (
            group_elem.num_elements,
            dof_n * group_elem.num_nodes_per_element,
            dof_n * group_elem.num_nodes_per_element,
        )
    )
    for matrix_type, rows in parts.items():
        if not rows:
            continue
        values = {
            "N": group_elem.get_shape_functions_ref(matrix_type)[np.newaxis, :, 0],
            "dN": np.asarray(group_elem.get_shape_derivatives(matrix_type, 1))[:, :, 0],
        }
        nq = values["dN"].shape[1]
        B_e_q = np.zeros((group_elem.num_elements, nq, len(rows), k_e.shape[-1]))
        for r, row in enumerate(rows):
            for unknown, name, sign in strains[row]:
                B_e_q[:, :, r, unknown::dof_n] += sign * values[name]
        B_e_q = FeArray.asfearray(B_e_q)
        k_e += _integrate_bt_db(group_elem, B_e_q, D[np.ix_(rows, rows)], matrix_type)
    return k_e


@functools.cache
def _timoshenko(dim: int, elem_type: ElemType) -> Beam:
    return Beam(dim, Timoshenko, elem_type)


def test_timoshenko_compute_element_stiffness_is_the_selective_reduced_k(subtests):
    for elem_type in ElemType.get_list_elem_type(1):
        for dim in (1, 2, 3):
            with subtests.test(elem_type=elem_type.name, dim=dim):
                beam = _timoshenko(dim, elem_type)
                D = beam.beam.get_stiffness_matrix()

                expected = _get_selective_reduced_k_e(beam.groupElem, D, dim)

                assert rel_error(beam.k_e(), expected) < 1e-12


def test_timoshenko_b_gives_the_selective_reduced_k_at_any_exact_rule(subtests):
    """Its shear rows are an assumed strain: sampled at the ``BEAM_SHEAR`` points, interpolated to the rule's."""
    for elem_type in ElemType.get_list_elem_type(1):
        for dim in (1, 2, 3):
            beam = _timoshenko(dim, elem_type)
            group_elem = beam.groupElem
            D = beam.beam.get_stiffness_matrix()
            expected = _get_selective_reduced_k_e(group_elem, D, dim)
            rules = (MatrixType.BEAM_SHEAR, MatrixType.MASS, MatrixType.BEAM)
            for matrix_type in rules:
                with subtests.test(elem_type=elem_type.name, dim=dim, rule=matrix_type):
                    B_e_q = Timoshenko.B(group_elem, dim, matrix_type)

                    k_e = _integrate_bt_db(group_elem, B_e_q, D, matrix_type)

                    assert rel_error(k_e, expected) < 1e-12


def test_compute_element_stiffness_leaves_rigid_motions_free(subtests):
    for name in BEAMS:
        with subtests.test(beam=name):
            beam = _beam(name)
            translation = beam.field(u=lambda x: 0 * x + 1)
            if beam.dim > 1:
                translation += beam.field(v=lambda x: 0 * x + 1)
                rotation = beam.field(v=lambda x: 0.1 * x, rz=lambda x: 0 * x + 0.1)
            else:
                rotation = translation

            k_e = beam.k_e()

            scale = np.abs(k_e).max()
            assert abs(beam.energy(k_e, translation)) < 1e-10 * scale
            assert abs(beam.energy(k_e, rotation)) < 1e-10 * scale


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
def _two_elements(elem_type: ElemType):
    """(group_elem, x): two elements along x, of lengths 1 and 2.5, so that a hard-coded length shows."""
    contour = Domain((-0.05, -0.1), (0.05, 0.1))
    section = contour.create_mesh_2d([], ElemType.QUAD4, is_organised=True)
    lines = [Line((0, 0), (1, 0), 1.0), Line((1, 0), (3.5, 0), 2.5)]
    list_beam = [models.beam.Isotropic(1, line, section, E, v) for line in lines]
    mesh = Mesher().create_mesh_beams(list_beam, elem_type=elem_type)
    assert mesh.num_elements == 2
    return mesh.group_elem, mesh.coord[:, 0]


def test_b_is_zero_on_rigid_motions_and_one_on_a_constant_strain(subtests):
    """Rigid body motions give ``B·u = 0``; a constant strain gives 1 on its row and 0 on the others, for every row not identically zero (patch test)."""
    for formulation in (EulerBernoulli, Timoshenko):
        for elem_type in ElemType.get_list_elem_type(1):
            group_elem, x = _two_elements(elem_type)
            for dim, unknowns in UNKNOWNS.items():
                for matrix_type in (MatrixType.BEAM, MatrixType.MASS):
                    B_e_q = formulation.B(group_elem, dim, matrix_type)
                    for name, row, field in _fields(dim):
                        if row is not None and not np.any(B_e_q[:, :, row]):
                            continue
                        with subtests.test(
                            formulation=formulation,
                            elem_type=elem_type.name,
                            dim=dim,
                            rule=matrix_type,
                            field=name,
                        ):
                            u_n = np.zeros((x.size, len(unknowns)))
                            for unknown, func in field.items():
                                u_n[:, unknowns.index(unknown)] = func(x)
                            u_e = group_elem.locate_sol(u_n.ravel(), len(unknowns))
                            u_e_q = FeArray.repeat_over_quadrature_points(
                                u_e, B_e_q.shape[1]
                            )

                            strains = np.asarray(B_e_q @ u_e_q)

                            expected = np.zeros(len(unknowns))
                            if row is not None:
                                expected[row] = 1.0
                            assert np.abs(strains - expected).max() < 1e-8


def test_compute_element_stiffness_and_mass_of_an_inclined_beam(subtests):
    """At 30° from x: the energy of `_bending`, and the mass of a lateral translation, in the beam's frame."""
    rho = 7.8
    for name in BEAMS:
        if name == "1D":
            continue
        with subtests.test(beam=name):
            beam = Beam(*BEAMS[name], angle=30.0)
            u, expected = _bending(beam)
            lateral = beam.field(v=np.ones_like)

            assert rel_error(beam.energy(beam.k_e(), u), expected) < 1e-9
            mass = rho * beam.beam.area * L
            assert rel_error(beam.energy(beam.m_e(rho), lateral), mass) < 1e-12


def test_compute_element_mass_of_a_translation_is_the_beam_mass(subtests):
    for name in BEAMS:
        with subtests.test(beam=name):
            beam = _beam(name)
            rho = 7.8
            mass = rho * beam.beam.area * L

            m_e = beam.m_e(rho)

            translation = beam.field(u=lambda x: 0 * x + 1)
            assert rel_error(beam.energy(m_e, translation), mass) < 1e-12
            if beam.dim > 1:
                lateral = beam.field(v=lambda x: 0 * x + 1)
                assert rel_error(beam.energy(m_e, lateral), mass) < 1e-12


def _local_n(group_elem, dim: int, matrix_type):
    return EulerBernoulli.N(group_elem, dim, matrix_type)


def test_beam_formulation_compares_by_value():
    rebuilt = BeamFormulation(EulerBernoulli.N, EulerBernoulli.B)

    assert rebuilt == EulerBernoulli and rebuilt != Timoshenko
    assert BeamFormulation(_local_n, EulerBernoulli.B) != EulerBernoulli


def test_beam_formulation_pickles_to_an_equal_value(subtests):
    for formulation in (EulerBernoulli, Timoshenko):
        with subtests.test(formulation=formulation):
            assert pickle.loads(pickle.dumps(formulation)) == formulation


def test_beam_formulation_refuses_a_function_that_is_not_module_level(subtests):
    def nested(group_elem, dim, matrix_type):
        return EulerBernoulli.B(group_elem, dim, matrix_type)

    for name, B in (
        ("lambda", lambda *args: EulerBernoulli.B(*args)),
        ("nested", nested),
    ):
        with subtests.test(B=name):
            with pytest.raises(TypeError, match="module-level"):
                BeamFormulation(EulerBernoulli.N, B)


def test_compute_internal_forces_of_a_stretch_is_e_a_eps(subtests):
    a = 0.01
    for name in BEAMS:
        with subtests.test(beam=name):
            beam = _beam(name)
            forces = _forces(beam, beam.field(u=lambda x: a * x))

            expected = np.zeros(forces.shape[-1])
            expected[0] = E * beam.beam.area * a
            assert np.abs(forces - expected).max() < 1e-9 * expected[0]


def test_euler_bernoulli_compute_internal_forces_recovers_the_shear_by_equilibrium(
    subtests,
):
    """A tip-load deflection v = c x² (3L - x): Mz = EI v'', Ty = -dMz/dx = 6 c EI, exact on SEG2 and SEG3; likewise Tz = -dMy/dx."""
    c = 0.01
    for dim in (2, 3):
        for elem_type in (ElemType.SEG2, ElemType.SEG3):
            with subtests.test(dim=dim, elem_type=str(elem_type)):
                beam = Beam(dim, EulerBernoulli, elem_type)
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


def test_euler_bernoulli_compute_internal_forces_refuses_a_one_point_rule(subtests):
    """The shear is -dM/dx through a fit of M at the rule's points: one point has no slope."""
    for dim in (2, 3):
        with subtests.test(dim=dim):
            beam = Beam(dim, EulerBernoulli, ElemType.SEG2)
            u = beam.field(v=lambda x: x**2)
            with pytest.raises(ValueError, match="at least 2"):
                _forces(beam, u, MatrixType.RIGI)


def test_timoshenko_compute_internal_forces_of_a_uniform_shear_is_k_g_a_gamma(subtests):
    gamma = 0.01
    for name in ("2D Timoshenko", "3D Timoshenko"):
        with subtests.test(beam=name):
            beam = _beam(name)
            model = beam.beam
            forces = _forces(beam, beam.field(v=lambda x: gamma * x))

            Ty = forces[:, :, BeamFormulation.STRAINS[beam.dim].index("gy")]
            expected = model.ky * model.mu * model.area * gamma
            assert np.abs(Ty - expected).max() < 1e-9 * expected
