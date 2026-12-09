# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""`examples/WeakForms` against their closed form or the dedicated simulation."""

import numpy as np
import pytest

from easyfea import ElemType, Mesh, models, simulations, SolverType
from easyfea.fem import BiLinearForm, FeArray, Field, LinearForm, sym_grad, trace
from easyfea.geoms import Domain

from tests._builders import quads_beside_tris
from tests._numerics import rel_error
from ._simus import laplacian_form
from . import _ranks

L, H = 120.0, 13.0
E, v = 210000.0, 0.3


def _poisson(mesh: Mesh, linear_form: LinearForm) -> simulations.WeakForms:
    """-Δu = f on the square, u = 0 on its edges."""
    field = Field(mesh.group_elem, 1)
    weak_forms = models.WeakForms(
        field, compute_k=laplacian_form(), compute_f=linear_form
    )
    simu = simulations.WeakForms(mesh, weak_forms)
    simu.solver = SolverType.SCIPY
    nodes_edges = mesh.get_nodes_tags(["L0", "L1", "L2", "L3"])
    simu.add_dirichlet(nodes_edges, [0], ["u"])
    simu.solve()
    return simu


def test_weak_forms_poisson1_is_thermal_under_a_unit_source(unit_square):
    mesh = unit_square(1 / 8, ElemType.TRI3)

    @LinearForm
    def unit(v: Field):
        return 1.0 * v

    simu = _poisson(mesh, unit)

    thermal = simulations.Thermal(mesh, models.Thermal(k=1.0))
    thermal.solver = SolverType.SCIPY
    nodes_edges = mesh.get_nodes_tags(["L0", "L1", "L2", "L3"])
    thermal.add_dirichlet(nodes_edges, [0], ["t"])
    thermal.add_volume_load(mesh.nodes, [1.0], ["t"])
    thermal.solve()
    assert np.abs(simu.u).max() > 0
    assert rel_error(simu.u, thermal.thermal) < 1e-12


def test_weak_forms_on_one_group_of_two_leaves_the_other_group_known():
    mesh = quads_beside_tris(ElemType.QUAD4, ElemType.TRI3)
    field = Field(mesh.dict_group_elem[ElemType.QUAD4], 1)
    weak_forms = models.WeakForms(field, compute_k=laplacian_form())
    simu = simulations.WeakForms(mesh, weak_forms)
    simu.solver = SolverType.SCIPY
    nodes_left = mesh.get_nodes_conditions(lambda x, y, z: x == 0)
    simu.add_dirichlet(nodes_left, [1], ["u"])

    simu.solve()

    on_quads = np.unique(field.group_elem.connect)
    tris_only = np.setdiff1d(mesh.nodes, on_quads)
    assert rel_error(simu.u[on_quads], 1.0) < 1e-10
    assert np.array_equal(simu.u[tris_only], np.zeros(tris_only.size))


def _poisson2_error(mesh: Mesh) -> float:
    """Nodal error against sin πx sin πy / 2π²."""

    @LinearForm
    def source(v: Field):
        x, y, _ = v.get_coords()
        return np.sin(np.pi * x) * np.sin(np.pi * y) * v

    simu = _poisson(mesh, source)

    x, y, _ = mesh.coord.T
    exact = np.sin(np.pi * x) * np.sin(np.pi * y) / (2 * np.pi**2)
    return rel_error(simu.u, exact)


def test_weak_forms_poisson2_converges_at_the_element_order(subtests, unit_square):
    """Nodal values converge at least as h^(order + 1)."""
    for elem_type, order in ((ElemType.TRI3, 1), (ElemType.TRI6, 2)):
        with subtests.test(elem_type=str(elem_type)):
            coarse = _poisson2_error(unit_square(1 / 4, elem_type))
            fine = _poisson2_error(unit_square(1 / 8, elem_type))

            assert np.log2(coarse / fine) > order + 1 - 0.1


def _elastic_forms(mesh: Mesh, rho: float = 0.0, damping: float = 0.0):
    """The linear elastic K, and with `rho` the mass M and Rayleigh C = damping·(K + M)."""
    material = models.elastic.Isotropic(2, E, v, plane_stress=True)
    lmbda, mu = material.get_lambda(), material.get_mu()
    field = Field(mesh.group_elem, 2)

    def s(u: Field) -> FeArray:
        eps = sym_grad(u)
        return 2 * mu * eps + lmbda * trace(eps) * np.eye(2)

    @BiLinearForm
    def compute_k(u: Field, v: Field):
        return s(u).ddot(sym_grad(v))

    @BiLinearForm
    def compute_m(u: Field, v: Field):
        return rho * u.dot(v)

    @BiLinearForm
    def compute_c(u: Field, v: Field):
        return damping * (compute_k(u, v) + compute_m(u, v))

    if rho == 0.0:
        return models.WeakForms(field, compute_k), material
    return models.WeakForms(field, compute_k, compute_c, compute_m), material


def _cantilever_mesh(elem_type: ElemType) -> Mesh:
    domain = Domain((0, 0), (L, H), H / 3)
    return domain.mesh_2d([], elem_type, is_organised=True)


def _bend(simu: simulations._Simu, mesh: Mesh) -> None:
    simu.solver = SolverType.SCIPY
    nodes_x0 = mesh.get_nodes_conditions(lambda x, y, z: x == 0)
    nodes_xl = mesh.get_nodes_conditions(lambda x, y, z: x == L)
    simu.add_dirichlet(nodes_x0, [0, 0], simu.get_unknowns())
    simu.add_surface_load(nodes_xl, [-800 / H], ["y"])


def test_weak_forms_linear_elasticity1_is_elastic():
    mesh = _cantilever_mesh(ElemType.QUAD9)
    weak_forms, material = _elastic_forms(mesh)
    simu = simulations.WeakForms(mesh, weak_forms)
    elastic = simulations.Elastic(mesh, material)

    for s in (simu, elastic):
        _bend(s, mesh)
        s.solve()

    assert rel_error(simu.u, elastic.displacement) < 1e-10


def _dynamic_pair() -> tuple[simulations.WeakForms, simulations.Elastic]:
    """`LinearElasticity2` and its Elastic twin, bent statically then released under Newmark."""
    rho, damping, dt = 8.1e-6, 1e-3, 0.01
    mesh = _cantilever_mesh(ElemType.QUAD4)
    weak_forms, material = _elastic_forms(mesh, rho, damping)
    simu = simulations.WeakForms(mesh, weak_forms)
    elastic = simulations.Elastic(mesh, material)
    elastic.rho = rho
    elastic.set_rayleigh_damping_coefs(coef_m=damping, coef_k=damping)
    nodes_x0 = mesh.get_nodes_conditions(lambda x, y, z: x == 0)
    for s in (simu, elastic):
        _bend(s, mesh)
        s.solve()
        s.reset_bc()
        s.solver_set_hyperbolic_algorithm(dt)
        s.add_dirichlet(nodes_x0, [0, 0], ["x", "y"])
        s.solve()
        s.solve()
    return simu, elastic


def test_weak_forms_linear_elasticity2_is_elastic_in_dynamics():
    simu, elastic = _dynamic_pair()

    assert rel_error(simu.u, elastic.displacement) < 1e-10


def test_weak_forms_weak_forms_is_the_given_model(unit_square):
    mesh = unit_square(1 / 2, ElemType.TRI3)
    weak_forms = models.WeakForms(Field(mesh.group_elem, 1), laplacian_form())

    assert simulations.WeakForms(mesh, weak_forms).weak_forms is weak_forms


def test_weak_forms_rejects_a_model_that_is_not_weak_forms(unit_square):
    mesh = unit_square(1 / 2, ElemType.TRI3)

    with pytest.raises(AssertionError, match="weak"):
        simulations.WeakForms(mesh, models.Thermal(1.0))


def test_weak_forms_u_is_the_nodal_solution():
    simu, elastic = _dynamic_pair()

    assert simu.u.shape == (simu.mesh.num_nodes * 2,)
    assert np.array_equal(simu.u, simu.result("u"))


def test_weak_forms_v_is_the_velocity():
    simu, elastic = _dynamic_pair()

    assert np.abs(simu.v).max() > 0
    assert rel_error(simu.v, elastic.speed) < 1e-8


def test_weak_forms_a_is_the_acceleration():
    simu, elastic = _dynamic_pair()

    assert rel_error(simu.a, elastic.accel) < 1e-8


def test_weak_forms_components_split_their_field(subtests):
    simu, _ = _dynamic_pair()
    for field in ("u", "v", "a"):
        with subtests.test(field=field):
            values = getattr(simu, field).reshape(-1, 2)

            assert np.array_equal(simu.result(f"{field}x"), values[:, 0])
            assert np.array_equal(simu.result(f"{field}y"), values[:, 1])


def test_weak_forms_nonlinear_solve_of_a_linear_form_is_the_linear_solve():
    mesh = _cantilever_mesh(ElemType.QUAD4)
    weak_forms, _ = _elastic_forms(mesh)
    linear = simulations.WeakForms(mesh, weak_forms)
    nonlinear = simulations.WeakForms(
        mesh, weak_forms, is_nonlinear=True, tol_conv=1e-8
    )

    for s in (linear, nonlinear):
        _bend(s, mesh)
        s.solve()

    assert nonlinear.is_nonlinear
    assert rel_error(nonlinear.u, linear.u) < 1e-10


# ----------------------------------------------
# Over the ranks, `make test-mpi`
# ----------------------------------------------


@pytest.mark.mpi
@pytest.mark.usefixtures("petsc")
def test_weak_forms_solve_over_the_ranks_matches_the_serial_solve():
    _ranks.check_solve("weakforms")
    _ranks.check_gather("weakforms")
