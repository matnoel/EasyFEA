# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""simulations.Inelastic, driven by behaviors written on the contract. Skipped whole when jax is absent."""

import numpy as np
import pytest

from easyfea import ElemType, Mesh, models, simulations
from easyfea.fem import MatrixType
from easyfea.solvers import Newton
from easyfea.geoms import Domain
from easyfea.models.elastic import Isotropic
from easyfea.models.inelastic import (
    _Behavior,
    MaterialPoint,
    Maxwell,
    Norton,
    Plasticity,
)
from easyfea.models.inelastic.isotropic_hardening import Linear as LinearHardening
from easyfea.models.inelastic.isotropic_hardening import Perfect
from easyfea.models.inelastic.yield_surfaces import VonMises

from tests._numerics import rel_error, nearest_rows
from tests.models._reference import ALPHA, ThermoElastic
from . import _reference
from ._fields import (
    STRAIN_NAMES,
    STRESS_NAMES,
    affine_u,
    assert_same_results,
    bar_mesh,
    component,
    result_e,
    unit_slab,
    unit_square,
)
from . import _ranks

pytest.importorskip("jax")

L, H = 120.0, 13.0
E, nu = 210000.0, 0.3
ELASTIC = Isotropic(3, E=E, v=nu)
G, TAU, DT = [0.3, 0.2], [1.0, 10.0], 0.5


class Linear(_Behavior):
    def update(
        self,
        eps,
        z,
        dt,
        **external,
    ):
        return self.stress(eps, z), z

    def stress(self, eps, z, **external):
        return self.C @ eps


@pytest.fixture(scope="module")
def mesh_2d():
    """4 QUAD4 in a row."""
    domain = Domain((0, 0), (L, H), L / 4)
    return domain.create_mesh_2d([], ElemType.QUAD4)


@pytest.fixture(scope="module")
def mesh_fine():
    domain = Domain((0, 0), (L, H), L / 8)
    return domain.create_mesh_2d([], ElemType.QUAD4)


@pytest.fixture(scope="module")
def mesh_3d():
    """4 HEXA8 in a row."""
    domain = Domain((0, 0), (L, H), L / 4)
    return domain.create_mesh_extrusion([], [0, 0, H], [1], ElemType.HEXA8)


def _isotropic_2d(plane_stress: bool = False) -> Isotropic:
    return Isotropic(
        2,
        E=E,
        v=nu,
        plane_stress=plane_stress,
        thickness=H,
    )


def _pull(simu, mesh: Mesh, u: float = 1.0) -> None:
    """Clamped at x=0, pulled at x=L."""
    simu.reset_bc()
    nodes_clamped = mesh.get_nodes_where(lambda x, y, z: x == 0)
    nodes_pulled = mesh.get_nodes_where(lambda x, y, z: x == L)
    simu.add_dirichlet(nodes_clamped, [0] * mesh.dim, simu.get_unknowns())
    simu.add_dirichlet(nodes_pulled, [u], ["x"])
    simu.solve()


def _relax(mesh: Mesh, nstep: int, plane_stress: bool = True):
    behavior = Maxwell(_isotropic_2d(plane_stress), G, TAU)
    simu = simulations.Inelastic(mesh, behavior)
    simu.dt = DT
    for _ in range(nstep):
        _pull(simu, mesh)
        simu.save_iter()
    return simu


def _linear_and_elastic(
    elastic: Isotropic, mesh: Mesh
) -> tuple[simulations.Inelastic, simulations.Elastic]:
    """`Linear` on Inelastic and `elastic` on Elastic, both pulled."""
    simu = simulations.Inelastic(mesh, Linear(elastic))
    ref = simulations.Elastic(mesh, elastic)
    _pull(simu, mesh)
    _pull(ref, mesh)
    return simu, ref


def test_inelastic_linear_behavior_matches_elastic_in_2d(subtests, mesh_2d: Mesh):
    for plane_stress in (False, True):
        with subtests.test(plane_stress=plane_stress):
            elastic = _isotropic_2d(plane_stress)
            simu, ref = _linear_and_elastic(elastic, mesh_2d)

            assert rel_error(simu.displacement, ref.displacement) < 1e-12
            assert rel_error(simu.get_result("Svm"), ref.get_result("Svm")) < 1e-12


def test_inelastic_heterogeneous_linear_behavior_matches_elastic():
    """One group, so that E can be given per element."""
    domain = Domain((0, 0), (L, H), L / 4)
    mesh = domain.create_mesh_2d([], ElemType.QUAD4, is_organised=True)
    group = mesh.group_elem
    E_e = np.where(group.coord[group.connect].mean(1)[:, 0] < L / 2, E / 3, E)
    elastic = Isotropic(2, E=E_e, v=nu, thickness=H)
    simu, ref = _linear_and_elastic(elastic, mesh)

    assert rel_error(simu.displacement, ref.displacement) < 1e-12
    assert rel_error(simu.get_result("Svm"), ref.get_result("Svm")) < 1e-12


def test_inelastic_linear_behavior_matches_elastic_in_3d(mesh_3d: Mesh):
    simu, ref = _linear_and_elastic(ELASTIC, mesh_3d)

    assert rel_error(simu.displacement, ref.displacement) < 1e-12


def test_inelastic_dt_relaxes_maxwell_by_one_scalar(subtests, mesh_2d: Mesh):
    """Every branch carries a fraction of the same C, so the field scales by r(n) at held displacement."""
    nstep = 4
    g, tau = np.array(G), np.array(TAU)

    def r(n):
        return 1 - g.sum() + g @ (1 + DT / tau) ** -n

    for plane_stress in (False, True):
        with subtests.test(plane_stress=plane_stress):
            simu = _relax(mesh_2d, nstep, plane_stress)

            sxx = [simu.get_result("Sxx", at_nodes=False, iter=i) for i in range(nstep)]
            for n in range(1, nstep):
                expected = r(n + 1) / r(1) * sxx[0]
                assert np.allclose(sxx[n], expected, rtol=1e-10, atol=1e-8)


def test_inelastic_stress_is_the_same_before_and_after_save_iter(mesh_2d: Mesh):
    simu = _relax(mesh_2d, 1)
    _pull(simu, mesh_2d)
    trial = simu.get_result("Sxx", at_nodes=False)
    simu.save_iter()

    assert np.allclose(simu.get_result("Sxx", at_nodes=False), trial, rtol=1e-12)
    # asking again does not step the material on
    assert np.allclose(simu.get_result("Sxx", at_nodes=False), trial, rtol=1e-12)


def test_inelastic_reading_a_result_leaves_the_stress_alone(
    subtests, mesh_2d: Mesh, mesh_3d: Mesh
):
    """The shear components carry a sqrt(2) that reading them must not strip from the committed stress."""
    for mesh in (mesh_2d, mesh_3d):
        with subtests.test(dim=mesh.dim):
            behavior = Linear(Isotropic(mesh.dim, E=E, v=nu, thickness=H))
            simu = simulations.Inelastic(mesh, behavior)
            _pull(simu, mesh)
            simu.save_iter()
            first = simu.get_result("Sxy", at_nodes=False)
            simu.get_result("Svm", at_nodes=False)

            assert np.allclose(
                simu.get_result("Sxy", at_nodes=False), first, rtol=1e-12
            )


def test_inelastic_stepping_on_from_a_restored_iteration_reproduces_the_history(
    mesh_2d: Mesh,
):
    simu = _relax(mesh_2d, 3)
    last = simu.get_result("Sxx", at_nodes=False)

    simu.set_iter(1)
    _pull(simu, mesh_2d)
    simu.save_iter()

    assert np.allclose(simu.get_result("Sxx", at_nodes=False), last, rtol=1e-12)


def test_inelastic_writing_into_the_live_state_leaves_the_saved_iteration_alone(
    mesh_2d: Mesh,
):
    simu = _thermo(mesh_2d, plane_stress=True)
    simu.set_external(T=10.0)
    _pull(simu, mesh_2d, 0.0)
    simu.save_iter()
    saved = {k: np.array(v) for k, v in simu._get_dict_results(0).items() if "/" in k}

    assert saved

    for restore in (False, True):
        if restore:
            simu.set_iter(0)
        for internal in simu._state.dict_internals.values():
            for v in internal.values():
                v[:] = np.nan
        for v in simu._state.dict_solved_externals.values():
            v[:] = np.nan

        for key, v in simu._get_dict_results(0).items():
            if key in saved:
                assert np.array_equal(v, saved[key]), (key, restore)


def test_inelastic_without_internal_variables_saves_none(mesh_2d: Mesh):
    """Plane strain, since plane stress keeps eps_zz."""
    simu = simulations.Inelastic(mesh_2d, Linear(_isotropic_2d()))
    _pull(simu, mesh_2d)
    simu.save_iter()

    results = simu.set_iter(-1)
    assert results is not None
    assert not any(key.startswith("internal") for key in results)


def test_inelastic_survives_save_and_load_simu(mesh_2d: Mesh, tmp_path):
    simu = _relax(mesh_2d, 2)
    simu.save(str(tmp_path))

    loaded = simulations.load_simu(str(tmp_path))
    for s in (loaded, simu):
        _pull(s, mesh_2d)
        s.save_iter()

    assert np.allclose(loaded.get_result("Sxx"), simu.get_result("Sxx"), rtol=1e-12)


SIGMA_Y, HM = 250.0, 2000.0


def _pull_bar(simu, eps_xx: float, save: bool = True) -> None:
    """On symmetry rollers, so the stress stays uniaxial."""
    simu.reset_bc()
    _reference.pull_bar(simu, eps_xx * L)
    simu.solve()
    if save:
        simu.save_iter()


def _plastic(elastic=ELASTIC) -> Plasticity:
    return Plasticity(elastic, VonMises(SIGMA_Y), LinearHardening(HM))


def test_inelastic_plastic_bar_matches_the_closed_form(subtests, mesh_3d: Mesh):
    """Without save_iter too: each Solve commits."""
    eps_target = 5 * SIGMA_Y / E
    expected = E * (SIGMA_Y + HM * eps_target) / (E + HM)
    for save in (True, False):
        with subtests.test(save=save):
            simu = simulations.Inelastic(mesh_3d, _plastic())
            for eps_xx in np.linspace(eps_target / 10, eps_target, 10):
                _pull_bar(simu, eps_xx, save)

            Sxx = simu.get_result("Sxx", at_nodes=False)
            assert np.allclose(Sxx, expected, rtol=1e-9)
            assert np.all(simu.get_result("p", at_nodes=False) > 0)


def test_inelastic_dt_relaxes_norton(mesh_3d: Mesh):
    """simu.dt reaches the material: held displacement, falling stress."""
    behavior = Norton(
        ELASTIC, VonMises(SIGMA_Y), LinearHardening(HM), A=1e-2, n=1.0, sigma_0=SIGMA_Y
    )
    simu = simulations.Inelastic(mesh_3d, behavior)
    simu.dt = 1.0
    history = []
    for _ in range(6):
        _pull_bar(simu, 5 * SIGMA_Y / E)
        history.append(float(np.mean(simu.get_result("Sxx", at_nodes=False))))

    assert history[-1] < history[0]
    assert np.all(np.diff(history) <= 1e-9)


# ----------------------------------------------
# Commit at Solve
# ----------------------------------------------


def test_inelastic_a_second_solve_under_the_same_load_is_one_more_step(mesh_3d: Mesh):
    """Rate-independent: nothing more flows. Viscous: one more dt of relaxation, as at a material point."""
    eps_xx = 5 * SIGMA_Y / E
    plastic = simulations.Inelastic(mesh_3d, _plastic())
    _pull_bar(plastic, eps_xx, save=False)
    p = plastic.get_result("p", at_nodes=False)
    _pull_bar(plastic, eps_xx, save=False)

    assert np.all(p > 0)
    assert np.allclose(plastic.get_result("p", at_nodes=False), p, rtol=1e-12)

    eps_xx = 1e-3
    viscous = simulations.Inelastic(mesh_3d, Maxwell(ELASTIC, 0.5, 1.0))
    viscous.dt = DT
    sxx = []
    for _ in range(2):
        _pull_bar(viscous, eps_xx, save=False)
        sxx.append(viscous.get_result("Sxx", at_nodes=False))
    ref = MaterialPoint(Maxwell(ELASTIC, 0.5, 1.0)).run(
        strain={"xx": np.full(2, eps_xx)}, dt=DT
    )

    assert np.all(sxx[1] < sxx[0])
    for n in range(2):
        assert np.allclose(sxx[n], ref["stress"][n, 0], rtol=1e-9)


def test_inelastic_an_unconverged_solve_commits_nothing(mesh_2d: Mesh):
    """On the clamped plate: the uniaxial bar converges in one iteration whatever the load."""
    simu = simulations.Inelastic(mesh_2d, _plastic(_isotropic_2d()))
    _pull(simu, mesh_2d, 0.5)
    p = simu.get_result("p", at_nodes=False)
    simu.set_solver_nonlinear_strategy(
        Newton(abs_tol=1e-6, rel_tol=1e-10, inc_tol=1e-11, max_iter=2)
    )

    with pytest.raises(AssertionError, match="Newton did not converge"):
        _pull(simu, mesh_2d, 2.0)
    assert p.max() > 0
    assert np.allclose(simu.get_result("p", at_nodes=False), p, rtol=1e-12)


NEW_MESHES = {
    "finer": (L / 8, ElemType.QUAD4),
    "other element type": (L / 4, ElemType.TRI3),
    "same mesh rebuilt": (L / 4, ElemType.QUAD4),
}


def test_inelastic_internal_variables_are_reset_by_a_mesh_change(
    subtests, mesh_2d: Mesh
):
    elastic = _isotropic_2d()
    for name, (size, elem_type) in NEW_MESHES.items():
        with subtests.test(newMesh=name):
            domain = Domain((0, 0), (L, H), size)
            new_mesh = domain.create_mesh_2d([], elem_type)
            fresh = simulations.Inelastic(new_mesh, _plastic(elastic))
            _pull(fresh, new_mesh)
            simu = simulations.Inelastic(mesh_2d, _plastic(elastic))
            _pull(simu, mesh_2d)
            simu.mesh = new_mesh
            _pull(simu, new_mesh)

            assert np.allclose(
                simu.get_result("p", at_nodes=False),
                fresh.get_result("p", at_nodes=False),
                rtol=1e-12,
            )


def test_inelastic_internal_variables_are_reset_by_setting_the_same_mesh(
    mesh_2d: Mesh,
):
    simu = simulations.Inelastic(mesh_2d, _plastic(_isotropic_2d()))
    _pull(simu, mesh_2d, 0.5)
    p = simu.get_result("p", at_nodes=False)
    simu.mesh = simu.mesh

    assert not simu._state.dict_internals
    assert np.all(simu.get_result("p", at_nodes=False) == 0)
    _pull(simu, mesh_2d, 0.5)
    assert p.max() > 0
    assert np.allclose(simu.get_result("p", at_nodes=False), p, rtol=1e-12)


def test_inelastic_every_assembly_integrates_from_the_last_committed_state(
    mesh_2d: Mesh, monkeypatch
):
    """The internal state z handed to the behavior is the one the last Solve committed, never a Newton iterate's."""
    behavior = _plastic(_isotropic_2d())
    simu = simulations.Inelastic(mesh_2d, behavior)
    num_groups = len(mesh_2d.get_list_group_elem(2))

    calls: list[tuple[dict, dict]] = []
    integrate_behavior = behavior.integrate

    def spy(kinematics, z, dt=0.0, **external):
        out = integrate_behavior(kinematics, z, dt, **external)
        calls.append(
            (
                {k: np.array(v) for k, v in z.items()},
                {k: np.array(v) for k, v in out[2].items()},
            )
        )
        return out

    monkeypatch.setattr(behavior, "integrate", spy)

    # by element count, since the mesh has several groups
    committed: dict[int, dict] = {}
    for u in (0.2, 0.4, 0.6):
        calls.clear()
        _pull(simu, mesh_2d, u)

        assert len(calls) > num_groups  # assemblies, then the commit
        for z, _ in calls:
            ne = z["p"].shape[0]
            start = committed.get(ne, {k: np.zeros_like(v) for k, v in z.items()})
            assert all(np.array_equal(z[k], start[k]) for k in z)
        committed = {new["p"].shape[0]: new for _, new in calls[-num_groups:]}

    # the steps were not vacuous
    assert max(new["p"].max() for new in committed.values()) > 0


# ----------------------------------------------
# External variables
# ----------------------------------------------


def _thermo(mesh: Mesh, plane_stress: bool = False):
    return simulations.Inelastic(mesh, ThermoElastic(_isotropic_2d(plane_stress)))


def _heat(simu) -> None:
    """Free to expand on symmetry rollers."""
    simu.reset_bc()
    _reference.add_bar_supports(simu)
    simu.solve()


def test_inelastic_set_external_refuses_what_the_behavior_does_not_read(mesh_2d: Mesh):
    simu = _thermo(mesh_2d)
    with pytest.raises(AssertionError, match="reads no 'P'"):
        simu.set_external(P=1.0)
    with pytest.raises(AssertionError, match="scalar or a"):
        simu.set_external(T=np.ones(mesh_2d.num_nodes + 1))


def test_inelastic_set_external_scalar_is_a_uniform_nodal_field(mesh_2d: Mesh):
    scalar, nodal = _thermo(mesh_2d), _thermo(mesh_2d)
    scalar.set_external(T=20.0)
    nodal.set_external(T=np.full(mesh_2d.num_nodes, 20.0))
    _heat(scalar)
    _heat(nodal)

    assert np.allclose(scalar.displacement, nodal.displacement, rtol=1e-12)
    assert np.allclose(scalar.get_result("T"), 20.0)


def test_inelastic_uniform_heating_expands_freely(subtests, mesh_2d: Mesh):
    """No in-plane stress; eps = alpha T in plane stress, (1 + nu) alpha T in plane strain, where eps_zz = 0."""
    T = 20.0
    for plane_stress in (False, True):
        with subtests.test(plane_stress=plane_stress):
            simu = _thermo(mesh_2d, plane_stress)
            simu.set_external(T=T)
            _heat(simu)

            eps = ALPHA * T * (1 if plane_stress else 1 + nu)
            assert np.isclose(simu.get_result("ux").max(), eps * L, rtol=1e-10)
            assert np.isclose(simu.get_result("uy").max(), eps * H, rtol=1e-10)
            for result in ("Sxx", "Syy", "Sxy"):
                stress = simu.get_result(result, at_nodes=False)
                assert np.allclose(stress, 0.0, atol=1e-8)


def test_inelastic_external_is_for_the_next_solve_results_for_the_last(mesh_2d: Mesh):
    """Clamped, so that heating stresses it."""
    simu = _thermo(mesh_2d, plane_stress=True)
    simu.set_external(T=10.0)
    _pull(simu, mesh_2d, 0.0)
    sxx = simu.get_result("Sxx", at_nodes=False)

    simu.set_external(T=20.0)
    assert np.allclose(simu.get_result("Sxx", at_nodes=False), sxx, rtol=1e-12)
    assert np.allclose(simu.get_result("T"), 10.0)
    assert np.allclose(simu.external["T"], 20.0)
    simu.save_iter()
    assert np.allclose(simu.set_iter(0)["external/T"], 10.0)


def test_inelastic_save_iter_needs_the_external_variables(mesh_2d: Mesh):
    with pytest.raises(AssertionError, match="with set_external before"):
        _thermo(mesh_2d).save_iter()


def test_inelastic_external_variables_are_reset_by_a_mesh_change(
    mesh_2d: Mesh, mesh_fine: Mesh
):
    simu = _thermo(mesh_2d)
    simu.set_external(T=np.full(mesh_2d.num_nodes, 20.0))
    _heat(simu)
    simu.mesh = mesh_fine

    assert not simu.external
    with pytest.raises(AssertionError, match="external variables missing"):
        _heat(simu)
    simu.set_external(T=20.0)
    _heat(simu)
    assert np.allclose(simu.get_result("T"), 20.0)


def test_inelastic_external_variables_are_saved_with_each_iteration(
    mesh_2d: Mesh, tmp_path
):
    simu = _thermo(mesh_2d)
    for T in (10.0, 20.0):
        simu.set_external(T=T)
        _heat(simu)
        simu.save_iter()
    simu.save(str(tmp_path))
    loaded = simulations.load_simu(str(tmp_path))

    for s in (simu, loaded):
        for i, T in enumerate((10.0, 20.0)):
            s.set_iter(i)
            assert np.allclose(s.external["T"], T)
            assert np.isclose(s.get_result("ux").max(), (1 + nu) * ALPHA * T * L)


# ----------------------------------------------
# Members
# ----------------------------------------------


def test_inelastic_rejects_a_model_that_is_not_a_behavior(mesh_2d: Mesh):
    with pytest.raises(AssertionError, match="_Behavior"):
        simulations.Inelastic(mesh_2d, Isotropic(2))


def test_inelastic_dt_is_zero_until_set_and_never_negative(mesh_2d: Mesh):
    simu = simulations.Inelastic(mesh_2d, Linear(Isotropic(2, E=E, v=nu)))
    assert simu.dt == 0.0

    simu.dt = DT

    assert simu.dt == DT
    with pytest.raises(AssertionError, match="dt"):
        simu.dt = -1.0


def test_inelastic_external_is_a_copy(mesh_2d: Mesh):
    simu = _thermo(mesh_2d)
    simu.set_external(T=10.0)

    simu.external["T"][:] = 0.0

    assert np.all(simu.external["T"] == 10.0)


def test_inelastic_material_is_the_given_behavior(mesh_3d: Mesh):
    behavior = _plastic()

    assert simulations.Inelastic(mesh_3d, behavior).material is behavior


STRAIN = 1e-4  # below the plastic yield strain


def _stretched_plastic(mesh: Mesh) -> simulations.Inelastic:
    """The bar's exact elastic displacement at STRAIN injected, nothing committed: never solved. Plane strain in 2D, since plane stress commits eps_zz."""
    elastic = models.elastic.Isotropic(mesh.dim, E, nu, plane_stress=False)
    simu = simulations.Inelastic(mesh, _plastic(elastic))
    lateral = nu / (1 - nu) if mesh.dim == 2 else nu
    u = _reference.bar_displacement(
        mesh.coord,
        L,
        STRAIN * L,
        lateral,
        mesh.dim,
    )
    simu._set_dofs_values(simu.problem_type, u.ravel())
    return simu


def _sxx(mesh: Mesh) -> float:
    """Uniaxial stress of that bar: E·eps, E/(1 - nu²)·eps in plane strain."""
    return E * STRAIN / (1 - nu**2 if mesh.dim == 2 else 1)


def test_inelastic_displacement_is_the_dof_vector(mesh_3d: Mesh):
    simu = _stretched_plastic(mesh_3d)

    ux = simu.displacement.reshape(mesh_3d.num_nodes, 3)[:, 0]

    assert rel_error(ux, STRAIN * mesh_3d.coord[:, 0]) < 1e-12
    assert np.array_equal(simu.get_result("ux"), ux)


def test_inelastic__compute_epsilon_is_per_group_and_matches_the_bar(subtests):
    for mesh_name in ("QUAD4+TRI3", "HEXA8+PRISM6"):
        with subtests.test(mesh=mesh_name):
            mesh = bar_mesh(mesh_name)
            simu = _stretched_plastic(mesh)

            Exx = component(simu._compute_epsilon(), mesh, 0)

            assert rel_error(Exx, STRAIN) < 1e-10


def test_inelastic__compute_sigma_is_per_group_and_uniaxial(subtests):
    for mesh_name in ("QUAD4+TRI3", "HEXA8+PRISM6"):
        with subtests.test(mesh=mesh_name):
            mesh = bar_mesh(mesh_name)
            simu = _stretched_plastic(mesh)

            stress = simu._compute_sigma()

            Sxx = _sxx(mesh)
            assert rel_error(component(stress, mesh, 0), Sxx) < 1e-10
            assert rel_error(component(stress, mesh, 1), 0.0, scale=Sxx) < 1e-10


def _one_element(elem_type: ElemType) -> Mesh:
    domain = Domain((0, 0), (1, 1), 1.0)
    return domain.create_mesh_2d([], elem_type, is_organised=True)


def _past_yield(mesh: Mesh) -> simulations.Inelastic:
    """A unit square clamped at x=0, pulled past yield at x=1 in 3 saved steps."""
    elastic = models.elastic.Isotropic(2, E, nu, plane_stress=False)
    simu = simulations.Inelastic(mesh, _plastic(elastic))
    U = simulations.Inelastic.U
    nodes_clamped = mesh.get_nodes_where(lambda x, y, z: x == 0, problem_type=U)
    nodes_pulled = mesh.get_nodes_where(lambda x, y, z: x == 1, problem_type=U)
    for u in np.array([1, 3, 6]) * SIGMA_Y / E:
        simu.reset_bc()
        simu.add_dirichlet(nodes_clamped, [0, 0], ["x", "y"])
        simu.add_dirichlet(nodes_pulled, [u], ["x"])
        simu.solve()
        simu.save_iter()
    return simu


def test_inelastic_on_a_space_is_the_straight_mesh(subtests):
    """The history is committed on the space's groups: solved on 1 element."""
    U = simulations.Inelastic.U
    for name, elem_type, order, elem_type_iso in (
        ("P2 on QUAD4", ElemType.QUAD4, 2, ElemType.QUAD9),
        ("P1 on QUAD9", ElemType.QUAD9, 1, ElemType.QUAD4),
    ):
        with subtests.test(name):
            mesh = _one_element(elem_type)._with_function_space(U, order)
            simu, iso = _past_yield(mesh), _past_yield(_one_element(elem_type_iso))
            coord = mesh._get_function_space(U).get_mesh().coord
            rows = nearest_rows(coord, iso.mesh.coord)

            u = simu.displacement.reshape(-1, 2)
            p = simu.get_result("p", at_nodes=False)
            p_iso = iso.get_result("p", at_nodes=False)

            assert np.max(p_iso) > 0
            assert rel_error(u, iso.displacement.reshape(-1, 2)[rows]) < 1e-10
            assert rel_error(p, p_iso) < 1e-10
            Sxx, SxxIso = (s.get_result("Sxx", at_nodes=False) for s in (simu, iso))
            assert rel_error(Sxx, SxxIso) < 1e-10
            assert simu.get_result("ux").shape == (mesh.num_nodes,)


def test_inelastic__compute_sigma_lives_at_the_rigi_points(mesh_2d: Mesh):
    simu = simulations.Inelastic(mesh_2d, _plastic(Isotropic(2, E=E, v=nu)))

    with pytest.raises(AssertionError, match="rigi"):
        simu._compute_sigma(MatrixType.MASS)


# ----------------------------------------------
# 2D results: zz, vm and whole tensors from the 6-component state
# ----------------------------------------------


def _plastic_steps(mesh: Mesh, grads: np.ndarray, plane_stress: bool = False):
    """Plasticity driven through the in-plane gradients ``grads``: in-plane ``u`` on the edges, the centre free; in 3D uz = 0, only on the bottom face under plane stress."""
    elastic = Isotropic(mesh.dim, E=E, v=nu, plane_stress=plane_stress)
    simu = simulations.Inelastic(mesh, Plasticity(elastic, VonMises(200.0), Perfect()))
    nodes_edge = mesh.get_nodes_where(lambda x, y, z: (x * (1 - x) * y * (1 - y)) == 0)
    if plane_stress:
        nodes_z = mesh.get_nodes_where(lambda x, y, z: z == 0)
    else:
        nodes_z = mesh.get_nodes_where(lambda x, y, z: x == x)
    for grad in grads:
        simu.reset_bc()
        u = affine_u(mesh.coord, mesh.dim, grad).reshape(-1, mesh.dim)[nodes_edge]
        simu.add_dirichlet(nodes_edge, list(u[:, :2].T), ["x", "y"])
        if mesh.dim == 3:
            simu.add_dirichlet(nodes_z, [0], ["z"])
        simu.solve()
        yield simu


def test_inelastic_plane_strain_plasticity_is_the_3d_one_and_szz_tends_to_the_mean():
    """An elastic biaxial preload, σzz = ν(σxx + σyy), then an isochoric in-plane flow."""
    preload = 2e-4 * np.eye(2)
    grads = [preload + t * np.diag([1.0, -1.0]) for t in np.linspace(0, 2e-2, 20)]

    for step, (simu_2d, simu_3d) in enumerate(
        zip(_plastic_steps(unit_square(), grads), _plastic_steps(unit_slab(), grads))
    ):
        if step == 0:
            trace = result_e(simu_2d, "Sxx") + result_e(simu_2d, "Syy")
            assert np.allclose(result_e(simu_2d, "Szz"), nu * trace, rtol=1e-10)
        assert_same_results(simu_2d, simu_3d, ("stress", *STRESS_NAMES), rtol=1e-8)
        assert_same_results(simu_2d, simu_3d, ("strain", *STRAIN_NAMES), rtol=1e-8)

    mean = (result_e(simu_2d, "Sxx") + result_e(simu_2d, "Syy")) / 2
    assert (
        np.abs(result_e(simu_2d, "Szz") - mean).max()
        < 1e-6 * result_e(simu_2d, "Svm").max()
    )


def test_inelastic_plane_stress_plasticity_is_the_3d_one_and_szz_stays_0():
    """An elastic biaxial preload, εzz = −ν/(1 − ν)(εxx + εyy), then an isochoric in-plane flow."""
    preload = 2e-4 * np.eye(2)
    grads = [preload + t * np.diag([1.0, -1.0]) for t in np.linspace(0, 2e-2, 20)]

    for step, (simu_2d, simu_3d) in enumerate(
        zip(
            _plastic_steps(unit_square(), grads, plane_stress=True),
            _plastic_steps(unit_slab(), grads, plane_stress=True),
        )
    ):
        if step == 0:
            trace = result_e(simu_2d, "Exx") + result_e(simu_2d, "Eyy")
            expected = -nu / (1 - nu) * trace
            assert np.allclose(result_e(simu_2d, "Ezz"), expected, rtol=1e-10)
        assert_same_results(simu_2d, simu_3d, ("stress", *STRESS_NAMES), rtol=1e-6)
        assert_same_results(simu_2d, simu_3d, ("strain", *STRAIN_NAMES), rtol=1e-6)

    Szz = np.abs(result_e(simu_2d, "Szz")).max()
    assert Szz < 1e-12 * result_e(simu_2d, "Svm").max()


# ----------------------------------------------
# Over the ranks, `make test-mpi`
# ----------------------------------------------


@pytest.mark.mpi
@pytest.mark.usefixtures("petsc")
def test_inelastic_solve_over_the_ranks_matches_the_serial_solve():
    _ranks.check_solve("inelastic")
    _ranks.check_gather("inelastic")


@pytest.mark.mpi
@pytest.mark.usefixtures("petsc")
def test_inelastic_solve_over_the_ranks_leaves_the_ghost_rows_equal_to_their_owners():
    _ranks.check_ghost_rows("inelastic")
