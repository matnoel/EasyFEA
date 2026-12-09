# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""The behavior contract: one Update at one 3D point, lifted by EasyFEA. Skipped whole when jax is absent."""

import pickle
import subprocess
import sys
from typing import NamedTuple

import numpy as np
import pytest

from easyfea.fem import FeArray
from easyfea.fem._kelvin_mandel import INDEX, expand_vector, reduce_vector
from easyfea.models.elastic import Anisotropic, Isotropic, _Elastic
from easyfea.models.inelastic import (
    PointUpdate,
    ZERO_SCALAR,
    ZERO_TENSOR,
    _Behavior,
    compute_deviator,
    MaterialPoint,
    newton,
    Plasticity,
    trace,
    compute_von_mises_stress,
)
from easyfea.models.inelastic.isotropic_hardening import Linear as LinearIsotropic
from easyfea.models.inelastic.yield_surfaces import VonMises

from tests._numerics import rel_error
from .._reference import ALPHA, ThermoElastic, affine_kinematics, at_every_point

jax = pytest.importorskip("jax")
jnp = jax.numpy
jax.config.update("jax_enable_x64", True)

E, nu = 210000.0, 0.3
EPS = np.array([1e-3, -2e-4, 3e-4, 1e-4, -5e-5, 2e-4])
C = Isotropic(3, E=E, v=nu).C


def _elastic(dim: int = 3, **kwargs) -> Isotropic:
    return Isotropic(dim, E=E, v=nu, **kwargs)


class Linear(_Behavior):
    """No internal variable: sigma = k C eps."""

    def __init__(self, elastic: _Elastic, k: float = 1.0):
        super().__init__(elastic)
        self.k = k

    def update(
        self,
        eps,
        z,
        dt,
        **external,
    ):
        return self.stress(eps, z), z

    def stress(self, eps, z, **external):
        return self.k * self.C @ eps


class Damage(_Behavior):
    """A tensor and a scalar internal variable, to check the packing."""

    class Internals(NamedTuple):
        eps_old: np.ndarray = ZERO_TENSOR
        d: np.ndarray = ZERO_SCALAR

    def update(
        self,
        eps,
        z,
        dt,
        **external,
    ):
        new = Damage.Internals(eps_old=eps, d=z.d + 0.1)
        return self.stress(eps, new), new

    def stress(self, eps, z, **external):
        return (1 - z.d) * (self.C @ eps)


class NoRoot(_Behavior):
    def update(
        self,
        eps,
        z,
        dt,
        **external,
    ):
        x = newton(lambda x: x**2 + 1.0, jnp.array([1.0]))
        return self.C @ eps + x[0], z

    def stress(self, eps, z, **external):
        return self.C @ eps


def test_behavior_importing_easyfea_does_not_pull_jax():
    """In a subprocess, because this module imports jax itself."""
    code = "import easyfea, sys; sys.exit('jax' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


# ----------------------------------------------
# Helpers
# ----------------------------------------------


UNIAXIAL = jnp.array([300.0, 0, 0, 0, 0, 0])


def test_trace_on_uniaxial_stress():
    assert float(trace(UNIAXIAL)) == 300.0


def test_deviator_on_uniaxial_stress():
    assert np.allclose(compute_deviator(UNIAXIAL), [200.0, -100, -100, 0, 0, 0])


def test_von_mises_stress_on_uniaxial_stress():
    assert np.isclose(float(compute_von_mises_stress(UNIAXIAL)), 300.0)


def test_von_mises_stress_is_differentiable_at_zero():
    assert np.all(np.isfinite(jax.grad(compute_von_mises_stress)(jnp.zeros(6))))


class Pair(NamedTuple):
    a: jax.Array
    b: jax.Array


def test_newton_solves_a_state_and_its_derivative_goes_through_the_root():
    def solve(c):
        return newton(lambda x: Pair(a=x.a**2 - c, b=x.b - 2 * x.a), Pair(1.0, 0.0))

    root = solve(4.0)
    assert np.isclose(float(root.a), 2.0) and np.isclose(float(root.b), 4.0)
    # b = 2 sqrt(c), so db/dc = 1 / sqrt(c)
    assert np.isclose(float(jax.grad(lambda c: solve(c).b)(4.0)), 0.5)


def test_newton_leaves_an_inactive_point_at_its_guess():
    x = newton(lambda x: x**2 - 4.0, jnp.array([1.0]), active=False)
    assert np.allclose(x, 1.0)


def test_newton_flags_a_missing_root_as_nan():
    assert np.isnan(newton(lambda x: x**2 + 1.0, jnp.array([1.0]))).all()


# ----------------------------------------------
# The engine
# ----------------------------------------------


def test_behavior_update_without_internals_is_elastic():
    sig, C_alg, z = MaterialPoint(Linear(_elastic())).update(EPS)

    assert np.allclose(sig, C @ EPS)
    assert np.allclose(C_alg, C)
    assert z == {}


def test_behavior_update_holds_the_state_by_name():
    z = MaterialPoint(Damage(_elastic())).update(EPS).internals

    assert list(z) == ["eps_old", "d"]
    assert np.allclose(z["eps_old"], EPS) and np.isclose(z["d"], 0.1)


def test_behavior_integrate_every_quadrature_point():
    affine = affine_kinematics(3)
    sig, C_alg, z = Damage(_elastic()).integrate(affine.kinematics)

    assert isinstance(sig, FeArray) and sig.shape == (1, 8, 6)
    assert C_alg.shape == (1, 8, 6, 6)
    assert z["eps_old"].shape == (1, 8, 6) and z["d"].shape == (1, 8)
    assert np.allclose(sig, 0.9 * C @ affine.epsilon)


def test_behavior_plane_stress_keeps_eps_zz_in_the_state():
    """Elastic plane stress: eps_zz = -nu / (1 - nu) (eps_xx + eps_yy)."""
    behavior = Damage(_elastic(2, plane_stress=True))
    z = MaterialPoint(behavior).update(EPS[[0, 1, 5]]).internals

    assert np.isclose(z["eps_zz"], -nu / (1 - nu) * (EPS[0] + EPS[1]))


def test_behavior_plane_stress_solve_settings_are_checked():
    behavior = Linear(_elastic())
    with pytest.raises(AssertionError):
        behavior._tol = -1.0
    with pytest.raises(AssertionError):
        behavior._max_iter = -1


def test_behavior_plane_stress_never_in_3d():
    assert not Linear(_elastic(3, plane_stress=True)).plane_stress


def test_behavior_c_needs_a_3d_stiffness():
    behavior = Linear(Anisotropic(2, _elastic(2).C, use_voigt_notation=False))
    with pytest.raises(ValueError, match="no 3D stiffness"):
        behavior.C


def test_behavior_integrate_reports_a_failed_local_solve():
    with pytest.raises(AssertionError, match="did not converge"):
        MaterialPoint(NoRoot(_elastic())).update(EPS)


def test_behavior_update_after_need_update_rebuilds_the_kernel():
    behavior = Linear(_elastic())
    point = MaterialPoint(behavior)
    point.update(EPS)
    behavior.k = 2.0
    behavior.request_update()

    assert np.allclose(point.update(EPS).stress, 2 * C @ EPS)


def test_behavior_elastic_modified_rebuilds_the_kernel():
    elastic = _elastic()
    point = MaterialPoint(Linear(elastic))
    point.update(EPS)
    elastic.E = 2 * E

    assert np.allclose(point.update(EPS).stress, 2 * C @ EPS)


def test_behavior_external_names_missing_or_unknown_are_refused():
    point = MaterialPoint(ThermoElastic(_elastic()))
    with pytest.raises(AssertionError, match="missing"):
        point.update(EPS)
    with pytest.raises(AssertionError, match="reads no"):
        point.update(EPS, T=1.0, P=1.0)


def test_behavior_integrate_a_heterogeneous_elastic_model_point_by_point(subtests):
    """C scales with E, so sigma = E / E_ref C_ref eps at each point."""
    affine = affine_kinematics(3, ne=2)
    per_point = np.random.default_rng(0).uniform(0.5, 3.0, (2, 8))
    per_element = per_point[:, :1].repeat(8, axis=1)
    for per, scale, E_e_q in [
        ("element", per_element, E * per_element[:, 0]),
        ("point", per_point, E * per_point),
    ]:
        with subtests.test(per=per):
            elastic = Isotropic(3, E=E_e_q, v=nu)
            sig, C_alg, _ = Linear(elastic).integrate(affine.kinematics)

            assert np.allclose(sig, scale[..., None] * (C @ affine.epsilon))
            assert np.allclose(C_alg, scale[..., None, None] * C)


def test_behavior_survives_a_pickle_round_trip():
    """``load_simu`` pickles the material with the simulation, after its kernel is built."""
    behavior = Damage(_elastic(2, plane_stress=True, thickness=5.0))
    eps = EPS[[0, 1, 5]]
    before = MaterialPoint(behavior).update(eps)

    reloaded = pickle.loads(pickle.dumps(behavior))

    assert reloaded.thickness == 5.0 and reloaded.plane_stress
    sig, C_alg, z = MaterialPoint(reloaded).update(eps)
    assert np.allclose(sig, before[0]) and np.allclose(C_alg, before[1])
    assert all(np.allclose(z[name], before[2][name]) for name in z)


def test_behavior_elastic_is_the_given_model():
    elastic = _elastic()

    assert Linear(elastic).elastic is elastic


def test_behavior_external_names_follow_the_declaration():
    assert ThermoElastic(_elastic()).external_names == ("T",)
    assert Linear(_elastic()).external_names == ()


def test_behavior_virgin_internals_are_the_declared_defaults():
    z = Damage(_elastic()).create_virgin_internals()

    assert np.array_equal(z.eps_old, np.zeros(6)) and z.d == 0.0


def test_behavior_virgin_internals_e_q_adds_eps_zz_in_plane_stress(subtests):
    for plane_stress in (False, True):
        with subtests.test(plane_stress=plane_stress):
            behavior = Damage(_elastic(2, plane_stress=plane_stress))
            z = behavior.create_virgin_internals_at_quadrature_points(5, 4)

            assert z["eps_old"].shape == (5, 4, 6) and z["d"].shape == (5, 4)
            assert ("eps_zz" in z) is plane_stress


def test_behavior_stress_is_what_update_returns_at_the_new_state():
    behavior = Damage(_elastic())
    sig, new = behavior.update(EPS, behavior.create_virgin_internals(), 0.0)

    assert np.allclose(behavior.stress(EPS, new), sig)


def test_behavior__integrate_at_a_prescribed_strain_field():
    eps_e_q = np.broadcast_to(EPS, (2, 3, 6))
    sig, C_alg, z = Linear(_elastic(), k=2.0)._integrate(eps_e_q)

    assert sig.shape == (2, 3, 6) and np.allclose(sig, 2 * C @ EPS)
    assert np.allclose(C_alg, 2 * C) and z == {}


def test_behavior_compute_sigma_reads_the_given_state_with_no_step():
    affine = affine_kinematics(3)
    behavior = Damage(_elastic())
    _, _, z = behavior.integrate(affine.kinematics)

    assert np.allclose(
        behavior.compute_sigma(affine.kinematics, z), 0.9 * C @ affine.epsilon
    )


# ----------------------------------------------
# MaterialPoint
# ----------------------------------------------


def test_point_update_names_stress_tangent_and_internals():
    update = MaterialPoint(Linear(_elastic())).update(EPS)

    assert isinstance(update, PointUpdate)
    assert PointUpdate._fields == ("stress", "tangent", "internals")
    assert np.allclose(update.stress, C @ EPS) and update.internals == {}


def test_material_point_refuses_what_is_not_a_behavior():
    with pytest.raises(AssertionError, match="behavior must be a _Behavior"):
        MaterialPoint(_elastic())  # type: ignore[arg-type]


def test_material_point_update_gives_plain_arrays_at_one_point():
    stress, tangent, internals = MaterialPoint(Damage(_elastic())).update(EPS)

    assert np.allclose(stress, 0.9 * C @ EPS) and np.allclose(tangent, 0.9 * C)
    assert not isinstance(stress, FeArray) and stress.shape == (6,)
    assert np.allclose(internals["eps_old"], EPS) and np.isclose(internals["d"], 0.1)


def test_material_point_update_continues_from_the_given_internals():
    point = MaterialPoint(Damage(_elastic()))
    internals = point.update(EPS).internals

    assert np.isclose(point.update(EPS, internals).internals["d"], 0.2)


def test_material_point_update_runs_a_2d_behavior(subtests):
    eps = EPS[[0, 1, 5]]
    for plane_stress in (False, True):
        with subtests.test(plane_stress=plane_stress):
            point = MaterialPoint(Linear(_elastic(2, plane_stress=plane_stress)))
            update = point.update(eps)

            ref = Isotropic(2, E=E, v=nu, plane_stress=plane_stress).C
            assert np.allclose(update.stress, ref @ eps)
            assert np.allclose(update.tangent, ref)


def test_material_point_update_refuses_a_strain_of_the_wrong_size():
    with pytest.raises(AssertionError, match="strain"):
        MaterialPoint(Linear(_elastic(2))).update(EPS)


def test_material_point_run_stays_3d():
    with pytest.raises(AssertionError, match="3D"):
        MaterialPoint(Linear(_elastic(2))).run(strain={"xx": np.zeros(1)})


def test_material_point_run_solves_uniaxial_stress():
    """eps_xx driven, everything else free: sig_xx = E eps_xx and the lateral strain is -nu eps_xx."""
    res = MaterialPoint(Linear(_elastic())).run(strain={"xx": np.array([1e-3, 2e-3])})

    assert np.allclose(res["stress"][:, 0], E * np.array([1e-3, 2e-3]))
    assert np.allclose(res["stress"][:, 1:], 0.0, atol=1e-6)
    assert np.allclose(res["strain"][:, 1], -nu * np.array([1e-3, 2e-3]))


def test_material_point_run_reads_the_external_variables_at_each_step():
    """Fully constrained heating: sigma = -3 K alpha T on the diagonal."""
    T = np.array([0.0, 10.0, 20.0])
    zero = np.zeros(3)
    res = MaterialPoint(ThermoElastic(_elastic())).run(
        strain={"xx": zero, "yy": zero, "zz": zero}, external={"T": T}
    )

    K = E / (3 * (1 - 2 * nu))
    assert np.allclose(res["stress"][:, :3], (-3 * K * ALPHA * T)[:, None])


def test_material_point_run_returns_each_internal_variable():
    res = MaterialPoint(Damage(_elastic())).run(
        strain={"xx": np.zeros(3), "yy": np.zeros(3)}
    )

    assert np.allclose(res["d"], [0.1, 0.2, 0.3])
    assert res["eps_old"].shape == (3, 6)


# ----------------------------------------------
# The how-to example
# ----------------------------------------------


class LinearHardening(_Behavior):
    """The how-to's example: keep it identical to docs/howto/create_models.md."""

    class Internals(NamedTuple):
        eps_p: jax.Array = ZERO_TENSOR  # plastic strain
        p: jax.Array = ZERO_SCALAR  # accumulated plastic strain

    def __init__(self, elastic, sigma_y, H):
        super().__init__(elastic)
        self.sigma_y = sigma_y
        self.H = H

    def stress(self, eps, z):
        return self.C @ (eps - z.eps_p)  # C: the 3D stiffness, even in 2D

    def update(self, eps, z, dt):
        def f(sig, p):
            return compute_von_mises_stress(sig) - self.sigma_y - self.H * p

        def residual(new):
            sig = self.stress(eps, new)
            N = jax.grad(f)(sig, new.p)
            return LinearHardening.Internals(
                eps_p=new.eps_p - z.eps_p - (new.p - z.p) * N,
                p=f(sig, new.p) / self.sigma_y,
            )

        flows = f(self.stress(eps, z), z.p) > 0  # elsewhere, the internal state stays z
        new = newton(residual, z, flows)
        return self.stress(eps, new), new


def test_behavior_howto_example_matches_plasticity():
    try:
        mine = LinearHardening(_elastic(), 250.0, 1e3)
        ref = Plasticity(_elastic(), VonMises(250.0), LinearIsotropic(1e3))
        path = {"xx": np.linspace(0, 5e-3, 20)}  # uniaxial stress, through yield
        a, b = MaterialPoint(mine).run(path), MaterialPoint(ref).run(path)
        assert np.allclose(a["stress"], b["stress"], rtol=1e-10, atol=1e-8)
        assert np.allclose(a["p"], b["p"], rtol=1e-10, atol=1e-14)
    except Exception as error:
        raise AssertionError(
            "LinearHardening no longer matches Plasticity: fix it, then copy the "
            "updated version into docs/howto/create_models.md"
        ) from error


# ----------------------------------------------
# 6-component strain and stress
# ----------------------------------------------

ZZ = INDEX["zz"]
SHEAR_OUT = [INDEX["yz"], INDEX["xz"]]


def _plane(plane_stress: bool):
    """A 2D Plasticity flowing at `affine_kinematics`, its kinematics and committed state."""
    elastic = _elastic(2, plane_stress=plane_stress)
    behavior = Plasticity(elastic, VonMises(250.0), LinearIsotropic(1e3))
    affine = affine_kinematics(2)
    _, _, z = behavior.integrate(affine.kinematics)
    assert np.all(np.asarray(z["p"]) > 0.0)
    return behavior, affine, z


def test_behavior_has_the_3d_fields():
    behavior = Linear(_elastic(2))

    assert behavior.has_sigma3d and behavior.has_epsilon3d


def test_behavior_compute_3d_in_plane_parts_are_the_2d_fields(subtests):
    for plane_stress in (False, True):
        with subtests.test(plane_stress=plane_stress):
            behavior, affine, z = _plane(plane_stress)
            kinematics = affine.kinematics

            sigma = behavior.compute_sigma_3d(kinematics, z)
            epsilon = behavior.compute_epsilon_3d(kinematics, z)

            assert isinstance(sigma, FeArray) and sigma.shape == (1, 4, 6)
            assert epsilon.shape == (1, 4, 6)
            expected = behavior.compute_sigma(kinematics, z)
            assert rel_error(reduce_vector(sigma, 2), expected) <= 1e-12
            expected = kinematics.compute_epsilon()
            assert rel_error(reduce_vector(epsilon, 2), expected) <= 1e-12


def test_behavior_plane_stress_sigma_zz_is_zero_and_eps_zz_is_the_state():
    behavior, affine, z = _plane(True)

    sigma = np.asarray(behavior.compute_sigma_3d(affine.kinematics, z))
    epsilon = np.asarray(behavior.compute_epsilon_3d(affine.kinematics, z))

    assert np.abs(sigma[..., ZZ]).max() <= 1e-9 * np.abs(sigma).max()
    assert np.array_equal(epsilon[..., ZZ], np.asarray(z["eps_zz"]))
    assert not np.any(epsilon[..., SHEAR_OUT])


def test_behavior_plane_strain_sigma_zz_is_the_3d_point_at_eps_zz_zero():
    behavior, affine, z = _plane(False)

    sigma = np.asarray(behavior.compute_sigma_3d(affine.kinematics, z))
    epsilon = np.asarray(behavior.compute_epsilon_3d(affine.kinematics, z))

    assert not np.any(epsilon[..., [ZZ, *SHEAR_OUT]])
    plasticity_3d = Plasticity(_elastic(), VonMises(250.0), LinearIsotropic(1e3))
    expected = MaterialPoint(plasticity_3d).update(expand_vector(affine.epsilon, 2))
    assert at_every_point(sigma, expected.stress) <= 1e-10
