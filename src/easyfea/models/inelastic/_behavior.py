# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""The behavior contract: a developer writes ``update`` at one 3D point, EasyFEA does the rest; jax is imported only once a behavior runs."""

import copy
from abc import abstractmethod
from typing import TYPE_CHECKING, Any, Callable, ClassVar, NamedTuple, TypeVar

import numpy as np

from .._utils import _IModel
from ..elastic._laws import _Elastic
from ...fem._fearray import FeArray
from ...fem import _kelvin_mandel
from ...utilities import _params, Tic
from ...utilities._observers import _IObserver, Observable

if TYPE_CHECKING:
    from jax import Array
    from ...fem import Kinematics
    from jax.typing import ArrayLike

X = TypeVar("X")

# ----------------------------------------------
# Helpers, at one point, on (6,) Kelvin vectors
# ----------------------------------------------

ONE = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
"""The identity, as a (6,) Kelvin vector."""

# numpy rather than jax: jax arrays built at import would be float32, before x64 is enabled
ZERO_TENSOR: "Array" = np.zeros(6)  # type: ignore[assignment]
"""The default of a tensor internal variable: a zero (6,) Kelvin vector."""

ZERO_SCALAR: "Array" = np.zeros(())  # type: ignore[assignment]
"""The default of a scalar internal variable."""


def trace(sig: "Array") -> "Array":
    """Trace of a (6,) Kelvin vector."""
    return sig[:3].sum()


def compute_deviator(sig: "Array") -> "Array":
    """Deviatoric part of a (6,) Kelvin vector."""
    return sig - trace(sig) / 3 * ONE


def compute_von_mises_stress(sig: "Array") -> "Array":
    """``sqrt(3/2 s:s)``, finite at ``sig = 0`` so that it stays differentiable."""
    import jax.numpy as jnp

    s = compute_deviator(sig)
    return jnp.sqrt(1.5 * s @ s + 1e-300)


def newton(
    residual: Callable[[X], X],
    x0: X,
    active: "ArrayLike" = True,
    tol: float = 1e-10,
    max_iter: int = 30,
) -> X:
    """Solves ``residual(x) = 0`` for an array or a NamedTuple of arrays, differentiably through the root; x stays x0 where not ``active``, and is NaN if it does not converge."""
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.flatten_util import ravel_pytree

    flat0, unravel = ravel_pytree(x0)

    def flat_residual(flat):
        r, _ = ravel_pytree(residual(unravel(flat)))
        return jnp.where(active, r, flat - flat0)

    def solve(F, u0):
        # F evaluated once per iteration: nested in another Newton, every extra call multiplies
        def jacobian_and_residual(u):
            def f_twice(u):
                r = F(u)
                return r, r

            return jax.jacfwd(f_twice, has_aux=True)(u)

        # carry: (flat iterate, iterates checked, converged)
        def should_continue(carry: tuple["Array", "Array", "Array"]) -> "Array":
            _, i, done = carry
            return (i <= max_iter) & ~done

        # checks the iterate, then steps from it: F is traced once, in the loop body only
        def step(
            carry: tuple["Array", "Array", "Array"],
        ) -> tuple["Array", "Array", "Array"]:
            u, i, _ = carry
            J, r = jacobian_and_residual(u)
            done = jnp.max(jnp.abs(r)) < tol
            u = jnp.where(done, u, u - jnp.linalg.solve(J, r))
            return u, i + 1, done

        u, _, done = lax.while_loop(should_continue, step, (u0, 0, False))
        return jnp.where(done, u, jnp.nan)

    def tangent_solve(g, y):
        # g is linear, so where its jacobian is evaluated does not matter
        return jnp.linalg.solve(jax.jacfwd(g)(y), y)

    return unravel(lax.custom_root(flat_residual, flat0, solve, tangent_solve))


# ----------------------------------------------
# The base class
# ----------------------------------------------

ZZ = _kelvin_mandel.INDEX["zz"]


class _NoInternals(NamedTuple):
    pass


class _NoExternals(NamedTuple):
    pass


class _Behavior(_IModel, _IObserver):
    """A material whose stress depends on its history: subclass it, declare ``Internals``, write :meth:`update` at one 3D point."""

    Internals: ClassVar[type] = _NoInternals
    """The internal variables, a NamedTuple whose defaults are the virgin material."""

    Externals: ClassVar[type[NamedTuple]] = _NoExternals
    """The external variables, a NamedTuple with no defaults whose fields ``update`` and ``stress`` read as keywords at the end of the step."""

    _tol: float = _params.PositiveScalarParameter()
    """plane-stress eps_zz solve, on sig_zz scaled to a strain"""
    _max_iter: int = _params.PositiveScalarParameter()
    """plane-stress eps_zz solve"""

    __KERNEL_UPDATE = "_compiled"
    """Where the kernel of :meth:`integrate` is cached."""
    __KERNEL_STRESS = "_compiledStress"
    """Where the kernel of :meth:`compute_sigma_3d` is cached."""
    __KERNELS = (__KERNEL_UPDATE, __KERNEL_STRESS)

    def __init__(self, elastic: _Elastic):
        """``dim``, ``plane_stress`` and ``thickness`` are the elastic model's."""
        assert isinstance(elastic, _Elastic), "elastic must be an elastic model"
        assert not self.Externals._field_defaults, (
            "an external variable has no default: a reference value is a parameter"
        )
        elastic._add_observer(self)
        self.__elastic = elastic
        self._tol = 1e-10
        self._max_iter = 20

    def __str__(self) -> str:
        return f"{self.__elastic}\n\n{super().__str__()}"

    @property
    def elastic(self) -> _Elastic:
        """The elastic model; modifying it rebuilds the kernel."""
        return self.__elastic

    @property
    def dim(self) -> int:
        return self.__elastic.dim

    @property
    def thickness(self) -> float:
        return self.__elastic.thickness

    @property
    def plane_stress(self) -> bool:
        """the 2D model uses the plane-stress assumption (otherwise plane strain)"""
        return self.dim == 2 and self.__elastic.plane_stress

    @property
    def C(self) -> "Array":
        """The 3D stiffness, in Kelvin-Mandel notation, whatever the model dimension; the point's inside ``update`` and ``stress``."""
        if "_C" not in self.__dict__:
            self._C = self.__elastic._get_stiffness_3d()
        return self._C  # type: ignore[return-value]

    def __with_stiffness(self, C: "Array") -> "_Behavior":
        """A copy whose ``C`` is the point's, for the kernel to trace, so that the elastic model may be heterogeneous."""
        point = copy.copy(self)
        point._C = C
        return point

    @property
    def external_names(self) -> tuple[str, ...]:
        """The declared external variables, in order."""
        return self.Externals._fields

    def __broadcast_stiffness(self, ne: int, nq: int) -> FeArray:
        return FeArray.broadcast(self.C, ne, nq, tensor_shape=(6, 6))

    def _update(
        self,
        observable: Observable,
        event: str,
    ) -> None:
        self.request_update()

    @abstractmethod
    def update(
        self,
        eps: "Array",
        z: Any,
        dt: float,
        **external,
    ) -> tuple["Array", Any]:
        """(6,) strain, internal state ``z`` at the last converged step -> (6,) stress, new internal state."""

    @abstractmethod
    def stress(
        self,
        eps: "Array",
        z: Any,
        **external,
    ) -> "Array":
        """(6,) strain, internal state ``z`` -> (6,) stress, with no step: ``update`` returns ``stress(eps, new)``."""

    def create_virgin_internals(self) -> Any:
        """The internal variables of the virgin material; override it when their size depends on the instance."""
        return self.Internals()

    def request_update(self, value=True) -> None:
        super().request_update(value)
        # jit captured the parameters at its first trace
        for cached in ("_C", *_Behavior.__KERNELS):
            self.__dict__.pop(cached, None)

    def __getstate__(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k not in _Behavior.__KERNELS}

    def __compute_kernel(
        self,
        name: str,
        point: Callable,
        in_axes: int | tuple = 0,
    ) -> Callable:
        """``point`` lifted to every quadrature point, built once until :meth:`request_update`."""
        if name not in self.__dict__:
            from .._autodiff import enable_x64, vmap_e_q

            enable_x64()
            self.__dict__[name] = vmap_e_q(point, in_axes)
        return self.__dict__[name]

    # --------------------------------------------------------------------------
    # The internal state at every point: one (ne, nq, ...) array per internal variable
    # --------------------------------------------------------------------------

    def create_virgin_internals_at_quadrature_points(
        self, ne: int, nq: int
    ) -> dict[str, FeArray]:
        """The virgin internal state at every point, by name; plane stress adds ``eps_zz``."""
        virgin = self.create_virgin_internals()._asdict()
        if self.plane_stress:
            virgin["eps_zz"] = ZERO_SCALAR
        return {
            name: FeArray.asfearray(np.full((ne, nq, *np.shape(v)), v, dtype=float))
            for name, v in virgin.items()
        }

    # --------------------------------------------------------------------------
    # One point, then every point
    # --------------------------------------------------------------------------

    def __compute_point(
        self,
        eps: "Array",
        z: dict[str, "Array"],
        dt: float,
        external: dict,
        C: "Array",
    ) -> tuple["Array", "Array", dict[str, "Array"]]:
        """Stress, tangent and new internal state at one point, in the model dimension; the tangent is jacfwd through Update and the eps_zz solve."""
        import jax
        import jax.numpy as jnp

        point = self.__with_stiffness(C)
        internals = type(self.create_virgin_internals())
        z_old = internals(**{name: z[name] for name in internals._fields})

        def update_named(eps6):
            sig6, new = point.update(eps6, z_old, dt, **external)
            return sig6, new._asdict()

        def stress(e):
            if self.dim == 3:
                sig, new = update_named(e)
                return sig, (sig, new)
            eps6 = jnp.zeros(6).at[_kelvin_mandel.IDX[2]].set(e)
            if self.plane_stress:
                eps6 = eps6.at[ZZ].set(
                    self.__compute_eps_zz(update_named, eps6, z["eps_zz"])
                )
            sig6, new = update_named(eps6)
            if self.plane_stress:
                new["eps_zz"] = eps6[ZZ]
            return sig6[_kelvin_mandel.IDX[2]], (sig6[_kelvin_mandel.IDX[2]], new)

        C_alg, (sig, z_new) = jax.jacfwd(stress, has_aux=True)(eps)
        return sig, C_alg, z_new

    def __compute_point_stress(
        self,
        eps: "Array",
        z: dict[str, "Array"],
        external: dict,
        C: "Array",
    ) -> "Array":
        """(6,) stress at one point of in-plane strain ``eps`` (model dimension), under the internal state ``z``."""
        import jax.numpy as jnp

        point = self.__with_stiffness(C)
        internals = type(self.create_virgin_internals())
        state = internals(**{name: z[name] for name in internals._fields})
        if self.dim == 3:
            return point.stress(eps, state, **external)
        eps6 = jnp.zeros(6).at[_kelvin_mandel.IDX[2]].set(eps)
        if self.plane_stress:
            eps6 = eps6.at[ZZ].set(z["eps_zz"])
        return point.stress(eps6, state, **external)

    def __compute_eps_zz(
        self,
        update_named: Callable,
        eps6: "Array",
        eps_zz0: "Array",
    ) -> "Array":
        """``eps_zz`` such that ``sig_zz = 0``, from the last converged one."""
        import jax
        from jax import lax

        def sig_zz(eps_zz):
            return update_named(eps6.at[ZZ].set(eps_zz))[0][ZZ]

        # sig_zz / C_zz,zz: a strain, so that _tol does not depend on the stress unit
        _, C_zz = jax.jvp(sig_zz, (eps_zz0,), (np.ones(()),))
        C_zz = lax.stop_gradient(C_zz)
        return newton(
            lambda eps_zz: sig_zz(eps_zz) / C_zz,
            eps_zz0,
            tol=self._tol,
            max_iter=self._max_iter,
        )

    def __broadcast_externals(
        self,
        external: dict[str, FeArray.FeArrayALike],
        ne: int,
        nq: int,
    ) -> dict[str, FeArray.FeArrayALike]:
        """The declared external variables, each broadcast to ``(ne, nq)``; asserted here, since inside the trace a missing one fails obscurely."""
        declared = set(self.external_names)
        missing = declared - set(external)
        unknown = set(external) - declared
        assert not missing, f"external variables missing: {sorted(missing)}"
        assert not unknown, f"{type(self).__name__} reads no {sorted(unknown)}"
        # vmap maps every one over (ne, nq), a scalar included
        return {
            name: np.broadcast_to(FeArray.broadcast_coef(v, ne, nq), (ne, nq))
            for name, v in external.items()
        }

    def integrate(
        self,
        kinematics: "Kinematics",
        z_e_q: dict[str, FeArray] | None = None,
        dt: float = 0.0,
        **external,
    ) -> tuple[FeArray, FeArray, dict[str, FeArray]]:
        """Stress, consistent tangent and trial internal state at every quadrature point of `kinematics`, in the model dimension, from the internal state at the last converged step (virgin by default)."""
        return self._integrate(kinematics.compute_epsilon(), z_e_q, dt, **external)

    def _integrate(
        self,
        eps_e_q: FeArray.FeArrayALike,
        z_e_q: dict[str, FeArray] | None = None,
        dt: float = 0.0,
        **external,
    ) -> tuple[FeArray, FeArray, dict[str, FeArray]]:
        """:meth:`integrate` at a prescribed strain field, with no mesh — what :class:`MaterialPoint` drives."""
        tic = Tic()
        eps_e_q = FeArray.asfearray(eps_e_q)
        ne, nq = eps_e_q.shape[:2]
        if z_e_q is None:
            z_e_q = self.create_virgin_internals_at_quadrature_points(ne, nq)
        external = self.__broadcast_externals(external, ne, nq)

        # dt is shared
        kernel = self.__compute_kernel(
            _Behavior.__KERNEL_UPDATE, self.__compute_point, (0, 0, None, 0, 0)
        )
        out = kernel(eps_e_q, z_e_q, dt, external, self.__broadcast_stiffness(ne, nq))
        # copied, since jax hands out read-only buffers
        sig, C_alg = (FeArray.asfearray(np.array(a)) for a in out[:2])
        # in the declaration order, which jax sorts away
        z = {name: FeArray.asfearray(np.array(out[2][name])) for name in z_e_q}

        failed = ~np.isfinite(sig).all(-1)
        assert not failed.any(), (
            f"constitutive integration did not converge at {int(failed.sum())} of "
            f"{failed.size} quadrature points - reduce the load step"
        )
        tic.tac("Matrix", "Behavior integrate", False)
        return sig, C_alg, z

    def compute_sigma(
        self,
        kinematics: "Kinematics",
        z_e_q: dict[str, FeArray],
        **external,
    ) -> FeArray.FeArrayALike:
        """Stress at every quadrature point of `kinematics`, in the model dimension, under the internal state ``z_e_q``, with no step."""
        sigma_e_q = self.compute_sigma_3d(kinematics, z_e_q, **external)
        return _kelvin_mandel.reduce_vector(sigma_e_q, self.dim)

    @property
    def has_sigma3d(self) -> bool:
        """σzz is defined: always."""
        return True

    @property
    def has_epsilon3d(self) -> bool:
        """εzz is defined: always."""
        return True

    def compute_sigma_3d(
        self,
        kinematics: "Kinematics",
        z_e_q: dict[str, FeArray],
        **external,
    ) -> FeArray:
        """Stress (ne, nq, 6) in Kelvin-Mandel form under ``z_e_q``, with no step; plane strain at εzz = 0, plane stress at the state's ``eps_zz``."""
        eps_e_q = kinematics.compute_epsilon()
        ne, nq = eps_e_q.shape[:2]
        external = self.__broadcast_externals(external, ne, nq)
        kernel = self.__compute_kernel(
            _Behavior.__KERNEL_STRESS, self.__compute_point_stress
        )
        # copied, since jax hands out read-only buffers
        return FeArray.asfearray(
            np.array(
                kernel(eps_e_q, z_e_q, external, self.__broadcast_stiffness(ne, nq))
            )
        )

    def compute_epsilon_3d(
        self,
        kinematics: "Kinematics",
        z_e_q: dict[str, FeArray],
    ) -> FeArray:
        """Total strain (ne, nq, 6) in Kelvin-Mandel form; plane stress εzz is the state's ``eps_zz``."""
        eps_e_q = kinematics.compute_epsilon_3d()
        if self.plane_stress:
            eps_e_q[..., ZZ] = z_e_q["eps_zz"]
        return eps_e_q


# ----------------------------------------------
# One material point, with no mesh
# ----------------------------------------------


class PointUpdate(NamedTuple):
    """What :meth:`MaterialPoint.update` returns, in the model dimension."""

    stress: np.ndarray
    tangent: np.ndarray
    internals: dict[str, np.ndarray]


class MaterialPoint:
    """Drives a :class:`_Behavior` at one point: one strain-driven :meth:`update`, or a 3D :meth:`run` where each component is strain-driven by its history, or stress-driven to a target (zero by default) by a Newton on the free strains."""

    _tol: float = 1e-9
    _max_iter: int = 50

    def __init__(self, behavior: _Behavior):
        assert isinstance(behavior, _Behavior), "behavior must be a _Behavior"
        self.behavior = behavior

    def update(
        self,
        strain: np.ndarray,
        internals: dict[str, np.ndarray] | None = None,
        dt: float = 0.0,
        **external,
    ) -> PointUpdate:
        """Stress, consistent tangent and new internals at the Kelvin-Mandel ``strain``, from ``internals`` at the last converged step (virgin by default)."""
        strain = np.asarray(strain, dtype=float)
        size = len(_kelvin_mandel.IDX[self.behavior.dim])
        assert strain.shape == (size,), f"strain must be ({size},), got {strain.shape}"
        z_e_q = None
        if internals is not None:
            z_e_q = {
                name: FeArray.asfearray(np.asarray(v, dtype=float)[None, None])
                for name, v in internals.items()
            }
        sig, C_alg, z = self.behavior._integrate(
            strain[None, None], z_e_q, dt, **external
        )
        return PointUpdate(
            np.asarray(sig)[0, 0],
            np.asarray(C_alg)[0, 0],
            {name: np.asarray(v)[0, 0] for name, v in z.items()},
        )

    def run(
        self,
        strain: dict[str, np.ndarray],
        stress: dict[str, np.ndarray] | None = None,
        dt: float = 0.0,
        external: dict[str, np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        """``strain`` and ``stress`` as ``(nstep, 6)``, plus one ``(nstep, ...)`` entry per internal variable; each ``external`` is ``(nstep,)``."""
        assert self.behavior.dim == 3, "a material point runs the 3D behavior"
        assert strain, "at least one component must be strain-controlled"
        driven = {
            _kelvin_mandel.INDEX[k]: np.asarray(v, dtype=float)
            for k, v in strain.items()
        }
        targets = {
            _kelvin_mandel.INDEX[k]: np.asarray(v, dtype=float)
            for k, v in (stress or {}).items()
        }
        assert not (set(driven) & set(targets)), (
            "a component is either strain- or stress-driven"
        )
        free = [i for i in range(6) if i not in driven]
        external = {k: np.asarray(v, dtype=float) for k, v in (external or {}).items()}

        eps = np.zeros(6)
        z = None
        strains, stresses, states = [], [], []
        for k in range(len(next(iter(driven.values())))):
            for i, path in driven.items():
                eps[i] = path[k]
            target = np.array([targets[i][k] if i in targets else 0.0 for i in free])
            external_k = {name: v[k] for name, v in external.items()}

            for _ in range(self._max_iter):
                sig, C_alg, z_new = self.update(eps, z, dt, **external_k)
                r = sig[free] - target
                if not free or np.max(np.abs(r)) < self._tol:
                    break
                eps[free] -= np.linalg.solve(C_alg[np.ix_(free, free)], r)
            else:
                raise AssertionError(f"the stress targets were not reached at step {k}")

            z = z_new
            strains.append(eps.copy())
            stresses.append(sig)
            states.append(z)

        out = {"strain": np.array(strains), "stress": np.array(stresses)}
        names = (
            self.behavior.create_virgin_internals_at_quadrature_points(1, 1)
            if z is None
            else z
        )
        for name in names:
            out[name] = np.array([state[name] for state in states])
        return out
