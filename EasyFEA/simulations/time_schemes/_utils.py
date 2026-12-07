# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

r"""Time schemes of :math:`\Krm \, \urm_t + \Crm \, \vrm_t + \Mrm \, \arm_t = \Frm`: how the step's unknown sets the evaluation point and the next state."""

from abc import ABC, abstractmethod
from typing import Any

from ...utilities import _params
from .._state import Role

_Field = Any
"""A dof vector, or a scalar: a scheme is affine and evaluated on both."""


class _TimeScheme(ABC):
    r"""A time scheme: the evaluation point :math:`(\urm_t, \vrm_t, \arm_t)` and the next state, both affine in the step's unknown `x`; stateless beyond its parameters.

    A new scheme subclasses this (or :class:`~EasyFEA.time_schemes.hyperbolic._Hyperbolic`) and implements :meth:`evaluate_t` and :meth:`evaluate_tnp1`; A's coefficients follow from :meth:`evaluate_t`."""

    unknown: Role = "u"
    """The role the step solves for, one of :attr:`roles`."""

    roles: tuple[Role, ...] = ("u",)
    """The roles the scheme integrates, of u, v and a."""

    @abstractmethod
    def evaluate_t(
        self, x: _Field, u_tn: _Field, v_tn: _Field, a_tn: _Field
    ) -> tuple[_Field, _Field | None, _Field | None]:
        r""":math:`(\urm_t, \vrm_t, \arm_t)` at the step's unknown `x` from the state at n, None for a role not integrated."""

    @abstractmethod
    def evaluate_tnp1(
        self, x: _Field, u_tn: _Field, v_tn: _Field, a_tn: _Field
    ) -> tuple[_Field, _Field | None, _Field | None]:
        r""":math:`(\urm, \vrm, \arm)^{n+1}` at the step's unknown `x` from the state at n, None for a role not integrated."""

    def evaluate_load(self, F_tn: _Field, F_tnp1: _Field) -> _Field:
        r"""The external load at the evaluation point: :math:`\Frm^n` and :math:`\Frm^{n+1}` weighted as u in :meth:`evaluate_t`, probed at ``u_tn = 0``, ``v_tn = 1``."""
        u_t = self.evaluate_t(1.0, 0.0, 1.0, 0.0)[0]
        u_tnp1 = self.evaluate_tnp1(1.0, 0.0, 1.0, 0.0)[0]
        weight = u_t / u_tnp1
        return (1 - weight) * F_tn + weight * F_tnp1

    @property
    def coefs(self) -> tuple[float, float, float]:
        r"""``(coefK, coefC, coefM)`` of ``A = coefK·K + coefC·C + coefM·M``: :meth:`evaluate_t` at ``x = 1`` from rest."""
        return tuple(  # type: ignore [return-value]
            0.0 if field is None else float(field)
            for field in self.evaluate_t(1.0, 0.0, 0.0, 0.0)
        )

    def __repr__(self) -> str:
        params = ", ".join(f"{k}={v}" for k, v in vars(self).items())
        return f"{type(self).__name__}({params})"

    def __eq__(self, other: object) -> bool:
        return type(self) is type(other) and vars(self) == vars(other)

    __hash__ = None


class Elliptic(_TimeScheme):
    r""":math:`\Krm \, \urm = \Frm`, no time."""

    def evaluate_t(self, x, u_tn, v_tn, a_tn):
        return x, None, None

    def evaluate_tnp1(self, x, u_tn, v_tn, a_tn):
        return x, None, None


class Parabolic(_TimeScheme):
    r""":math:`\Krm \, \urm^{n+1} + \Crm \, \vrm^{n+1} = \Frm^{n+1}` with :math:`\urm^{n+1} = \urm^n + \dt \, \vrm^{n+\alpha}`: alpha 1 backward Euler, 1/2 Crank-Nicolson."""

    roles = ("u", "v")

    dt: float = _params.StrictlyPositiveScalarParameter()
    """time increment"""

    alpha: float = _params.IntervalocScalarParameter(0.0, 1.0)
    """weight of the end of the step in the speed"""

    def __init__(self, dt: float, alpha: float = 1 / 2):
        self.dt = dt
        self.alpha = alpha

    def evaluate_t(self, x, u_tn, v_tn, a_tn):
        return self.evaluate_tnp1(x, u_tn, v_tn, a_tn)

    def evaluate_tnp1(self, x, u_tn, v_tn, a_tn):
        # Hughes 1987 Chapter 8
        dt, alpha = self.dt, self.alpha
        u_tilde = u_tn + (1 - alpha) * dt * v_tn
        v_tnp1 = (x - u_tilde) / (alpha * dt)
        return x, v_tnp1, None
