# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from ....utilities import _params
from ._hyperbolic import _Hyperbolic


class Newmark(_Hyperbolic):
    r"""Newmark method, by default the average acceleration (:math:`\beta=1/4`, :math:`\gamma=1/2`).

    Predictor :math:`\tilde{\urm} = \urm^n + \dt\vrm^n + \dt^2/2\,(1-2\beta)\arm^n`, update :math:`\arm^{n+1} = (\urm^{n+1} - \tilde{\urm})/(\beta\dt^2)`, :math:`\vrm^{n+1} = \vrm^n + \dt[(1-\gamma)\arm^n + \gamma\arm^{n+1}]`."""

    beta: float = _params.StrictlyPositiveScalarParameter()
    gamma: float = _params.PositiveScalarParameter()

    def __init__(self, dt: float, beta: float = 1 / 4, gamma: float = 1 / 2):
        super().__init__(dt)
        self.beta = beta
        self.gamma = gamma

    def evaluate_t(self, x, u_tn, v_tn, a_tn):
        return self.evaluate_tnp1(x, u_tn, v_tn, a_tn)

    def evaluate_tnp1(self, x, u_tn, v_tn, a_tn):
        # Hughes 1987 Chapter 9
        dt, beta, gamma = self.dt, self.beta, self.gamma
        u_tilde = u_tn + dt * v_tn + dt**2 / 2 * (1 - 2 * beta) * a_tn
        v_tilde = v_tn + dt * (1 - gamma) * a_tn
        a_tnp1 = (x - u_tilde) / (beta * dt**2)
        v_tnp1 = v_tilde + gamma * dt * a_tnp1
        return x, v_tnp1, a_tnp1
