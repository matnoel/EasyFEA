# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from ._hyperbolic import _Hyperbolic


class Midpoint(_Hyperbolic):
    r"""Midpoint rule, every field and the external load at the middle of the step: :math:`\vrm^{n+1} = 2/\dt\,(\urm^{n+1}-\urm^n) - \vrm^n`, :math:`\arm^{n+1} = 2/\dt\,(\vrm^{n+1}-\vrm^n) - \arm^n`."""

    def evaluate_t(self, x, u_tn, v_tn, a_tn):
        u_tnp1, v_tnp1, a_tnp1 = self.evaluate_tnp1(x, u_tn, v_tn, a_tn)
        return (u_tnp1 + u_tn) / 2, (v_tnp1 + v_tn) / 2, (a_tnp1 + a_tn) / 2

    def evaluate_tnp1(self, x, u_tn, v_tn, a_tn):
        dt = self.dt
        v_tnp1 = 2 / dt * (x - u_tn) - v_tn
        a_tnp1 = 2 / dt * (v_tnp1 - v_tn) - a_tn
        return x, v_tnp1, a_tnp1
