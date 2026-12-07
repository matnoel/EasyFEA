# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from ._hyperbolic import _Hyperbolic


class EulerImplicit(_Hyperbolic):
    r"""Backward Euler (first order, dissipative): :math:`\vrm^{n+1} = (\urm^{n+1}-\urm^n)/\dt`, :math:`\arm^{n+1} = (\vrm^{n+1} - \vrm^n)/\dt`."""

    def evaluate_t(self, x, u_tn, v_tn, a_tn):
        return self.evaluate_tnp1(x, u_tn, v_tn, a_tn)

    def evaluate_tnp1(self, x, u_tn, v_tn, a_tn):
        dt = self.dt
        v_tnp1 = (x - u_tn) / dt
        a_tnp1 = (v_tnp1 - v_tn) / dt
        return x, v_tnp1, a_tnp1
