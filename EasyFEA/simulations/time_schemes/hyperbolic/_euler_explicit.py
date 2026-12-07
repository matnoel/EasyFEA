# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from ._hyperbolic import _Hyperbolic


class EulerExplicit(_Hyperbolic):
    r"""Forward Euler (first order, linear only, stable for :math:`\dt < h_e / c`): solves :math:`\Mrm\,\arm^n = \Frm^n - \Crm\vrm^n - \Krm\urm^n`, then :math:`\urm^{n+1} = \urm^n + \dt\vrm^n`, :math:`\vrm^{n+1} = \vrm^n + \dt\arm^n`."""

    unknown = "a"

    def evaluate_t(self, x, u_tn, v_tn, a_tn):
        return u_tn, v_tn, x

    def evaluate_tnp1(self, x, u_tn, v_tn, a_tn):
        dt = self.dt
        return u_tn + dt * v_tn, v_tn + dt * x, x
