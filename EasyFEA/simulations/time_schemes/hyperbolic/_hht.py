# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from ....utilities import _params
from ._hyperbolic import _Hyperbolic
from ._newmark import Newmark


class HHT(_Hyperbolic):
    r"""Hilber–Hughes–Taylor-:math:`\alpha` method in Doyen, Ern & Piperno's form (SIAM J. Sci. Comput. 33(1), 2011): only u and the external load are shifted, :math:`\urm_t = (1-\alpha)\urm^{n+1} + \alpha\urm^n`, and :math:`\beta = (1+\alpha)^2/4`, :math:`\gamma = 1/2+\alpha` damp the high frequencies; 0 is Newmark."""

    alpha: float = _params.IntervalccScalarParameter(0.0, 1 / 3)
    """in [0, 1/3], the range of Doyen et al. 2011's stability and accuracy proof"""

    def __init__(self, dt: float, alpha: float = 1 / 6):
        super().__init__(dt)
        self.alpha = alpha

    @property
    def beta(self) -> float:
        return 1 / 4 * (1 + self.alpha) ** 2

    @property
    def gamma(self) -> float:
        return 1 / 2 + self.alpha

    def evaluate_t(self, x, u_tn, v_tn, a_tn):
        u_tnp1, v_tnp1, a_tnp1 = self.evaluate_tnp1(x, u_tn, v_tn, a_tn)
        return (1 - self.alpha) * u_tnp1 + self.alpha * u_tn, v_tnp1, a_tnp1

    def evaluate_tnp1(self, x, u_tn, v_tn, a_tn):
        return Newmark.evaluate_tnp1(self, x, u_tn, v_tn, a_tn)  # type: ignore [arg-type]
