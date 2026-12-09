# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Module implementing constitutive laws used in simulations."""

from ._behavior import (
    _Behavior,
    MaterialPoint,
    PointUpdate,
    newton,
    trace,
    compute_deviator,
    compute_von_mises_stress,
    ONE,
    ZERO_TENSOR,
    ZERO_SCALAR,
)
from . import isotropic_hardening
from . import yield_surfaces
from ._maxwell import Maxwell
from ._plasticity import Plasticity, Norton, Chaboche
