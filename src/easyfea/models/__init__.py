# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Module implementing constitutive laws used in simulations."""

from . import beam
from . import elastic
from . import hyperelastic
from . import inelastic
from ._phasefield import PhaseField
from ._thermal import Thermal
from ._weakforms import WeakForms

from ._utils import _IModel, create_heterogeneous_array
from ._pmat import get_pmat, apply_pmat
