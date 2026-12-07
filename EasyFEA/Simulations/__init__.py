# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""This module contains all available simulation classes."""

from .Problem._problem_type import ProblemType
from ._simu import _Simu, Load_Simu, UnknownValues
from .Problem._terms import Term, Integrate_terms
from ._utils import Save_pickle, Load_pickle

# ------------------------------------------------------------------------------
# simulations
# ------------------------------------------------------------------------------
from ._inelastic import InElastic
from ._elastic import Elastic
from ._hyperelastic import HyperElastic
from ._incompressible_hyperelastic import IncompressibleHyperElastic
from ._phasefield import PhaseField
from ._beam import Beam
from ._shell import Shell
from ._thermal import Thermal
from ._weakforms import WeakForms

# ------------------------------------------------------------------------------
# DIC
# ------------------------------------------------------------------------------
from ._dic import DIC, Load_DIC
