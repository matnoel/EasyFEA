# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""This module contains all available simulation classes."""

from .problem._problem_type import ProblemType
from ._simu import _Simu, load_simu, UnknownValues
from .problem._terms import Term, integrate_terms
from ._utils import save_pickle, load_pickle

# ------------------------------------------------------------------------------
# simulations
# ------------------------------------------------------------------------------
from ._inelastic import Inelastic
from ._elastic import Elastic
from ._hyperelastic import Hyperelastic
from ._incompressible_hyperelastic import IncompressibleHyperelastic
from ._phasefield import PhaseField
from ._beam import Beam
from ._thermal import Thermal
from ._weakforms import WeakForms

# ------------------------------------------------------------------------------
# DIC
# ------------------------------------------------------------------------------
from ._dic import DIC, load_dic
