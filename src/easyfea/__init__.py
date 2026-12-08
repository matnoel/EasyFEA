# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from .utilities import terminal, paths, Tic, mpi
from .fem import Mesher, ElemType, Mesh, MatrixType
from .solvers import SolverType
from . import geoms, io, models, simulations, solvers, viz
from .simulations import time_schemes
from .__about__ import __version__
