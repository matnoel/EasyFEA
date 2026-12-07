# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from ._boundary_conditions import BoundaryCondition, LagrangeCondition
from ._forms import _Form, BiLinearForm, LinearForm
from ._gauss import Gauss
from ._group_elem import _GroupElem, GroupElemFactory
from ._fearray import FeArray, transpose, trace, det, inv, tensor_prod, norm, normalize
from ._mesh import Mesh, load_mesh, calc_projector, mesh_optim
from ._mesher import Mesher
from ._utils import ElemType, MatrixType
from ._kinematics import Kinematics
from ._kelvin_mandel import Get_Pmat, Apply_Pmat

# must be after the import of FeArray, _GroupElem, MatrixType
from ._field import Field, sym_grad

from . import operators
