# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Module containing the geometric functions used to build meshes."""

from ._domain import Domain
from ._circle import Circle, CircleArc
from ._contour import Contour
from ._geom import _Geom
from ._line import Line
from ._points import Points

from ._utils import (
    Point,
    as_point,
    as_coords,
    normalize,
    distance_to_polyline,
    translate,
    rotate,
    mirror,
    compute_circle_triangle,
    get_circle_coords,
    find_circles_intersections,
    compute_angle_between,
    compute_jacobian_matrix,
    fillet,
)


def _init_geoms_n_instance():
    """Initalizes the number of instance for each geom classes."""
    Domain._init_ninstance()
    Circle._init_ninstance()
    CircleArc._init_ninstance()
    Contour._init_ninstance()
    Line._init_ninstance()
    Points._init_ninstance()
