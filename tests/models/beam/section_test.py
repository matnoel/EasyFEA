# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""Section properties of a rectangle and a circle, against their closed forms."""

import numpy as np
import pytest

from easyfea.fem import ElemType
from easyfea.geoms import Circle, Domain
from easyfea.models.beam import _section

B, H = 0.1, 0.2


@pytest.fixture(scope="module")
def rectangle():
    """Centred on its centroid, as the beam hands it over."""
    mesh = Domain((-B / 2, -H / 2), (B / 2, H / 2), B / 4).create_mesh_2d(
        [], ElemType.QUAD4, is_organised=True
    )
    return mesh


def test_section_area_is_b_h(rectangle):
    assert np.isclose(_section.get_area(rectangle), B * H)


def test_section_second_moments_are_the_rectangle_ones(rectangle):
    # x is the beam's z, y the beam's y
    assert np.isclose(_section.get_second_moment_y(rectangle), H * B**3 / 12)
    assert np.isclose(_section.get_second_moment_z(rectangle), B * H**3 / 12)


def test_section_product_moment_vanishes_with_a_symmetry_axis(rectangle):
    assert abs(_section.get_product_moment_yz(rectangle)) < 1e-14


def test_section_torsion_constant_is_the_polar_moment(rectangle):
    polar = _section.get_second_moment_y(rectangle) + _section.get_second_moment_z(
        rectangle
    )
    assert np.isclose(_section.get_torsion_constant(rectangle), polar)


def test_section_shear_factors_of_a_rectangle_are_5_6(rectangle):
    ky, kz = _section.get_shear_correction_factors(rectangle)
    assert abs(ky - 5 / 6) < 5e-2 and abs(kz - 5 / 6) < 5e-2


def test_section_shear_factors_of_a_circle_are_6_7():
    circle = Circle((0, 0), 0.1, 0.02).create_mesh_2d([], ElemType.TRI6)
    ky, kz = _section.get_shear_correction_factors(circle)
    assert abs(ky - 6 / 7) < 1e-2 and abs(kz - 6 / 7) < 1e-2
