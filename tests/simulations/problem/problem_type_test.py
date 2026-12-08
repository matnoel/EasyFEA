# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

from easyfea.simulations import ProblemType


def test_problem_type_is_the_string_it_names():
    problem_type = ProblemType("elastic")

    assert isinstance(problem_type, str)
    assert problem_type == "elastic"
