# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
.. _examples-meshes-shape-functions:

ShapeFunctions
==============

Create Lagrange finite element shape functions.
"""

# sphinx_gallery_thumbnail_number = 6

import numpy as np
import matplotlib.pyplot as plt
from easyfea import terminal, viz

try:
    import sympy
except ModuleNotFoundError as err:
    raise Exception("sympy must be installed!") from err

terminal.clear()

# SEGMENTS
# TRIANGLES
# QUADRANGLES
# TETRAHEDRON
# HEXAHEDRON
# PRISM

# ----------------------------------------------
# Options
# ----------------------------------------------

plot_dn = True
plot_ddn = True
plot_dddn = True
plot_ddddn = True

# coords = sympy.symbols("x, y, z")
coords = sympy.symbols("r, s, t")

# ----------------------------------------------
# Public functions
# ----------------------------------------------


def compute_and_print(polynom, *args, use_simplify=True, use_factor=True):
    """Compute and print shape functions and their derivatives for a given polynom.

    Parameters
    ----------
    polynom : function
        Polynomial basis function taking 1, 2, or 3 arguments.
    args : tuple
        Coordinates (1, 2, or 3 lists of x, y, z).
    use_simplify : bool, optional
        Simplify the shape functions. Default is True.
    use_factor : bool, optional
        Factor the shape functions. Default is True.
    """

    local_coords, dim = __get_local_coords_and_dim(*args)

    shape_functions = __get_shape_functions(
        polynom,
        local_coords,
        dim,
        use_simplify,
        use_factor,
    )

    __print_functions(shape_functions, dim, "N")

    # derivative_shape_functions
    if plot_dn:
        dN_functions = __get_derivative_functions(shape_functions, dim, 1)
        __print_functions(dN_functions, dim, "dN")

    if plot_ddn:
        ddN_functions = __get_derivative_functions(shape_functions, dim, 2)
        __print_functions(ddN_functions, dim, "ddN")

    if plot_dddn:
        dddN_functions = __get_derivative_functions(shape_functions, dim, 3)
        __print_functions(dddN_functions, dim, "dddN")

    if plot_ddddn:
        ddddN_functions = __get_derivative_functions(shape_functions, dim, 4)
        __print_functions(ddddN_functions, dim, "ddddN")


def plot_nodes(title: str, *args):
    local_coords, dim = __get_local_coords_and_dim(*args)
    npe = local_coords.shape[0]

    list_x, list_y, list_z = local_coords.T

    if dim == 3:
        ax = viz.matplotlib.init_axes(3, elev=16, azim=37)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
        ax.set_title(title)
        ax.axis("equal")

        ax.scatter(list_x, list_y, list_z)
        [ax.text(list_x[i], list_y[i], list_z[i], i) for i in range(npe)]
    else:
        ax = viz.matplotlib.init_axes(2)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(title)
        ax.axis("equal")
        ax.grid(zorder=-10)

        ax.scatter(list_x, list_y)
        [ax.text(list_x[i], list_y[i], i + 1) for i in range(npe)]


# ----------------------------------------------
# Private functions do not touch
# ----------------------------------------------


def __get_local_coords_and_dim(*args):
    # Get dim
    dim = len(args)
    assert dim in [1, 2, 3], "The number of lists in args must be 1, 2, or 3."

    # Get coordinates
    list_x = args[0]
    npe = len(list_x)

    list_y = args[1] if dim > 1 else [0] * npe
    assert len(list_y) == npe, (
        "The length of list_y must be equal to the length of list_x."
    )

    list_z = args[2] if dim > 2 else [0] * npe
    assert len(list_z) == npe, (
        "The length of list_z must be equal to the length of list_x."
    )

    local_coords = np.array([list_x, list_y, list_z]).T

    return local_coords, dim


def __get_shape_functions(
    polynom,
    local_coords: np.ndarray,
    dim: int,
    use_simplify=True,
    use_factor=True,
) -> list:
    npe = local_coords.shape[0]

    # construct matrix a
    matrix_A = __get_matrix_a(polynom, local_coords, dim)

    # Get symbols and coords symbols
    symbols = sympy.symbols(f"x0:{npe}")

    functions = []

    for i in range(npe):
        # construct vector b
        vector_b = np.zeros(npe)
        vector_b[i] = 1
        coefs = polynom(*coords[:dim])

        # solve x from A x = b
        vector_x = np.linalg.solve(matrix_A, vector_b)
        # check that A x = b
        assert np.linalg.norm(matrix_A @ vector_x - vector_b) <= 1e-12

        # construct shape function
        function = sum(coef * term for coef, term in zip(symbols, coefs))
        # apply values
        function = function.subs({key: value for key, value in zip(symbols, vector_x)})

        # apply function display properties
        function = __chop(function)
        if use_simplify:
            function = function.nsimplify()
        if use_factor:
            function = function.factor()

        functions.append(function)

    return functions


def __get_matrix_a(polynom, local_coords: np.ndarray, dim: int):
    npe = local_coords.shape[0]

    matrix_A = np.zeros((npe, npe))

    for n in range(npe):
        matrix_A[n] = polynom(*local_coords[n, :dim])

    return matrix_A


def __get_derivative_functions(functions, dim, order):
    assert isinstance(functions, list), "functions must be a list"
    assert dim in [1, 2, 3]
    assert order >= 1 and isinstance(order, int), "order must be >= 1"

    derivative_functions = []

    for function in functions:
        functions_per_dim = []

        # loop on dimensions
        for coord in coords[:dim]:
            func = function  # copy of `function`
            # loop to derive the func function
            for _ in range(order):
                func = func.diff(coord)
            functions_per_dim.append(func)

        derivative_functions.append(functions_per_dim)

    return derivative_functions


def __print_functions(functions: list, dim: int, name="", print_array=False):
    # lamba string (e.g. lamda r, s)
    lambda_str = f"lambda {', '.join(str(coord) for coord in coords[:dim])}"

    # print each functions
    for i, function in enumerate(functions):
        if isinstance(function, list):
            print(
                f"{name}{i + 1} = [{', '.join(f'{lambda_str} : {func}' for func in function)}]"
            )
        else:
            print(f"{name}{i + 1} = {lambda_str} : {function}")

    print()
    if print_array:
        end = ".reshape(-1, 1)" if len(np.shape(functions)) == 1 else ""
        num_functions = len(functions)
        print(
            f"{name} = np.array([{', '.join(f'{name}{i + 1}' for i in range(num_functions))}]){end}\n"
        )


def __chop(expr):
    """Recursive function that replaces small values in the sympy expression with zero."""
    if isinstance(expr, sympy.Float) and abs(expr) < 1e-12:
        return sympy.S.Zero
    elif isinstance(expr, sympy.Add):
        return sympy.Add(*[__chop(arg) for arg in expr.args])
    elif isinstance(expr, sympy.Mul):
        return sympy.Mul(*[__chop(arg) for arg in expr.args])
    elif isinstance(expr, sympy.Pow):
        return sympy.Pow(__chop(expr.base), expr.exp)
    else:
        return expr


# ----------------------------------------------
# SEGMENTS
# ----------------------------------------------


def do_segments():
    # ----------------------------------------------
    # SEG 2
    # ----------------------------------------------
    #       v
    #       ^
    #       |
    #       |
    #  0----+----1 --> u
    # ----------------------------------------------

    name = "SEG2"
    terminal.print_section(name)

    list_x = [-1, 1]
    plot_nodes(name, list_x)

    polynom = lambda x: [x, 1]
    compute_and_print(polynom, list_x)

    # ----------------------------------------------
    # SEG 3
    # ----------------------------------------------
    #       v
    #       ^
    #       |
    #       |
    #  0----2----1 --> u
    # ----------------------------------------------

    name = "SEG3"
    terminal.print_section(name)

    list_x = [-1, 1, 0]
    plot_nodes(name, list_x)

    polynom = lambda x: [x**2, x, 1]
    compute_and_print(polynom, list_x)

    # ----------------------------------------------
    # SEG 4
    # ----------------------------------------------
    #        v
    #        ^
    #        |
    #        |
    #  0---2-+-3---1 --> u
    # ----------------------------------------------

    name = "SEG4"
    terminal.print_section(name)

    list_x = [-1, 1, -1 / 3, 1 / 3]
    plot_nodes(name, list_x)

    polynom = lambda x: [x**3, x**2, x, 1]
    compute_and_print(polynom, list_x, use_factor=False)

    # ----------------------------------------------
    # SEG 5
    # ----------------------------------------------
    #        v
    #        ^
    #        |
    #        |
    #  0--2--3--4--1 --> u
    # ----------------------------------------------

    name = "SEG5"
    terminal.print_section(name)

    list_x = [-1, 1, -1 / 2, 0, 1 / 2]
    plot_nodes(name, list_x)

    polynom = lambda x: [x**4, x**3, x**2, x, 1]

    compute_and_print(polynom, list_x, use_factor=False)


# ----------------------------------------------
# TRIANGLES
# ----------------------------------------------


def do_triangles():
    # ----------------------------------------------
    # TRI3
    # ----------------------------------------------
    # v
    # ^
    # |
    # 2
    # |`\
    # |  `\
    # |    `\
    # |      `\
    # |        `\
    # 0----------1 --> u
    # ----------------------------------------------

    name = "TRI3"
    terminal.print_section(name)

    list_x = [0, 1, 0]
    list_y = [0, 0, 1]
    plot_nodes(name, list_x, list_y)

    polynom = lambda x, y: [x, y, 1]

    compute_and_print(polynom, list_x, list_y)

    # ----------------------------------------------
    # TRI6
    # ----------------------------------------------
    # v
    # ^
    # |
    # 2
    # |`\
    # |  `\
    # 5    `4
    # |      `\
    # |        `\
    # 0----3-----1 --> u
    # ----------------------------------------------

    name = "TRI6"
    terminal.print_section(name)

    list_x = [0, 1, 0, 0.5, 0.5, 0]
    list_y = [0, 0, 1, 0, 0.5, 0.5]
    plot_nodes(name, list_x, list_y)

    polynom = lambda x, y: [x**2, y**2, x * y, x, y, 1]

    compute_and_print(polynom, list_x, list_y)

    # ----------------------------------------------
    # TRI10
    # ----------------------------------------------
    # v
    # ^
    # |
    # 2
    # | \
    # 7   6
    # |     \
    # 8  (9)  5
    # |         \
    # 0---3---4---1 --> u
    # ----------------------------------------------

    name = "TRI10"
    terminal.print_section(name)

    # fmt: off
    list_x = [
        0,1,0,
        1/3,2/3,
        2/3, 1/3,
        0,0,
        1/3
    ]
    list_y = [
        0,0,1,
        0,0,
        1/3, 2/3,
        2/3,1/3,
        1/3
    ]
    # fmt: off
    plot_nodes(name, list_x, list_y)

    polynom = lambda x, y: [x**3, y**3, x**2 * y, x * y**2, x**2, y**2, x * y, x, y, 1]

    compute_and_print(polynom, list_x, list_y, use_factor=False)

    # ----------------------------------------------
    # TRI15
    # ----------------------------------------------
    #
    # 2
    # | \
    # 9   8
    # |     \
    # 10 (14)  7
    # |         \
    # 11 (12) (13) 6
    # |             \
    # 0---3---4---5---1
    # ----------------------------------------------

    name = "TRI15"
    terminal.print_section(name)

    # fmt: off
    list_x = [
        0,1,0,
        1/4,1/2,3/4,
        3/4,1/2,1/4,
        0,0,0,
        1/4,1/2,1/4
    ]
    list_y = [
        0,0,1,
        0,0,0,
        1/4,1/2,3/4,
        3/4,1/2,1/4,
        1/4,1/4,1/2
    ]
    # fmt: on
    plot_nodes(name, list_x, list_y)

    polynom = lambda x, y: [
        x**4,
        x**3 * y,
        x**2 * y**2,
        x * y**3,
        y**4,
        x**3,
        x**2 * y,
        x * y**2,
        y**3,
        x**2,
        x * y,
        y**2,
        x,
        y,
        1,
    ]

    compute_and_print(polynom, list_x, list_y, use_factor=False)


# ----------------------------------------------
# QUADRANGLES
# ----------------------------------------------


def do_quadrangles():
    # ----------------------------------------------
    # QUAD4
    # ----------------------------------------------
    #       v
    #       ^
    #       |
    # 3-----------2
    # |     |     |
    # |     |     |
    # |     +---- | --> u
    # |           |
    # |           |
    # 0-----------1
    # ----------------------------------------------

    name = "QUAD4"
    terminal.print_section(name)

    list_x = [-1, 1, 1, -1]
    list_y = [-1, -1, 1, 1]
    plot_nodes(name, list_x, list_y)

    polynom = lambda x, y: [x * y, x, y, 1]

    compute_and_print(polynom, list_x, list_y)

    # ----------------------------------------------
    # QUAD8
    # ----------------------------------------------
    #       v
    #       ^
    #       |
    # 3-----6-----2
    # |     |     |
    # |     |     |
    # 7     +---- 5 --> u
    # |           |
    # |           |
    # 0-----4-----1
    # ----------------------------------------------

    name = "QUAD8"
    terminal.print_section(name)

    list_x = [-1, 1, 1, -1, 0, 1, 0, -1]
    list_y = [-1, -1, 1, 1, -1, 0, 1, 0]
    plot_nodes(name, list_x, list_y)

    polynom = lambda x, y: [x**2 * y, y**2 * x, x**2, y**2, x * y, x, y, 1]

    compute_and_print(polynom, list_x, list_y, use_factor=True)

    # ----------------------------------------------
    # QUAD9
    # ----------------------------------------------
    #       v
    #       ^
    #       |
    # 3-----6-----2
    # |     |     |
    # |     |     |
    # 7     8---- 5 --> u
    # |           |
    # |           |
    # 0-----4-----1
    # ----------------------------------------------

    name = "QUAD9"
    terminal.print_section(name)

    list_x = [-1, 1, 1, -1, 0, 1, 0, -1, 0]
    list_y = [-1, -1, 1, 1, -1, 0, 1, 0, 0]
    plot_nodes(name, list_x, list_y)

    polynom = lambda x, y: [x**2 * y**2, x**2 * y, y**2 * x, x**2, y**2, x * y, x, y, 1]

    compute_and_print(polynom, list_x, list_y, use_factor=True)


# ----------------------------------------------
# TETRAHEDRON
# ----------------------------------------------


def do_tetrahedron():
    # ----------------------------------------------
    # TETRA4
    # ----------------------------------------------
    #                    v
    #                  .
    #                ,/
    #               /
    #            2
    #          ,/|`\
    #        ,/  |  `\
    #      ,/    '.   `\
    #    ,/       |     `\
    #  ,/         |       `\
    # 0-----------'.--------1 --> u
    #  `\.         |      ,/
    #     `\.      |    ,/
    #        `\.   '. ,/
    #           `\. |/
    #              `3
    #                 `\.
    #                    ` w
    # ----------------------------------------------

    name = "TETRA4"
    terminal.print_section(name)

    list_x = [0, 1, 0, 0]
    list_y = [0, 0, 1, 0]
    list_z = [0, 0, 0, 1]
    plot_nodes(name, list_x, list_y, list_z)

    polynom = lambda x, y, z: [x, y, z, 1]

    compute_and_print(polynom, list_x, list_y, list_z)

    # ----------------------------------------------
    # TETRA10
    # ----------------------------------------------
    #                    v
    #                  .
    #                ,/
    #               /
    #            2
    #          ,/|`\
    #        ,/  |  `\
    #      ,6    '.   `5
    #    ,/       8     `\
    #  ,/         |       `\
    # 0--------4--'.--------1 --> u
    #  `\.         |      ,/
    #     `\.      |    ,9
    #        `7.   '. ,/
    #           `\. |/
    #              `3
    #                 `\.
    #                    ` w
    # ----------------------------------------------

    name = "TETRA10"
    terminal.print_section(name)

    list_x = [0, 1, 0, 0, 0.5, 0.5, 0, 0, 0, 0.5]
    list_y = [0, 0, 1, 0, 0, 0.5, 0.5, 0, 0.5, 0]
    list_z = [0, 0, 0, 1, 0, 0, 0, 0.5, 0.5, 0.5]
    plot_nodes(name, list_x, list_y, list_z)

    polynom = lambda x, y, z: [x**2, y**2, z**2, x * y, x * z, y * z, x, y, z, 1]

    compute_and_print(polynom, list_x, list_y, list_z)


# ----------------------------------------------
# HEXAHEDRON
# ----------------------------------------------


def do_hexahedron():
    # ----------------------------------------------
    # HEXA8
    # ----------------------------------------------
    #        v
    # 3----------2
    # |\     ^   |\
    # | \    |   | \
    # |  \   |   |  \
    # |   7------+---6
    # |   |  +-- |-- | -> u
    # 0---+---\--1   |
    #  \  |    \  \  |
    #   \ |     \  \ |
    #    \|      w  \|
    #     4----------5
    # ----------------------------------------------

    name = "HEXA8"
    terminal.print_section(name)

    list_x = [-1, 1, 1, -1, -1, 1, 1, -1]
    list_y = [-1, -1, 1, 1, -1, -1, 1, 1]
    list_z = [-1, -1, -1, -1, 1, 1, 1, 1]
    plot_nodes(name, list_x, list_y, list_z)

    polynom = lambda x, y, z: [x * y * z, x * y, x * z, y * z, x, y, z, 1]

    compute_and_print(polynom, list_x, list_y, list_z)

    # ----------------------------------------------
    # HEXA20
    # ----------------------------------------------
    #        v
    # 3----13----2
    # |\     ^   |\
    # | 15   |   | 14
    # 9  \   |   11 \
    # |   7----19+---6
    # |   |  +-- |-- | -> u
    # 0---+-8-\--1   |
    #  \  17   \  \  18
    #  10 |     \  12|
    #    \|      w  \|
    #     4----16----5
    # ----------------------------------------------

    name = "HEXA20"
    terminal.print_section(name)

    # fmt: off
    list_x = [-1,1,1,-1,
            -1,1,1,-1,
            0,-1,-1,1,
            1,0,1,-1,
            0,-1,1,0]
    list_y = [-1,-1,1,1,
            -1,-1,1,1,
            -1,0,-1,0,
            -1,1,1,1,
            -1,0,0,1]
    list_z = [-1,-1,-1,-1,
            1,1,1,1,
            -1,-1,0,-1,
            0,-1,0,0,
            1,1,1,1]
    # fmt: on
    plot_nodes(name, list_x, list_y, list_z)

    polynom = lambda x, y, z: [
        x**2 * y * z,
        y**2 * x * z,
        z**2 * x * y,
        x**2 * y,
        y**2 * x,
        z**2 * x,
        x**2 * z,
        y**2 * z,
        z**2 * y,
        x**2,
        y**2,
        z**2,
        x * y,
        x * z,
        y * z,
        x,
        y,
        z,
        x * y * z,
        1,
    ]

    compute_and_print(
        polynom, list_x, list_y, list_z, use_simplify=True, use_factor=True
    )

    # ----------------------------------------------
    # HEXA27
    # ----------------------------------------------
    #
    # 3----13----2
    # |\         |\
    # |15    24  | 14
    # 9  \ 20    11 \
    # |   7----19+---6
    # |22 |  26  | 23|
    # 0---+-8----1   |
    #  \ 17    25 \  18
    #  10 |  21    12|
    #    \|         \|
    #     4----16----5
    # ----------------------------------------------

    name = "HEXA27"
    terminal.print_section(name)

    # fmt: off
    list_x = [
        -1,1,1,-1,
        -1,1,1,-1,
        0,-1,-1,1,
        1,0,1,-1,
        0,-1,1,0,
        0,0,-1,1,
        0,0,0
    ]
    list_y = [
        -1,-1,1,1,
        -1,-1,1,1,
        -1,0,-1,0,
        -1,1,1,1,
        -1,0,0,1,
        0,-1,0,0,
        1,0,0
    ]
    list_z = [
        -1,-1,-1,-1,
        1,1,1,1,
        -1,-1,0,-1,
        0,-1,0,0,
        1,1,1,1,
        -1,0,0,0,
        0,1,0
    ]
    # fmt: on
    plot_nodes(name, list_x, list_y, list_z)

    polynom = lambda x, y, z: [
        x**2 * z**2 * y,
        x**2 * y**2 * z,
        y**2 * z**2 * x,
        x**2 * z**2 * y**2,
        x**2 * y**2,
        x**2 * z**2,
        y**2 * z**2,
        x**2 * y * z,
        y**2 * x * z,
        z**2 * x * y,
        x**2 * y,
        y**2 * x,
        z**2 * x,
        x**2 * z,
        y**2 * z,
        z**2 * y,
        x**2,
        y**2,
        z**2,
        x * y,
        x * z,
        y * z,
        x,
        y,
        z,
        x * y * z,
        1,
    ]

    compute_and_print(
        polynom, list_x, list_y, list_z, use_simplify=True, use_factor=True
    )


# ----------------------------------------------
# PRISM
# ----------------------------------------------


def do_prism():
    # ----------------------------------------------
    # PRISM6
    # ----------------------------------------------
    #            w
    #            ^
    #            |
    #            3
    #          ,/|`\
    #        ,/  |  `\
    #      ,/    |    `\
    #     4------+------5
    #     |      |      |
    #     |    ,/|`\    |
    #     |  ,/  |  `\  |
    #     |,/    |    `\|
    #    ,|      |      |\
    #  ,/ |      0      | `\
    # u   |    ,/ `\    |    v
    #     |  ,/     `\  |
    #     |,/         `\|
    #     1-------------2
    # ----------------------------------------------

    name = "PRISM6"
    terminal.print_section(name)

    list_x = [0, 1, 0, 0, 1, 0]
    list_y = [0, 0, 1, 0, 0, 1]
    list_z = [-1, -1, -1, 1, 1, 1]
    plot_nodes(name, list_x, list_y, list_z)

    polynom = lambda x, y, z: [x * z, y * z, x, y, z, 1]

    compute_and_print(polynom, list_x, list_y, list_z)

    # ----------------------------------------------
    # PRISM15
    # ----------------------------------------------
    #            w
    #            ^
    #            |
    #            3
    #          ,/|`\
    #        12  |  13
    #      ,/    |    `\
    #     4------14-----5
    #     |      8      |
    #     |    ,/|`\    |
    #     |  ,/  |  `\  |
    #     |,/    |    `\|
    #    ,10     |      11
    #  ,/ |      0      | \
    # u   |    ,/ `\    |   v
    #     |  ,6     `7  |
    #     |,/         `\|
    #     1------9------2
    # ----------------------------------------------

    name = "PRISM15"
    terminal.print_section(name)

    list_x = [0, 1, 0, 0, 1, 0, 0.5, 0, 0, 0.5, 1, 0, 0.5, 0, 0.5]
    list_y = [0, 0, 1, 0, 0, 1, 0, 0.5, 0, 0.5, 0, 1, 0, 0.5, 0.5]
    list_z = [-1, -1, -1, 1, 1, 1, -1, -1, 0, -1, 0, 0, 1, 1, 1]
    plot_nodes(name, list_x, list_y, list_z)

    polynom = lambda x, y, z: [
        x**2 * z,
        y**2 * z,
        z**2 * x,
        z**2 * y,
        x * y * z,
        x**2,
        y**2,
        z**2,
        x * y,
        x * z,
        y * z,
        x,
        y,
        z,
        1,
    ]

    compute_and_print(polynom, list_x, list_y, list_z)

    # ----------------------------------------------
    # PRISM18
    # ----------------------------------------------
    #            w
    #            ^
    #            |
    #            3
    #          ,/|`\
    #        12  |  13
    #      ,/    |    `\
    #     4------14-----5
    #     |      8      |
    #     |    ,/|`\    |
    #     |  15  |  16  |
    #     |,/    |    `\|
    #    ,10-----17-----11
    #  ,/ |      0      | \
    # u   |    ,/ `\    |   v
    #     |  ,6     `7  |
    #     |,/         `\|
    #     1------9------2
    # ----------------------------------------------

    name = "PRISM18"
    terminal.print_section(name)

    list_x = [0, 1, 0, 0, 1, 0, 0.5, 0, 0, 0.5, 1, 0, 0.5, 0, 0.5, 0.5, 0, 0.5]
    list_y = [0, 0, 1, 0, 0, 1, 0, 0.5, 0, 0.5, 0, 1, 0, 0.5, 0.5, 0, 0.5, 0.5]
    list_z = [-1, -1, -1, 1, 1, 1, -1, -1, 0, -1, 0, 0, 1, 1, 1, 0, 0, 0]
    plot_nodes(name, list_x, list_y, list_z)

    polynom = lambda x, y, z: [
        x**2,
        y**2,
        x * y,
        x,
        y,
        1,
        x**2 * z,
        y**2 * z,
        x * y * z,
        x * z,
        y * z,
        z,
        x**2 * z**2,
        y**2 * z**2,
        x * y * z**2,
        x * z**2,
        y * z**2,
        z**2,
    ]

    compute_and_print(polynom, list_x, list_y, list_z)


# ----------------------------------------------
# MAIN
# ----------------------------------------------

if __name__ == "__main__":
    do_segments()

    do_triangles()

    do_quadrangles()

    do_tetrahedron()

    do_hexahedron()

    do_prism()

    plt.show()
