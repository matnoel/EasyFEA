# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""
ComputeInvariants
=================

Compute invariants used in hyperelastic constitutive laws.
"""

from easyfea import terminal

try:
    import sympy
except ModuleNotFoundError as err:
    raise Exception("sympy must be installed!") from err


def __project_mandel(A, order_a: int = 4):
    assert order_a in [2, 4]

    # for xx, yy, zz, yz, xz, zy
    e = sympy.Array([[0, 5, 4], [5, 1, 3], [4, 3, 2]])

    def kron(a, b):
        return 1 if a == b else 0

    if order_a == 2:
        # Aij -> AI
        A_I = sympy.zeros(6, 1)

        for i in range(3):
            for j in range(3):
                A_I[e[i, j]] = sympy.sqrt(2 - kron(i, j)) * A[i, j]

        res = A_I

    elif order_a == 4:
        # Aijkl -> AIJ

        A_IJ = sympy.zeros(6, 6)

        for i in range(3):
            for j in range(3):
                for k in range(3):
                    for n in range(3):
                        A_IJ[e[i, j], e[k, n]] = (
                            sympy.sqrt((2 - kron(i, j)) * (2 - kron(k, n)))
                            * A[i, j, k, n]
                        )

        res = A_IJ

    else:
        raise Exception("Not implemented.")

    return res


def __my_diff(func, list_func: list, order: int | None = None):
    assert isinstance(list_func, list)

    diff = sympy.diff(func, *list_func).as_mutable()

    ndim = len(diff.shape)

    e = sympy.Array([[0, 5, 4], [5, 1, 3], [4, 3, 2]])

    # The use of a symmetrical matrix C on sympy is problematic here.
    # The off-diagonal terms are incorrectly weighted and need to be corrected.
    # The following function is used to correct the coefficients.
    if ndim == 2:
        for i in range(diff.shape[0]):
            for j in range(diff.shape[1]):
                if e[i, j] > 2:
                    diff[i, j] /= 2
    elif ndim == 4:
        for i in range(diff.shape[0]):
            for j in range(diff.shape[1]):
                for k in range(diff.shape[2]):
                    for n in range(diff.shape[3]):
                        if e[i, j] > 2 and e[k, n] > 2:
                            diff[i, j, k, n] /= 4
                        elif e[i, j] > 2 or e[k, n] > 2:
                            diff[i, j, k, n] /= 2

    if order is not None:
        diff = __project_mandel(diff, order)

    diff = sympy.sympify(diff)

    return diff


def compute(func, name: str, usepprint=True):
    terminal.print_section(name)

    myprint = sympy.pprint if usepprint else print

    func = sympy.sympify(sympy.expand(func))

    myprint(func)

    myprint(f"\nd{name}dC")
    myprint(__my_diff(func, [C], 2))

    myprint(f"\nd2{name}dC")
    myprint(__my_diff(func, [C, C], 4))


if __name__ == "__main__":
    terminal.clear()

    cxx, cyy, czz, cyz, cxz, cxy = sympy.symbols("cxx, cyy, czz, cyz, cxz, cxy")
    C = sympy.Matrix([[cxx, cxy, cxz], [cxy, cyy, cyz], [cxz, cyz, czz]])

    sympy.pprint(C)
    print()
    sympy.pprint(__project_mandel(C, 2))

    # -------------------------------------
    # I1
    # -------------------------------------

    I1 = sympy.trace(C)

    compute(I1, "I1")

    # -------------------------------------
    # I2
    # -------------------------------------

    I2 = 1 / 2 * (sympy.trace(C) ** 2 - sympy.trace(C * C))

    compute(I2, "I2")

    # -------------------------------------
    # I3
    # -------------------------------------

    I3 = sympy.det(C)

    compute(I3, "I3")

    # -------------------------------------
    # I4, I6 and I8
    # -------------------------------------

    T1x, T1y, T1z = sympy.symbols("T1x, T1y, T1z")
    T2x, T2y, T2z = sympy.symbols("T2x, T2y, T2z")

    T1 = sympy.Matrix([[T1x], [T1y], [T1z]])
    T2 = sympy.Matrix([[T2x], [T2y], [T2z]])

    I8 = T1.transpose() * (C * T2)

    compute(I8, "Ii")
