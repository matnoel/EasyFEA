# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""jax plumbing for constitutive kernels: float64, the ``(ne, nq)`` lift, the Kelvin boundary.

Optional (``pip install easyfea[jax]``). Importing this module imports jax, so import it inside a function on the eager path.
"""

from typing import Callable

import numpy as np

from ..fem._fearray import FeArray
from ..fem import _kelvin_mandel
from ..utilities._requires import create_requires_decorator

try:
    import jax
    import jax.numpy as jnp
except ImportError:
    pass

requires_jax = create_requires_decorator("jax")


@requires_jax
def enable_x64() -> None:
    """Switches jax to float64. Call it before building any kernel: the default is float32."""
    jax.config.update("jax_enable_x64", True)


@requires_jax
def kelvin_to_tensor(vec):
    """Kelvin ``(6,)`` vector → symmetric ``(3, 3)`` tensor, at one point.

    Differentiating through this gives a ``(6, 6)`` hessian already in Kelvin notation, not a ``(3, 3, 3, 3)`` to project.
    """
    return jnp.einsum("I,Iij->ij", vec, _kelvin_mandel.BASIS)


@requires_jax
def vmap_e_q(kernel: Callable, in_axes: int | tuple = 0) -> Callable:
    """Lifts a one-point kernel to ``(ne, nq, ...)`` fields; arguments and outputs may be pytrees, each output array returned as a :class:`.FeArray`.

    Parameters
    ----------
    kernel : Callable
        function of one or more single-point arrays
    in_axes : int | tuple, optional
        as :func:`jax.vmap` reads it, applied to the element and the quadrature-point axis
    """
    mapped = jax.jit(jax.vmap(jax.vmap(kernel, in_axes=in_axes), in_axes=in_axes))

    def field(*args):
        out = mapped(*jax.tree_util.tree_map(jnp.asarray, args))
        return jax.tree_util.tree_map(lambda a: FeArray.asfearray(np.asarray(a)), out)

    return field
