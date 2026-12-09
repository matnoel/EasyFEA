# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""jax plumbing: float64, Kelvin lift, the (ne, nq) vmap. Skipped whole when jax is absent."""

import numpy as np
import pytest

pytest.importorskip("jax")

from easyfea.fem._fearray import FeArray
from easyfea.models import _autodiff


def test_enable_x64_switches_jax_to_float64():
    import jax.numpy as jnp

    _autodiff.enable_x64()
    assert jnp.zeros(1).dtype == jnp.float64


def test_kelvin_to_tensor_is_symmetric():
    _autodiff.enable_x64()
    tensor = np.asarray(_autodiff.kelvin_to_tensor(np.arange(1.0, 7.0)))
    assert tensor.shape == (3, 3)
    assert np.allclose(tensor, tensor.T)


def test_vmap_e_q_lifts_a_point_kernel_to_fearrays():
    _autodiff.enable_x64()
    field = _autodiff.vmap_e_q(lambda a, b: a * b.sum())
    a = np.arange(6.0).reshape(2, 3)
    b = np.ones((2, 3, 4))
    out = field(a, b)
    assert isinstance(out, FeArray)
    assert np.allclose(out, 4 * a)
