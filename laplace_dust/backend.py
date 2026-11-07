"""The array backend: numpy by default, jax.numpy when the caller asks for it.

Every function in this package takes an optional ``xp`` argument and starts with ``xp = array_module(xp)``.
Because the model uses only elementary operations (exp, log1p, power, where, sums), the same code runs under
``jax.numpy`` and can be differentiated with ``jax.grad`` or compiled with ``jax.jit``.
"""
from __future__ import annotations

from types import ModuleType

import numpy as np


def array_module(xp: ModuleType | None = None) -> ModuleType:
    """Return the array module to compute with: ``numpy`` when ``xp`` is None, otherwise ``xp`` itself."""
    return np if xp is None else xp  # the caller decides; nothing is imported on their behalf
