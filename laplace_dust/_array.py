"""Choose numpy or jax.numpy from the inputs, so that one implementation serves both.  JAX is never imported here."""
import sys

import numpy as np


def namespace(*values):
    """jax.numpy when any value is a JAX array (or is being traced by jit, grad or vmap), numpy otherwise."""
    jax = sys.modules.get("jax")  # a JAX value can only exist if the user has already imported jax
    if jax is not None and any(isinstance(value, jax.Array) for value in values):
        return jax.numpy
    return np
