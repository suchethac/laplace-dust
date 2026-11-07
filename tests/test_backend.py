"""Tests for laplace_dust.backend: the one-line switch between numpy and jax.numpy."""
import numpy as np


def test_array_module_defaults_to_numpy():
    from laplace_dust.backend import array_module

    assert array_module() is np


def test_array_module_passes_through():
    from laplace_dust.backend import array_module

    class Fake:  # any object standing in for an array module
        pass

    assert array_module(Fake) is Fake
