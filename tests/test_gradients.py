"""Tests for laplace_dust.gradients: the closed-form derivatives of ln T for the gamma family."""
import numpy as np

from laplace_dust import families as F
from laplace_dust import gradients as D


def test_gradients_match_finite_differences():
    k, tau, th, h = np.array([0.3, 1.0, 4.0]), 0.85, 0.1, 1e-6
    fd_tau = (np.log(F.gamma(k, tau + h, th)) - np.log(F.gamma(k, tau - h, th))) / (2 * h)
    fd_th = (np.log(F.gamma(k, tau, th + h)) - np.log(F.gamma(k, tau, th - h))) / (2 * h)
    assert np.allclose(D.dlnT_dtau(k, tau, th), fd_tau, atol=1e-6)
    assert np.allclose(D.dlnT_dtheta(k, tau, th), fd_th, atol=1e-5)
