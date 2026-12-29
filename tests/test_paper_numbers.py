"""The few numbers that pin this implementation to the paper."""
import numpy as np
from scipy import integrate, stats

from laplace_dust import effective_opacity, extinction_curve, gamma, laplace_numeric, load_ssp, load_wd01
from laplace_dust import attenuation

MW = load_wd01("MW")


def test_worked_example_of_section_2():
    """Half the light behind tau_V = 0.1 and half behind 3: T = 0.48, A_V = 0.80, A_FUV = 1.08, ratio 1.34 instead of 3."""
    A = attenuation(laplace_numeric(np.array([1.0, 3.0]), [0.1, 3.0], [0.5, 0.5]))
    assert np.isclose(A[0], 0.80, atol=0.01) and np.isclose(A[1], 1.08, atol=0.01) and np.isclose(A[1] / A[0], 1.34, atol=0.01)


def test_gamma_closed_form_is_the_laplace_transform():
    k, tau, theta = np.array([0.1, 1.0, 3.0, 6.0]), 0.85, 0.10
    pdf = stats.gamma(a=tau / theta, scale=theta).pdf
    numeric = [integrate.quad(lambda t: pdf(t) * np.exp(-kk * t), 0, 100)[0] for kk in k]
    assert np.allclose(gamma(k, tau, theta), numeric, atol=1e-6)


def test_grain_landmarks_quoted_in_the_paper():
    lam = np.array([1500.0, 2175.0])
    assert np.allclose(extinction_curve(MW, lam), [2.8, 3.1], atol=0.15)  # WD01 MW, f_C = 1
    assert np.isclose(effective_opacity(MW, lam, eta=1.0)[0], 5.5, atol=0.3)  # the eta = 1 evaluation


def test_shipped_draws_reproduce_the_posterior_medians():
    """The medians of the 2000 shipped draws are within a tenth of the error of the full sample's medians."""
    from laplace_dust import POSTERIOR, load_posterior

    draws = load_posterior()
    assert set(draws) == {*POSTERIOR, "f_C", "f_C_z1"} and all(d.dtype == np.float32 and len(d) == 2000 for d in draws.values())
    for name, (median, low, high) in POSTERIOR.items():
        assert abs(np.median(draws[name]) - median) < 0.1 * (high - low) / 2, name
    assert np.all(draws["f_C"] == 0.5) and np.all(draws["f_C_z1"] == 0.5)  # fixed in the fit
