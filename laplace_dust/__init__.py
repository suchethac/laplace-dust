"""laplace_dust: galaxy dust attenuation as a Laplace transform of the star-dust geometry.

The idea in five lines:

1. Stars of age t are seen through a distribution of V-band optical depths P(tau_V | t).
2. The fraction of their light that escapes at wavelength lambda is the Laplace transform of that distribution,
   evaluated at the opacity normalized at V: T_lambda(t) = <exp(-k_lambda tau_V)>.  Gamma distributions give closed forms.
3. Independent dust layers multiply (birth cloud times diffuse dust); an unobscured fraction f_u is a spike at tau_V = 0.
4. The galaxy SED is the sum over stellar ages weighted by the star formation history, so it stays linear in the SFH,
   and A_V is an outcome of the geometry rather than a parameter.
5. Scattering enters through an effective opacity kappa (1 - omega)^eta, with eta = 1 for orientation-averaged light.

This package is the readable reference implementation that accompanies the paper; the production implementation for
SED inference is in the tengri code (Cooray, in preparation).
"""

__version__ = "0.1.0"
