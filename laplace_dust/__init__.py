"""laplace_dust: galaxy dust attenuation as a Laplace transform of the star-dust geometry.

The model in three lines:

1. Stars of age t are seen through a distribution of V-band optical depths P(tau_V | t), and the fraction of their
   light that escapes at wavelength lambda is the Laplace transform of that distribution at the opacity normalized at
   V: T_lambda(t) = <exp(-k_lambda tau_V)>.
2. Two independent gamma layers per stellar age: the diffuse dust has a mean m(t) and a width theta(t), and the birth
   clouds have a mean and a constant width.  Each layer has a closed form.
3. The galaxy SED is the sum over stellar ages weighted by the star formation history, so it stays linear in the SFH,
   and A_V is an outcome of the geometry.  Scattering enters through an effective opacity with an index eta, and small
   carbonaceous grains through f_C.

This package is the readable reference implementation that accompanies the paper; the production implementation for
SED inference is in the tengri code (Cooray, in preparation).
"""

__version__ = "0.1.0"

from .families import (  # noqa: E402
    attenuation, covering, dlnT_dtau, dlnT_dtheta, gamma, gamma_unobscured, laplace_numeric, layers, lognormal,
    mixture, poisson_clumps, screen, slab, sphere, stable, tempered_stable,
)
from .grains import effective_opacity, extinction_curve, load_wd01, mix  # noqa: E402
from .grid import paper_grid  # noqa: E402
from .model import (  # noqa: E402
    FIDUCIAL, FIDUCIAL_Z1, POSTERIOR, PRIOR_SUPPORT, DustParams, birth_column, column_width, galaxy_attenuation, load_posterior,
    mean_column, summarize, transmission_by_age, transmission_lines,
)
from .ssp import load_ssp, load_ssp_grid, sfh_constant, sfh_delayed, sfh_weights  # noqa: E402
