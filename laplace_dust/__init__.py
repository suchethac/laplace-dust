"""laplace_dust: galaxy dust attenuation as a Laplace transform of the star-dust geometry.

The idea in five lines:

1. Stars of age t are seen through a distribution of V-band optical depths P(tau_V | t).
2. The fraction of their light that escapes at wavelength lambda is the Laplace transform of that distribution,
   evaluated at the opacity normalized at V: T_lambda(t) = <exp(-k_lambda tau_V)>.  Gamma distributions give closed forms.
3. In the Laplace dust model the diffuse columns at each age are gamma distributed, with a mean m(t) that falls with age
   and a width theta(t) that changes in one transition from the youngest to the old stars; the birth clouds are a second, independent gamma
   layer with its own mean and width.
4. The galaxy SED is the sum over stellar ages weighted by the star formation history, so it stays linear in the SFH,
   and A_V is an outcome of the geometry rather than a parameter.
5. Scattering enters through an effective opacity kappa (1 - omega)^eta; the fit gives eta = 0.50.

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
