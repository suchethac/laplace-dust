"""laplace_dust: galaxy dust attenuation as a Laplace transform of the star-dust geometry.

The formulation, for any star-dust geometry:

1. Stars of age t are seen through a distribution of V-band optical depths P(tau_V | t), and the fraction of their
   light that escapes at wavelength lambda is the Laplace transform of that distribution at the opacity normalized at
   V: T_lambda(t) = <exp(-k_lambda tau_V)>.  P can be a histogram from a simulation, particle columns, or a closed form.
2. The galaxy SED is the sum over stellar ages weighted by the star formation history, so it stays linear in the SFH,
   and A_V is an outcome of the geometry.  Scattering enters through an effective opacity with an index eta.

The Laplace dust model is the fiducial choice of P(tau_V | t), for fitting SEDs: two independent gamma layers per stellar
age, the diffuse dust and the birth clouds, each with a closed form.

This package is the readable reference implementation that accompanies the paper; the production implementation for
SED inference is in the tengri code (Cooray, in preparation).
"""

__version__ = "0.2.0"

from .families import (  # noqa: E402
    attenuation, beta, clump_spectrum, covering, dlnT_dtau, dlnT_dtheta, gamma, gamma_unobscured, histogram, laplace_numeric,
    layers, lognormal, mega_grains, mixture, poisson_clumps, screen, slab, sphere, stable, tempered_stable,
)
from .grains import (  # noqa: E402
    absorption_opacity, dust_surface_density, effective_opacity, extinction_curve, grain_table, load_wd01, mix,
    scattering_index,
)
from .grid import paper_grid  # noqa: E402
from .model import (  # noqa: E402
    FIDUCIAL, FIDUCIAL_Z1, JOINT_FIT, POSTERIOR, PRIOR_SUPPORT, RECOMMENDED_RANGES, DustParams, birth_column, column_width, columns_by_age, galaxy_attenuation,
    galaxy_sed, load_posterior, mean_column, summarize, transmission_by_age, transmission_lines,
)
from .ssp import load_ssp, load_ssp_grid, sfh_constant, sfh_delayed, sfh_weights  # noqa: E402
