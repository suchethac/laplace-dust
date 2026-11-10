// model.js: the equations of the laplace_dust package, line for line in JavaScript (no dependencies).
//
// Stars seen through a distribution P(tau_V) of V-band optical depths transmit the fraction
//     T(k) = <exp(-k tau_V)> = integral of P(tau_V) exp(-k tau_V) dtau_V,
// the Laplace transform of P evaluated at the opacity k = kappa_lambda / kappa_V normalized at V.
// Sources: families.py (the transforms), grains.py (the effective opacity), model.py (the fiducial model),
// ssp.py (star formation histories).  Arrays are plain JavaScript arrays; every function returns new arrays.

// ---------------------------------------------------------------- small helpers

// Apply f to every element of an array (or to a single number) and return a new array (or number).
const each = (k, f) => (Array.isArray(k) ? k.map(f) : f(k));

// Linear interpolation like numpy.interp: xp increasing, values clamped to the end points outside the table.
export function interp(x, xp, fp) {
  const n = xp.length;
  if (x <= xp[0]) return fp[0]; // below the table: the first value
  if (x >= xp[n - 1]) return fp[n - 1]; // above the table: the last value
  let lo = 0;
  let hi = n - 1;
  while (hi - lo > 1) { // bisection for the bracketing interval
    const mid = (lo + hi) >> 1;
    if (xp[mid] <= x) lo = mid;
    else hi = mid;
  }
  const t = (x - xp[lo]) / (xp[hi] - xp[lo]); // fractional position inside the interval
  return fp[lo] + t * (fp[hi] - fp[lo]);
}

// ---------------------------------------------------------------- families.py: the transforms

// Uniform screen: every star behind the same column tau0, so attenuation equals extinction.
export function screen(k, tau0) {
  return each(k, (kk) => Math.exp(-tau0 * kk)); // T = exp(-tau0 k)
}

// Covering fraction: a fraction f_u of the light sees no dust, the rest a uniform screen tau0.
export function covering(k, tau0, fU) {
  return each(screen(k, tau0), (t) => fU + (1 - fU) * t); // the unobscured light passes untouched
}

// Gamma distribution of columns with mean tauMean and clumpiness theta = Var(tau_V) / <tau_V>.
// T = (1 + theta k)^(-tauMean / theta), written with log1p so that theta -> 0 recovers the screen.
export function gamma(k, tauMean, theta) {
  return each(k, (kk) => Math.exp(-(tauMean / theta) * Math.log1p(theta * kk))); // (1 + theta k)^(-<tau>/theta)
}

// Gamma columns plus a fraction f_u of light at zero column: the diffuse dust of the fiducial model (eq:Td).
export function gammaUnobscured(k, tauMean, theta, fU) {
  return each(gamma(k, tauMean, theta), (t) => fU + (1 - fU) * t); // the spike at tau_V = 0 transmits everything
}

// The transform of any sampled distribution: columns tau_i carrying light weights w_i.
// T(k) = sum_i w_i exp(-k tau_i) / sum_i w_i.
export function laplaceNumeric(k, tau, weights) {
  const total = weights.reduce((a, b) => a + b, 0); // all the light
  return each(k, (kk) => {
    let transmitted = 0; // light escaping along all sightlines
    for (let i = 0; i < tau.length; i++) transmitted += weights[i] * Math.exp(-kk * tau[i]); // one sightline
    return transmitted / total; // the light-weighted mean transmission (eq:T)
  });
}

// Poisson-distributed clumps (Natta & Panagia 1984): on average nClumps clumps of depth tauClump per sightline.
export function poissonClumps(k, nClumps, tauClump) {
  return each(k, (kk) => Math.exp(-nClumps * (1 - Math.exp(-tauClump * kk)))); // T = exp[-N (1 - exp(-tau_c k))]
}

// Stars mixed uniformly in a dust slab of total column tau0: tau_V uniform on [0, tau0] (Hahn et al. 2021).
export function slab(k, tau0) {
  return each(k, (kk) => {
    const x = tau0 * kk; // the slab optical depth at this wavelength
    return x > 0 ? -Math.expm1(-x) / x : 1; // T = (1 - e^-x)/x, and 1 at x = 0
  });
}

// Stars mixed uniformly in a dusty sphere of radial column tau0 (Osterbrock 1989; Varosi & Dwek 1999).
export function sphere(k, tau0) {
  return each(k, (kk) => {
    const x = tau0 * kk; // the radial optical depth at this wavelength
    if (x > 0.02) return (3 * (2 * x * x - 1 + (2 * x + 1) * Math.exp(-2 * x))) / (8 * x ** 3); // the closed form
    return 1 - 0.75 * x + 0.4 * x * x - x ** 3 / 6; // its Taylor series about x = 0 (the closed form cancels there)
  });
}

// One-sided stable distribution of columns: a power-law attenuation curve, T = exp(-a k^p) with 0 < p <= 1.
export function stable(k, a, p) {
  return each(k, (kk) => Math.exp(-a * kk ** p));
}

// Tempered stable columns: the stable form with a maximum column of order 1/b, T = exp{-a[(k + b)^p - b^p]}.
export function temperedStable(k, a, b, p) {
  return each(k, (kk) => Math.exp(-a * ((kk + b) ** p - b ** p)));
}

// Independent dust layers multiply: a birth cloud and then the diffuse dust give T = T_bc T_d.
export function layers(...transmissions) {
  return transmissions[0].map((_, j) => transmissions.reduce((prod, t) => prod * t[j], 1));
}

// Nodes and weights of Gauss-Hermite quadrature for the integral of exp(-x^2) f(x) (numpy's hermgauss), by Newton's
// method on the orthonormal Hermite polynomials (Numerical Recipes, gauher).
const hermiteCache = new Map();
export function gaussHermite(n) {
  if (hermiteCache.has(n)) return hermiteCache.get(n);
  const x = new Array(n);
  const w = new Array(n);
  const m = Math.floor((n + 1) / 2);
  let z = 0;
  for (let i = 0; i < m; i++) {
    if (i === 0) z = Math.sqrt(2 * n + 1) - 1.85575 * (2 * n + 1) ** -0.16667; // initial guesses for the largest roots
    else if (i === 1) z -= (1.14 * n ** 0.426) / z;
    else if (i === 2) z = 1.86 * z - 0.86 * x[0];
    else if (i === 3) z = 1.91 * z - 0.91 * x[1];
    else z = 2 * z - x[i - 2];
    let pp = 0;
    for (let iter = 0; iter < 100; iter++) {
      let p1 = Math.PI ** -0.25;
      let p2 = 0;
      for (let j = 1; j <= n; j++) { // the recurrence for the orthonormal polynomials
        const p3 = p2;
        p2 = p1;
        p1 = z * Math.sqrt(2 / j) * p2 - Math.sqrt((j - 1) / j) * p3;
      }
      pp = Math.sqrt(2 * n) * p2; // the derivative
      const step = p1 / pp;
      z -= step;
      if (Math.abs(step) < 1e-15) break;
    }
    x[i] = z;
    x[n - 1 - i] = -z;
    w[i] = 2 / (pp * pp);
    w[n - 1 - i] = w[i];
  }
  const out = { x: x.slice().reverse(), w: w.slice().reverse() }; // increasing nodes, as numpy
  hermiteCache.set(n, out);
  return out;
}

// Lognormal columns (turbulent screens; Fischera & Dopita 2003), ln tau ~ Normal(mu, sigma), by Gauss-Hermite quadrature.
export function lognormal(k, mu, sigma, nNodes = 40) {
  const { x, w } = gaussHermite(nNodes);
  const tau = x.map((xi) => Math.exp(mu + Math.SQRT2 * sigma * xi)); // the column at each node
  return each(k, (kk) => tau.reduce((sum, t, i) => sum + Math.exp(-kk * t) * w[i], 0) / Math.sqrt(Math.PI));
}

// Attenuation in magnitudes, A = -2.5 log10 T (eq:Adef).
export function attenuation(transmission) {
  return each(transmission, (t) => -2.5 * Math.log10(t));
}

// ---------------------------------------------------------------- grains.py: the effective opacity

export const V_BAND_A = 5500.0; // every opacity is normalized to 1 here
export const COMPONENTS = ['small_carbonaceous', 'graphite', 'silicate']; // the three grain populations

// Sum the populations with the small carbonaceous grains scaled by f_C; return {ext, albedo, g} on the table grid.
export function mix(grains, fC = 1.0) {
  const scale = { small_carbonaceous: fC, graphite: 1.0, silicate: 1.0 }; // f_C = 1 is the WD01 MW abundance
  const n = grains.wavelength_um.length;
  const sum = (q) => Array.from({ length: n }, (_, i) =>
    COMPONENTS.reduce((acc, c) => acc + scale[c] * grains[c][q][i], 0)); // population-weighted sum per wavelength
  const ext = sum('ext'); // total extinction per H
  const sca = sum('sca'); // total scattering per H
  const gsca = sum('gsca'); // total g-weighted scattering
  return {
    ext,
    albedo: sca.map((s, i) => s / ext[i]), // albedo omega = scattering / extinction
    g: gsca.map((x, i) => x / Math.max(sca[i], 1e-300)), // asymmetry parameter
  };
}

// The effective opacity of eq:eta normalized to 1 at V, interpolated log-log from the table to wavelengthA [A].
export function effectiveOpacity(grains, wavelengthA, eta = 1.0, fC = 1.0) {
  const { ext, albedo } = mix(grains, fC); // the mixture for this f_C
  const logK = ext.map((e, i) => Math.log(e) + eta * Math.log1p(-albedo[i])); // log[kappa (1 - omega)^eta]
  const logLam = grains.wavelength_um.map((w) => Math.log(w * 1e4)); // the table grid in log(Angstrom)
  const kV = Math.exp(interp(Math.log(V_BAND_A), logLam, logK)); // at V
  return each(wavelengthA, (lam) => Math.exp(interp(Math.log(lam), logLam, logK)) / kV); // tau_lambda = k_eff tau_V
}

// ---------------------------------------------------------------- model.py: the fiducial model

// The diffuse layer every star sees: gamma columns plus the unobscured fraction (eq:Td).
// If p.columns = {tau, weights} is given, the diffuse layer is that sampled distribution instead (laplaceNumeric).
export function transmissionDiffuse(k, p) {
  if (p.columns) return laplaceNumeric(k, p.columns.tau, p.columns.weights); // a custom distribution of columns
  return gammaUnobscured(k, p.tau_d, p.theta_d, p.f_u);
}

// The birth clouds that stars younger than t_bc also see (eq:Tbc).
export function transmissionBirthcloud(k, p) {
  return gamma(k, p.tau_bc, p.theta_bc);
}

// Nebular lines form around the youngest stars, so they see both layers.
export function transmissionLines(k, p) {
  const td = transmissionDiffuse(k, p);
  const tbc = transmissionBirthcloud(k, p);
  return each(td, (t, i) => t * (Array.isArray(tbc) ? tbc[i] : tbc)); // the layers multiply
}

// T(t) for every age, shape [n_age][n_wavelength]: T_d T_bc below t_bc, T_d above.
export function transmissionByAge(k, ageYr, p) {
  const lines = transmissionLines(k, p); // young stars: both layers
  const diffuse = transmissionDiffuse(k, p); // older stars: the diffuse dust only
  return ageYr.map((age) => (age < p.t_bc ? lines : diffuse)); // which ages are still inside their clouds
}

// The general age dependence: T(t) = T_d { f_esc(t) + [1 - f_esc(t)] T_bc }, with f_esc(t) the fraction of the light of
// age t that has left its birth clouds.  mode 'none': f_esc = 1; 'step': 0 below t_bc, 1 above; 'smooth': 1 - exp(-t/t_esc).
export function escapeFraction(age, mode, tBcYr, tEscYr) {
  if (mode === 'none') return 1;
  if (mode === 'step') return age < tBcYr ? 0 : 1;
  return -Math.expm1(-age / tEscYr); // 1 - exp(-t / t_esc)
}

// T(t) for every age, shape [n_age][n_wavelength], from the two layers' transmissions and f_esc(t).
export function transmissionWithEscape(td, tbc, ageYr, fesc) {
  return ageYr.map((age) => {
    const f = fesc(age); // the share of this age's light outside its clouds
    return td.map((t, j) => t * (f + (1 - f) * tbc[j]));
  });
}

// The galaxy attenuation curve from the transmission of every age (eq:Agal), A = -2.5 log10(L_obs / L_int).
export function attenuationOfAges(T, L, weights) {
  return T[0].map((_, j) => {
    let intrinsic = 0;
    let observed = 0;
    for (let a = 0; a < T.length; a++) {
      if (weights[a] === 0) continue; // no stars formed in this bin
      const light = weights[a] * L[a][j];
      intrinsic += light;
      observed += light * T[a][j];
    }
    return -2.5 * Math.log10(observed / intrinsic);
  });
}

// The galaxy attenuation curve A_lambda in magnitudes (eq:Agal).
// L has shape [n_age][n_wavelength] and weights [n_age] is the mass formed in each age bin.
export function galaxyAttenuation(k, ageYr, L, weights, p) {
  const T = transmissionByAge(k, ageYr, p); // transmission of each age
  return k.map((_, j) => {
    let intrinsic = 0; // the SED without dust
    let observed = 0; // each age dimmed by its transmission
    for (let a = 0; a < ageYr.length; a++) {
      if (weights[a] === 0) continue; // no stars formed in this bin
      const light = weights[a] * L[a][j]; // light of this age at this wavelength
      intrinsic += light;
      observed += light * T[a][j];
    }
    return -2.5 * Math.log10(observed / intrinsic); // A = -2.5 log10(L_obs / L_int)
  });
}

// Evaluate the galaxy attenuation curve on the paper grid and summarize it.
// grid = {index, n_curve}, ssp = {age_yr, L_lambda}; returns {A, A_V, S, curve, ebvRatio, ebvNeb, ebvStar}.
export function summarize(k, grid, ssp, weights, p) {
  const A = galaxyAttenuation(k, ssp.age_yr, ssp.L_lambda, weights, p);
  const i = grid.index; // positions of the landmark wavelengths
  const aLines = attenuation(transmissionLines(k, p)); // the lines see both layers
  const balmerMag = aLines[i.Hbeta] - aLines[i.Halpha]; // the Balmer decrement in magnitudes
  const tauVGas = balmerMag / (k[i.Hbeta] - k[i.Halpha]); // divided by the opacity difference: tau_V of the gas
  const ebvNeb = tauVGas * (k[i.B] - k[i.V]); // times k_B - k_V: E(B-V) of the gas
  const ebvStar = A[i.B] - A[i.V]; // the stellar color excess
  const aV = A[i.V];
  return {
    A,
    A_V: aV, // attenuation at V, an outcome of the geometry and the SFH
    S: A[i['1500']] / aV, // the UV-to-optical slope A_1500 / A_V
    curve: A.slice(0, grid.n_curve).map((a) => a / aV), // A_lambda / A_V on the attenuation-curve grid
    ebvRatio: ebvNeb / ebvStar, // nebular over stellar color excess
    ebvNeb,
    ebvStar,
  };
}

// ---------------------------------------------------------------- ssp.py: star formation histories

// The width dt of the bin around each tabulated age: edges at the geometric midpoints, from 0 to 1.1 x the last age.
export function ageBinWidths(ageYr) {
  const n = ageYr.length;
  const edges = [0]; // the first bin starts at age zero
  for (let a = 1; a < n; a++) edges.push(Math.sqrt(ageYr[a] * ageYr[a - 1])); // geometric midpoints
  edges.push(1.1 * ageYr[n - 1]); // the last bin ends a little beyond the last age
  return ageYr.map((_, a) => edges[a + 1] - edges[a]); // the width of each bin
}

// A constant star formation rate of 1 Msun/yr over the last durationYr years.
export function sfhConstant(ageYr, durationYr) {
  return ageYr.map((age) => (age < durationYr ? 1 : 0)); // 1 inside the episode, 0 before it
}

// A delayed exponential, psi proportional to t exp(-t/tau) with t the time since the galaxy formed.
export function sfhDelayed(ageYr, ageGalYr, tauYr) {
  return ageYr.map((age) => {
    const since = ageGalYr - age; // time from formation to when the stars formed
    return since > 0 ? since * Math.exp(-since / tauYr) : 0; // zero before formation
  });
}

// The mass formed in each age bin, w_t = psi(t) dt: the weights of the sum over SSPs.
export function sfhWeights(ageYr, psi) {
  const dt = ageBinWidths(ageYr);
  return psi.map((rate, a) => rate * dt[a]); // rate times bin width
}

// ---------------------------------------------------------------- references used by the page

// Calzetti et al. (2000) starburst attenuation curve k(lambda) with R_V = 4.05, normalized to 1 at 5500 A.
export function calzetti2000(wavelengthA) {
  const R_V = 4.05; // total-to-selective ratio of the published law
  const kRaw = (lamA) => {
    const x = lamA / 1e4; // wavelength in micron
    if (x < 0.63) return 2.659 * (-2.156 + 1.509 / x - 0.198 / x ** 2 + 0.011 / x ** 3) + R_V; // 0.12 to 0.63 um
    return 2.659 * (-1.857 + 1.04 / x) + R_V; // 0.63 to 2.2 um
  };
  const kV = kRaw(V_BAND_A); // its value at V
  return each(wavelengthA, (lam) => kRaw(lam) / kV); // A_lambda / A_V
}

// Read y(1/lambda) at a wavelength lamA [A] by linear interpolation in 1/lambda; inv [1/um] increases.
export function atWavelength(lamA, inv, y) {
  return interp(1e4 / lamA, inv, y);
}

// The 2175 A bump as an excess in magnitudes: A at 2175 A minus a straight line (in 1/lambda) between 1900 and 2500 A.
export function bumpExcess(inv, A) {
  const [x1, x2, xb] = [1e4 / 2500, 1e4 / 1900, 1e4 / 2175]; // the two anchors and the bump center [1/um]
  const a1 = atWavelength(2500, inv, A);
  const a2 = atWavelength(1900, inv, A);
  const line = a1 + ((a2 - a1) * (xb - x1)) / (x2 - x1); // the straight line at the bump center
  return atWavelength(2175, inv, A) - line; // what the small carbonaceous grains add
}

// The readout of the fiducial model on a 1/lambda grid: A_V, S, the bump, the E(B-V) ratio and the light from young
// stars, read at the exact landmark wavelengths.  kLand holds the effective opacity at V, B, Hbeta and Halpha.
// opts.linesT(k) is what the nebular lines see and opts.inCloud(age) the fraction of light of an age still inside its
// birth clouds; both default to the fiducial model (T_d T_bc, and a step at t_bc).
export function readouts(inv, A, kLand, p, ageYr, L, weights, opts = {}) {
  const linesT = opts.linesT || ((kk) => transmissionLines(kk, p));
  const inCloud = opts.inCloud || ((age) => (age < p.t_bc ? 1 : 0));
  const at = (lamA, y = A) => atWavelength(lamA, inv, y);
  const [aHb, aHa] = attenuation(linesT([kLand.Hbeta, kLand.Halpha])); // the gas sees both layers
  const tauGas = (aHb - aHa) / (kLand.Hbeta - kLand.Halpha); // V-band optical depth of the gas, from the Balmer decrement
  const ebvNeb = tauGas * (kLand.B - kLand.V); // its color excess
  const ebvStar = at(4400) - at(5500); // the stellar color excess
  const young = inv.map((_, j) => { // fraction of the intrinsic light from stars younger than t_bc
    let y = 0;
    let all = 0;
    ageYr.forEach((age, a) => {
      const light = weights[a] * L[a][j];
      all += light;
      y += light * inCloud(age);
    });
    return y / all;
  });
  return {
    A_V: at(5500), S: at(1500) / at(5500), ebvRatio: ebvNeb / ebvStar, bump: bumpExcess(inv, A),
    young1500: at(1500, young), youngV: at(5500, young),
  };
}

// ---------------------------------------------------------------- toy_galaxy.py: the synthetic galaxy of the paper's Figures 1 and 2

// SSP light at the synthetic galaxy's age bins: each wavelength interpolated in log age (ssp_luminosity).
export function sspAtLogAges(logAges, ageYr, L) {
  const logTable = ageYr.map(Math.log10); // tabulated log ages
  return logAges.map((la) => L[0].map((_, j) => interp(la, logTable, L.map((row) => row[j])))); // [age][lambda]
}

// T_lambda(t) = T(k_lambda, t): the transform of each age bin read at the opacity of each wavelength.
export function transmissionFromTransform(kLam, kgrid, Tk) {
  return Tk.map((row) => kLam.map((k) => interp(k, kgrid, row))); // linear in k, clamped at the ends of kgrid
}

// The galaxy attenuation curve, A = -2.5 log10[sum_t W T / sum_t W] with W the light of each age bin (eq:Agal).
export function attenuationFromBins(T, W) {
  return T[0].map((_, j) => {
    let observed = 0;
    let intrinsic = 0;
    for (let b = 0; b < T.length; b++) {
      intrinsic += W[b][j];
      observed += W[b][j] * T[b][j];
    }
    return -2.5 * Math.log10(observed / intrinsic);
  });
}
