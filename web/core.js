// core.js: the physics of the page, with no DOM: the equations of laplace_dust ported line for line (model),
// the numerical inversion of transforms (invert), the bursty SFH (stochastic), the star formation histories
// (sfh) and the column families of a dust layer (layers).  Imported by the page and by test_model.mjs.

// ==== model: the equations of the laplace_dust package, line for line in JavaScript (no dependencies).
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

// ==== invert: the density of columns P(tau) from its Laplace transform T(k), by the fixed Talbot method (Abate & Valko
// 2004), for the families whose density has no closed form (stable with p other than 1/2, tempered stable).
//     P(tau) ~ (r/M) [ T(r) e^{r tau} / 2 + sum_{j=1}^{M-1} Re( e^{tau s_j} T(s_j) (1 + i sigma_j) ) ],
//     r = 2M / (5 tau),  s_j = r theta_j (cot theta_j + i),  theta_j = j pi / M,
//     sigma_j = theta_j + (theta_j cot theta_j - 1) cot theta_j.
// T is given as a function of a complex opacity {re, im} returning {re, im}.

export const M_TALBOT = 18; // enough nodes for double precision with this contour

// Small complex helpers.
export const cx = {
  add: (a, b) => ({ re: a.re + b.re, im: a.im + b.im }),
  mul: (a, b) => ({ re: a.re * b.re - a.im * b.im, im: a.re * b.im + a.im * b.re }),
  exp: (a) => { const e = Math.exp(a.re); return { re: e * Math.cos(a.im), im: e * Math.sin(a.im) }; },
  pow: (a, p) => { // principal power: |a|^p e^{i p arg a}
    const r = Math.hypot(a.re, a.im);
    if (r === 0) return { re: 0, im: 0 };
    const t = Math.atan2(a.im, a.re);
    return { re: r ** p * Math.cos(p * t), im: r ** p * Math.sin(p * t) };
  },
  scale: (a, s) => ({ re: a.re * s, im: a.im * s }),
};

// The density at one column tau > 0.
export function talbotDensity(Tc, tau, M = M_TALBOT) {
  const r = (2 * M) / (5 * tau);
  let sum = 0.5 * Tc({ re: r, im: 0 }).re * Math.exp(r * tau);
  for (let j = 1; j < M; j++) {
    const th = (j * Math.PI) / M;
    const cot = Math.cos(th) / Math.sin(th);
    const s = { re: r * th * cot, im: r * th }; // a point on the Talbot contour
    const sigma = th + (th * cot - 1) * cot;
    const term = cx.mul(cx.mul(cx.exp(cx.scale(s, tau)), Tc(s)), { re: 1, im: sigma });
    sum += term.re;
  }
  return (r / M) * sum;
}

// The Chernoff bound on the mass below tau, P(tau_V < tau) <= min_k e^{k tau} T(k): where it is negligible the density
// is set to zero (there the contour samples T far into the left half-plane and the inversion overflows).
function massBelow(Treal, tau) {
  let best = 1;
  for (let c = 1; c <= 400; c *= 1.5) best = Math.min(best, Math.exp(c) * Treal(c / tau));
  return best;
}

// The density on a grid of columns, and whether it can be trusted: finite and not clearly negative.
// Tc is T at a complex opacity, Treal at a real one.
export function numericalDensity(Tc, Treal, x) {
  const y = x.map((t) => (!(t > 0) ? NaN : massBelow(Treal, t) < 1e-8 ? 0 : talbotDensity(Tc, t)));
  const finite = y.filter(Number.isFinite);
  const peak = Math.max(...finite.map(Math.abs));
  const ok = finite.length > 0.9 * (x.length - 1) && finite.every((v) => v > -1e-3 * peak);
  return { y: y.map((v) => (Number.isFinite(v) ? Math.max(v, 0) : NaN)), ok };
}

// ==== stochastic: bursty star formation histories, ported from the paper's analysis script test29_stochastic.py.
//
// The log SFR is offset from a smooth base by a Gaussian process with the broken power-law power spectrum of
// Caplar & Tacchella (2019), PSD(f) = 1 / (1 + (tau_break f)^2) (alpha = 2: a damped random walk), drawn in Fourier
// space with random complex amplitudes, transformed to time, and rescaled to the requested scatter sigma [dex].
// The paper draws 1 Myr steps over the last 4 Gyr; here the window is 4096 steps of 1 Myr so that a radix-2 FFT applies.
// Beyond the window the SFR is the smooth base.  The same seed always gives the same history.

export const STEP_MYR = 1; // time step of the stochastic window
export const N_STEPS = 4096; // number of steps: the window covers the last 4.096 Gyr
export const WINDOW_YR = N_STEPS * STEP_MYR * 1e6;

// mulberry32: a small seeded generator of uniform numbers in [0, 1).
export function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Standard normal numbers by the Box-Muller transform.
export function gaussian(uniform) {
  return () => {
    const u = 1 - uniform(); // in (0, 1], so the logarithm is finite
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * uniform());
  };
}

// In-place iterative radix-2 FFT of (re, im) arrays of length 2^m; inverse = true for the inverse (unnormalized).
function fft(re, im, inverse) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) { // bit-reversal permutation
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  for (let len = 2; len <= n; len <<= 1) { // butterflies of growing length
    const ang = ((inverse ? 2 : -2) * Math.PI) / len;
    const wr = Math.cos(ang);
    const wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1;
      let ci = 0;
      for (let j = 0; j < len / 2; j++) {
        const ar = re[i + j + len / 2] * cr - im[i + j + len / 2] * ci;
        const ai = re[i + j + len / 2] * ci + im[i + j + len / 2] * cr;
        re[i + j + len / 2] = re[i + j] - ar;
        im[i + j + len / 2] = im[i + j] - ai;
        re[i + j] += ar;
        im[i + j] += ai;
        [cr, ci] = [cr * wr - ci * wi, cr * wi + ci * wr];
      }
    }
  }
}

// The log10 SFR offset on the window, with unit standard deviation (multiply by sigma): test29's offset().
// Index i is the step at lookback time (i + 0.5) Myr.
export function unitOffset(seed, tauBreakMyr) {
  const n = N_STEPS;
  const normal = gaussian(mulberry32(seed));
  const re = new Float64Array(n);
  const im = new Float64Array(n);
  for (let j = 1; j <= n / 2; j++) { // positive frequencies f_j = j / (n dt) [1/Myr]; the mean (j = 0) carries no power
    const f = j / (n * STEP_MYR);
    const amp = Math.sqrt(1 / (1 + (tauBreakMyr * f) ** 2)); // sqrt of the damped-random-walk power spectrum
    re[j] = amp * normal(); // random complex amplitude
    im[j] = j === n / 2 ? 0 : amp * normal(); // the Nyquist term is real
    if (j < n / 2) { re[n - j] = re[j]; im[n - j] = -im[j]; } // Hermitian symmetry: a real signal
  }
  fft(re, im, true); // back to time
  let mean = 0;
  for (let i = 0; i < n; i++) mean += re[i] / n;
  let variance = 0;
  for (let i = 0; i < n; i++) variance += (re[i] - mean) ** 2 / n;
  const sd = Math.sqrt(variance);
  return Array.from(re, (x) => x / sd); // x / x.std(), as in the paper
}

// ==== sfh: the star formation histories of the page, as SSP weights (fiducial tab), as weights of the synthetic
// galaxy's log-age bins (Synthetic galaxy tab), and as the line drawn in the SFH panels.
// An SFH is {choice, duration, dtau, dage, etau, falling, burst_age, seed, sigma, tbreak}; each choice reads its own
// parameters (times in Myr or Gyr as their names say in SFH_PARAMS).  t is always lookback time.

export const CHOICES = [ // value, label
  ['constant', 'constant SFR'],
  ['delayed', 'delayed, t′ exp(−t′/τ), t′ since formation'],
  ['exp', 'exponential, exp(−t/τ) in lookback time t'],
  ['burst', 'single burst (one age)'],
  ['bursty', 'bursty (stochastic)'],
];

// The parameters of each choice: the slider description of controls.js plus the choice it belongs to.
export const SFH_PARAMS = {
  duration: { choice: 'constant', sym: 'duration', plain: 'since star formation began', min: 1, max: 13000, log: true,
    unit: 'Myr', def: 1000, hint: 'Longer: star formation began earlier, so older stars add their light.' },
  dtau: { choice: 'delayed', sym: '<i>τ</i>', plain: 'delay timescale', min: 0.1, max: 10, log: true, unit: 'Gyr', def: 1,
    hint: 'Longer: the SFR peaks later after formation and falls more slowly.' },
  dage: { choice: 'delayed', sym: 'age', plain: 'time since formation', min: 0.1, max: 13, log: true, unit: 'Gyr', def: 5,
    hint: 'Older: the galaxy began forming stars earlier.' },
  etau: { choice: 'exp', sym: '<i>τ</i>', plain: 'e-folding time', min: 0.3, max: 20, log: true, unit: 'Gyr', def: 6,
    hint: 'Longer: a flatter history; shorter: most stars formed at one end.' },
  burst_age: { choice: 'burst', sym: 'age', plain: 'of the burst', min: 0.001, max: 13, log: true, unit: 'Gyr', def: 5,
    hint: 'Older: the single stellar population is older and redder.' },
  sigma: { choice: 'bursty', sym: '<i>σ</i>', plain: 'scatter of log SFR [dex]', min: 0, max: 1, step: 0.01, def: 0.35,
    hint: 'Larger: bigger swings of the SFR around its base.' },
  tbreak: { choice: 'bursty', sym: '<i>τ</i><sub>break</sub>', plain: 'break timescale', min: 10, max: 3000, log: true,
    unit: 'Myr', def: 300, hint: 'Longer: the SFR swings more slowly, over longer stretches of time.' },
};
// The full default SFH for a given choice; falling = the exponential declines toward today (exp(+t/tau)).
export const defaultSfh = (choice) => ({
  choice, ...Object.fromEntries(Object.entries(SFH_PARAMS).map(([k, p]) => [k, p.def])), falling: false, seed: 1,
});

const BASE_YR = 1e10; // the bursty SFH scatters around a constant SFR over the last 10 Gyr
const EXP_AGE_YR = 1e10; // the exponential SFH starts 10 Gyr ago, like the synthetic galaxy's oldest bin
export const T_MAX_YR = 1.3e10; // the SFH panel runs to 13 Gyr

// The SFH as URL parameters: only what differs from the default with the tab's default choice.
export function sfhToUrl(s, defaultChoice) {
  const d = defaultSfh(defaultChoice);
  const out = {};
  if (s.choice !== d.choice) out.sfh = s.choice;
  for (const k of Object.keys(SFH_PARAMS)) if (Math.abs(s[k] - d[k]) > 1e-9 * Math.abs(d[k] || 1)) out[k] = Number(s[k].toPrecision(4));
  if (s.falling) out.falling = 1;
  if (s.seed !== d.seed) out.seed = s.seed;
  return out;
}

// The SFH from URL parameters; unknown or out-of-range values fall back to the defaults.
export function sfhFromUrl(q, defaultChoice) {
  const s = defaultSfh(CHOICES.some(([v]) => v === q.sfh) ? q.sfh : defaultChoice);
  for (const [k, p] of Object.entries(SFH_PARAMS)) {
    const v = Number(q[k]);
    if (q[k] !== undefined && Number.isFinite(v) && v >= p.min && v <= p.max) s[k] = v;
  }
  s.falling = q.falling === '1';
  const seed = Number(q.seed);
  if (Number.isInteger(seed) && seed >= 0 && seed <= 999999) s.seed = seed;
  return s;
}

const offsets = new Map(); // unit offsets by seed and break timescale: drawing them is the only costly step

function unit(s) {
  const key = `${s.seed}|${s.tbreak}`;
  if (!offsets.has(key)) offsets.set(key, unitOffset(s.seed, s.tbreak));
  return offsets.get(key);
}

// psi(t) at lookback time t [yr] in Msun/yr up to a constant, for every choice except the single burst.
export function sfrFunction(s) {
  const c = s.choice;
  if (c === 'constant') { const d = s.duration * 1e6; return (t) => (t < d ? 1 : 0); } // constant SFR
  if (c === 'delayed') return (t) => sfhDelayed([t], s.dage * 1e9, s.dtau * 1e9)[0]; // t' exp(-t'/tau), t' since formation
  if (c === 'exp') { // exp(-t/tau) rises toward today (the synthetic galaxy's); `falling` turns it around
    const sign = s.falling ? 1 : -1;
    return (t) => (t < EXP_AGE_YR ? Math.exp((sign * t) / (s.etau * 1e9)) : 0);
  }
  if (c === 'bursty') {
    const u = unit(s);
    return (t) => { // the base times 10^(sigma x offset) inside the window, the base alone beyond it
      if (t >= BASE_YR) return 0;
      if (t >= WINDOW_YR) return 1;
      return 10 ** (s.sigma * u[Math.min(Math.floor(t / (STEP_MYR * 1e6)), u.length - 1)]);
    };
  }
  return null; // the single burst has no rate
}

// The index of the value nearest the target (in log).
function nearest(values, target) {
  return values.reduce((best, v, i) => (Math.abs(Math.log(v / target)) < Math.abs(Math.log(values[best] / target)) ? i : best), 0);
}

// Mass formed in each SSP age bin (fiducial tab), as ssp.py's sfh_weights, and for the bursty SFH as test29 does it:
// the 1 Myr steps of the window are summed into the bins they fall in, and the base fills the bins beyond the window.
export function sspWeights(ageYr, s) {
  if (s.choice === 'burst') { const i = nearest(ageYr, s.burst_age * 1e9); return ageYr.map((_, j) => (j === i ? 1 : 0)); }
  if (s.choice === 'constant') return sfhWeights(ageYr, sfhConstant(ageYr, s.duration * 1e6));
  if (s.choice === 'delayed') return sfhWeights(ageYr, sfhDelayed(ageYr, s.dage * 1e9, s.dtau * 1e9));
  const psi = sfrFunction(s);
  if (s.choice !== 'bursty') return sfhWeights(ageYr, ageYr.map(psi));
  const n = ageYr.length;
  const edges = [0, ...ageYr.slice(1).map((a, i) => Math.sqrt(a * ageYr[i])), 1.1 * ageYr[n - 1]]; // as age_bin_widths
  const w = new Array(n).fill(0);
  let bin = 0;
  const steps = WINDOW_YR / (STEP_MYR * 1e6);
  for (let i = 0; i < steps; i++) { // the stochastic window, one step at a time
    const t = (i + 0.5) * STEP_MYR * 1e6; // lookback time of the step
    while (edges[bin + 1] <= t) bin += 1; // the SSP bin it falls in
    w[bin] += psi(t) * STEP_MYR * 1e6; // mass formed in the step
  }
  for (let j = 0; j < n; j++) { // beyond the window: the smooth base (also for the part of the bin straddling its edge)
    const from = Math.max(edges[j], WINDOW_YR);
    const to = Math.min(edges[j + 1], BASE_YR);
    if (to > from) w[j] += to - from; // base SFR 1 Msun/yr times the time
  }
  return w;
}

// Mass formed per dex of age in each log-age bin of the synthetic galaxy: psi(t_c) t_c, as its mass_per_dex.
export function binWeights(logAgeCenters, s) {
  const ages = logAgeCenters.map((la) => 10 ** la);
  if (s.choice === 'burst') { const i = nearest(ages, s.burst_age * 1e9); return ages.map((_, j) => (j === i ? 1 : 0)); }
  const psi = sfrFunction(s);
  return ages.map((t) => psi(t) * t);
}

// The SFH panel: log10 of psi / its mean over the time since star formation began, on a log time axis.
export function sfhCurve(s) {
  if (s.choice === 'burst') return { burst: Math.log10(s.burst_age * 1e9) };
  const psi = sfrFunction(s);
  const n = 2400;
  const logT = Array.from({ length: n }, (_, i) => 6 + (i / (n - 1)) * Math.log10(T_MAX_YR / 1e6)); // 1 Myr to 13 Gyr
  let mass = 0;
  let start = 0; // how long ago star formation began
  for (let t = 0.5e6; t < T_MAX_YR; t += 1e6) { // 1 Myr steps
    const rate = psi(t);
    mass += rate * 1e6;
    if (rate > 0) start = t + 0.5e6;
  }
  const mean = mass / start; // the mean SFR since star formation began
  return { logT, mean, psi, y: logT.map((lt) => Math.log10(psi(10 ** lt) / mean)) }; // -Infinity where nothing forms: a gap
}

// ==== layers: a dust layer is any column distribution of the paper's table of sightline distributions (families.py),
// optionally times a second sub-layer, with an unobscured fraction f_u on top:
//     T(k) = f_u + (1 - f_u) T_family(k) [T_sub(k)].
// The Parametric model tab has two layers (diffuse dust, birth clouds) and an age dependence f_esc(t):
//     T(t) = T_d(k) { f_esc(t) + [1 - f_esc(t)] T_bc(k) }   (independent layers multiply).
// Here: the families and their parameters, their means and variances, their densities for panel (b), the mean column
// carried over when the family changes, and the presets.

export const FAMILIES = { // value: label, parameters, f_u set on selection (null: keep)
  screen: { label: 'uniform screen', params: ['tau0'], fu: 0 },
  covering: { label: 'covering fraction (screen + f_u)', params: ['tau0'], fu: 0.2 },
  gamma: { label: 'gamma (clumpy)', params: ['mean', 'theta'], fu: 0 },
  gamma_u: { label: 'gamma plus unobscured', params: ['mean', 'theta'], fu: 0.13 },
  lognormal: { label: 'lognormal (turbulent)', params: ['mean', 'sigma'], fu: null },
  poisson: { label: 'Poisson clumps', params: ['N', 'tauc'], fu: null },
  slab: { label: 'stars mixed in a slab', params: ['tau0'], fu: null },
  sphere: { label: 'stars mixed in a sphere', params: ['tau0'], fu: null },
  stable: { label: 'one-sided stable (power law)', params: ['a', 'p'], fu: null },
  tempered: { label: 'tempered stable', params: ['a', 'b', 'p'], fu: null },
  two: { label: 'two columns', params: ['tau1', 'tau2', 'frac'], fu: null },
};

// Slider descriptions of the family parameters (controls.js).
export const PARAM_SPEC = {
  tau0: { sym: '<i>τ</i><sub>0</sub>', plain: 'column (slab: total; sphere: radial)', min: 0.01, max: 6, step: 0.01,
    hint: 'Higher: more dust along every sightline.' },
  mean: { sym: '⟨<i>τ</i><sub>V</sub>⟩', plain: 'mean column', min: 0.01, max: 5, step: 0.01,
    hint: 'Higher: more dust on average along the sightlines.' },
  theta: { sym: '<i>θ</i>', plain: 'clumpiness (variance / mean)', min: 0.01, max: 10, log: true,
    hint: 'Higher: the columns spread out, with more thin and more thick sightlines at the same mean.' },
  N: { sym: '<i>N</i>', plain: 'mean number of clumps', min: 0.1, max: 30, log: true,
    hint: 'Higher: more clumps per sightline, so fewer sightlines miss them all.' },
  tauc: { sym: '<i>τ</i><sub>c</sub>', plain: 'clump depth', min: 0.01, max: 5, log: true, hint: 'Higher: each clump is more opaque.' },
  sigma: { sym: '<i>σ</i><sub>ln</sub>', plain: 'width of ln τ', min: 0.05, max: 2.5, step: 0.01,
    hint: 'Higher: a broader turbulent spread of columns at the same mean.' },
  a: { sym: '<i>a</i>', plain: 'scale', min: 0.01, max: 5, log: true, hint: 'Higher: more attenuation at every opacity.' },
  b: { sym: '<i>b</i>', plain: 'tempering (1 / largest columns)', min: 0.01, max: 5, log: true,
    hint: 'Higher: the largest columns are cut off sooner, so the distribution is narrower.' },
  p: { sym: '<i>p</i>', plain: 'index, A ∝ κ̂^p', min: 0.05, max: 1, step: 0.01,
    hint: 'Lower: a heavier tail of thick columns and a grayer attenuation curve (p = 1 is a screen).' },
  tau1: { sym: '<i>τ</i><sub>1</sub>', plain: 'first column', min: 0, max: 6, step: 0.01, hint: 'The thinner of the two columns.' },
  tau2: { sym: '<i>τ</i><sub>2</sub>', plain: 'second column', min: 0, max: 10, step: 0.01, hint: 'The thicker of the two columns.' },
  frac: { sym: '<i>w</i><sub>1</sub>', plain: 'light behind the first', min: 0, max: 1, step: 0.01,
    hint: 'Higher: more of the light sits behind the first column.' },
  f_u: { sym: '<i>f</i><sub>u</sub>', plain: 'unobscured fraction', min: 0, max: 1, step: 0.01,
    hint: 'Higher: more light leaves with no dust of this layer in front of it.' },
};

const BASE = { tau0: 0.85, mean: 0.85, theta: 0.1, N: 3, tauc: 0.5, sigma: 1, a: 0.8, b: 1, p: 0.7, tau1: 0.1, tau2: 3, frac: 0.5 };
export const SUB_DEFAULT = { family: 'screen', ...BASE, tau0: 0.3 }; // a second sub-layer, when one is added
export const LAYER_DEFAULTS = { // the fiducial model (f_u of the clouds is the optional extension)
  d: { family: 'gamma_u', f_u: 0.13, ...BASE, sub: null },
  bc: { family: 'gamma', f_u: 0, ...BASE, tau0: 0.7, mean: 2.05, theta: 0.31, sub: null },
};
export const AGE_DEFAULTS = { mode: 'step', t_bc: 1e7, t_esc: 10 }; // t_bc in yr, t_esc in Myr

// The transmission of a family alone at real opacities k (closed forms of families.py).
export function familyT(k, L) {
  switch (L.family) {
    case 'screen': case 'covering': return screen(k, L.tau0);
    case 'gamma': case 'gamma_u': return gamma(k, L.mean, L.theta);
    case 'poisson': return poissonClumps(k, L.N, L.tauc);
    case 'slab': return slab(k, L.tau0);
    case 'sphere': return sphere(k, L.tau0);
    case 'lognormal': return lognormal(k, Math.log(L.mean) - (L.sigma * L.sigma) / 2, L.sigma); // mu from the mean
    case 'stable': return stable(k, L.a, L.p);
    case 'tempered': return temperedStable(k, L.a, L.b, L.p);
    case 'two': return laplaceNumeric(k, [L.tau1, L.tau2], [L.frac, 1 - L.frac]);
    default: return k.map(() => 1); // none
  }
}

// The same at a complex opacity s, for the numerical densities (stable and tempered stable only).
function familyTc(L) {
  if (L.family === 'stable') return (s) => cx.exp(cx.scale(cx.pow(s, L.p), -L.a)); // exp(-a s^p)
  return (s) => cx.exp(cx.scale(cx.add(cx.pow({ re: s.re + L.b, im: s.im }, L.p), { re: -(L.b ** L.p), im: 0 }), -L.a));
}

// The layer: T = f_u + (1 - f_u) T_family T_sub; a missing layer ('none') transmits everything.
export function layerT(k, L) {
  if (!L || L.family === 'none') return k.map(() => 1);
  const t = familyT(k, L);
  const sub = L.sub ? familyT(k, L.sub) : null; // independent sub-layers multiply
  return t.map((v, j) => L.f_u + (1 - L.f_u) * v * (sub ? sub[j] : 1));
}

// Mean and variance of a family's columns (Infinity where they diverge).
function familyStats(L) {
  const s2 = L.sigma * L.sigma;
  switch (L.family) {
    case 'screen': case 'covering': return [L.tau0, 0];
    case 'gamma': case 'gamma_u': return [L.mean, L.theta * L.mean];
    case 'poisson': return [L.N * L.tauc, L.N * L.tauc ** 2];
    case 'slab': return [L.tau0 / 2, L.tau0 ** 2 / 12]; // uniform on [0, tau0]
    case 'sphere': return [0.75 * L.tau0, 0.2375 * L.tau0 ** 2]; // from the series 1 - 0.75 x + 0.4 x^2 of T
    case 'lognormal': return [L.mean, L.mean ** 2 * (Math.exp(s2) - 1)];
    case 'stable': return L.p >= 1 ? [L.a, 0] : [Infinity, Infinity]; // p < 1: no finite moments
    case 'tempered': return [L.a * L.p * L.b ** (L.p - 1), L.a * L.p * (1 - L.p) * L.b ** (L.p - 2)]; // the cumulants
    case 'two': {
      const mean = L.frac * L.tau1 + (1 - L.frac) * L.tau2;
      return [mean, L.frac * L.tau1 ** 2 + (1 - L.frac) * L.tau2 ** 2 - mean * mean];
    }
    default: return [0, 0];
  }
}

// Mean column and variance-to-mean ratio of the whole layer (sub-layers add; the unobscured fraction mixes).
export function layerMoments(L) {
  if (!L || L.family === 'none') return { mean: 0, vmr: 0 };
  let [mean, variance] = familyStats(L);
  if (L.sub) { const [m2, v2] = familyStats(L.sub); mean += m2; variance += v2; }
  if (!Number.isFinite(mean)) return { mean: Infinity, vmr: Infinity };
  const e2 = variance + mean * mean; // second moment of the obscured part
  const total = (1 - L.f_u) * mean;
  const v = (1 - L.f_u) * e2 - total * total;
  return { mean: total, vmr: total > 0 ? v / total : 0 };
}

// The family's mean column, and parameters that give a new family the same mean (where a mean exists).
export function familyMean(L) {
  return familyStats(L)[0];
}
export function withFamily(L, family, mean) {
  const F = FAMILIES[family];
  const out = { ...L, family };
  if (F && F.fu !== null) out.f_u = F.fu === 0 ? 0 : (L.f_u > 0 ? L.f_u : F.fu); // named cases set or expose f_u
  if (family === 'none' || !(mean > 0) || !Number.isFinite(mean)) return out;
  if (family === 'screen' || family === 'covering') out.tau0 = mean;
  if (['gamma', 'gamma_u', 'lognormal'].includes(family)) out.mean = mean;
  if (family === 'poisson') out.tauc = mean / out.N; // keep the number of clumps
  if (family === 'slab') out.tau0 = 2 * mean; // mean tau0 / 2
  if (family === 'sphere') out.tau0 = (4 * mean) / 3; // mean 3 tau0 / 4
  if (family === 'tempered') out.a = mean / (out.p * out.b ** (out.p - 1)); // mean a p b^(p - 1)
  if (family === 'two') { // keep the light fraction and the ratio of the columns
    const ratio = L.tau1 > 0 ? L.tau2 / L.tau1 : 30;
    out.tau1 = mean / (out.frac + (1 - out.frac) * ratio);
    out.tau2 = out.tau1 * ratio;
  }
  return out; // stable: no finite mean to keep
}

// log Gamma(x) by the Lanczos approximation, for the gamma density.
function logGamma(x) {
  const g = [676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61503916999185,
    12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
  if (x < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * x)) - logGamma(1 - x); // reflection
  const z = x - 1;
  let a = 0.99999999999980993;
  for (let i = 0; i < 8; i++) a += g[i] / (z + i + 1);
  const t = z + 7.5;
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(a);
}

// The density of a layer's columns on x (times 1 - f_u) and its point masses as stems {x, height}.
// Returns {y, stems, numerical, note}: numerical marks an inverted density; note explains a density not drawn.
export function layerDensity(L, x) {
  const w = 1 - L.f_u; // the obscured share
  const stems = L.f_u > 0 ? [{ x: 0, height: L.f_u }] : [];
  if (L.sub) return { y: null, stems, note: 'two sub-layers: density not drawn' };
  let y = null;
  let numerical = false;
  let note = null;
  switch (L.family) {
    case 'screen': case 'covering': stems.push({ x: L.tau0, height: w }); break;
    case 'two': stems.push({ x: L.tau1, height: w * L.frac }, { x: L.tau2, height: w * (1 - L.frac) }); break;
    case 'poisson': { // Poisson weights at multiples of the clump depth
      let p = Math.exp(-L.N);
      for (let j = 0; j < 80 && j * L.tauc <= x[x.length - 1]; j++) {
        if (p > 1e-4) stems.push({ x: j * L.tauc, height: w * p });
        p *= L.N / (j + 1);
      }
      break;
    }
    case 'gamma': case 'gamma_u': {
      const shape = L.mean / L.theta;
      y = x.map((t) => (t <= 0 ? NaN : w * Math.exp((shape - 1) * Math.log(t) - t / L.theta - logGamma(shape) - shape * Math.log(L.theta))));
      break;
    }
    case 'slab': y = x.map((t) => (t >= 0 && t <= L.tau0 ? w / L.tau0 : 0)); break;
    case 'sphere': y = x.map((t) => (t >= 0 && t <= 2 * L.tau0 ? (w * 3 * (1 - (t / (2 * L.tau0)) ** 2)) / (4 * L.tau0) : 0)); break;
    case 'lognormal': {
      const mu = Math.log(L.mean) - (L.sigma * L.sigma) / 2;
      y = x.map((t) => (t <= 0 ? NaN : (w / (t * L.sigma * Math.sqrt(2 * Math.PI))) * Math.exp(-((Math.log(t) - mu) ** 2) / (2 * L.sigma * L.sigma))));
      break;
    }
    case 'stable': case 'tempered': {
      if (L.family === 'stable' && L.p >= 0.999) { stems.push({ x: L.a, height: w }); break; } // p = 1: a screen
      if (L.family === 'stable' && Math.abs(L.p - 0.5) < 1e-9) { // the Levy density
        y = x.map((t) => (t <= 0 ? NaN : (w * L.a) / (2 * Math.sqrt(Math.PI)) * t ** -1.5 * Math.exp(-(L.a * L.a) / (4 * t))));
        break;
      }
      const inv = numericalDensity(familyTc(L), (kk) => familyT([kk], L)[0], x);
      if (inv.ok && L.p <= 0.95) { y = inv.y.map((v) => w * v); numerical = true; }
      else note = 'inversion unreliable: density not drawn';
      break;
    }
    default: break;
  }
  return { y, stems, numerical, note };
}

// The presets: geometry and age dependence only (not grains or SFH).  Each returns {d, bc, age}.
const D = LAYER_DEFAULTS.d;
const BC = LAYER_DEFAULTS.bc;
const ONE = { ...AGE_DEFAULTS, mode: 'none' };
const NO_BC = { ...BC, family: 'none' };
export const PRESET_GROUPS = [
  ['one population', ['screen', 'clumpy', 'slab', 'turbulent', 'half', 'powerlaw']],
  ['with birth clouds', ['fiducial', 'cf', 'clumpyclouds', 'leaky', 'slow']],
];
export const PRESETS = {
  fiducial: { label: 'Fiducial', title: 'The paper\'s fiducial model: gamma columns plus f_u, gamma birth clouds, a step at 10 Myr',
    make: () => ({ d: { ...D }, bc: { ...BC }, age: { ...AGE_DEFAULTS } }) },
  cf: { label: 'Charlot & Fall', title: 'Two uniform screens, diffuse dust and birth clouds, a step at 10 Myr (Charlot & Fall 2000)',
    make: () => ({ d: { ...D, family: 'screen', tau0: 0.3, f_u: 0 }, bc: { ...BC, family: 'screen', tau0: 0.7 }, age: { ...AGE_DEFAULTS } }) },
  clumpyclouds: { label: 'Clumpy clouds', title: 'Diffuse gamma plus f_u; birth clouds as Poisson clumps (N = 2, tau_c = 1); a step',
    make: () => ({ d: { ...D }, bc: { ...BC, family: 'poisson', N: 2, tauc: 1 }, age: { ...AGE_DEFAULTS } }) },
  leaky: { label: 'Leaky clouds', title: 'Birth clouds with their own unobscured fraction 0.3; a step',
    make: () => ({ d: { ...D }, bc: { ...BC, f_u: 0.3 }, age: { ...AGE_DEFAULTS } }) },
  slow: { label: 'Slowly dispersing clouds', title: 'The fiducial layers with a smooth escape, t_esc = 30 Myr',
    make: () => ({ d: { ...D }, bc: { ...BC }, age: { ...AGE_DEFAULTS, mode: 'smooth', t_esc: 30 } }) },
  screen: { label: 'Uniform screen', title: 'Every star behind the same column: attenuation equals extinction',
    make: () => ({ d: { ...D, family: 'screen', tau0: 0.85, f_u: 0 }, bc: NO_BC, age: ONE }) },
  clumpy: { label: 'Clumpy screen', title: 'A clumpy screen of Poisson-distributed clumps, N = 3, tau_c = 0.5 (Natta & Panagia 1984)',
    make: () => ({ d: { ...D, family: 'poisson', N: 3, tauc: 0.5, f_u: 0 }, bc: NO_BC, age: ONE }) },
  slab: { label: 'Mixed slab', title: 'Stars mixed uniformly in a dust slab, tau_0 = 2 (Hahn et al. 2021)',
    make: () => ({ d: { ...D, family: 'slab', tau0: 2, f_u: 0 }, bc: NO_BC, age: ONE }) },
  turbulent: { label: 'Turbulent screen', title: 'A turbulent screen with lognormal columns, mean 1, sigma_ln 1 (Fischera & Dopita 2003)',
    make: () => ({ d: { ...D, family: 'lognormal', mean: 1, sigma: 1, f_u: 0 }, bc: NO_BC, age: ONE }) },
  half: { label: 'Half thin, half thick', title: 'The paper\'s worked example (Section 2): equal light behind tau_V = 0.1 and 3',
    make: () => ({ d: { ...D, family: 'two', tau1: 0.1, tau2: 3, frac: 0.5, f_u: 0 }, bc: NO_BC, age: ONE }) },
  powerlaw: { label: 'Power-law attenuation', title: 'One-sided stable columns, p = 0.7: a power-law attenuation curve A ∝ k^p',
    make: () => ({ d: { ...D, family: 'stable', a: 0.8, p: 0.7, f_u: 0 }, bc: NO_BC, age: ONE }) },
};
