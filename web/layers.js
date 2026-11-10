// layers.js: a dust layer is any column distribution of the paper's table of sightline distributions (families.py),
// optionally times a second sub-layer, with an unobscured fraction f_u on top:
//     T(k) = f_u + (1 - f_u) T_family(k) [T_sub(k)].
// The Parametric model tab has two layers (diffuse dust, birth clouds) and an age dependence f_esc(t):
//     T(t) = T_d(k) { f_esc(t) + [1 - f_esc(t)] T_bc(k) }   (independent layers multiply).
// Here: the families and their parameters, their means and variances, their densities for panel (b), the mean column
// carried over when the family changes, and the presets.
import * as m from './model.js';
import { cx, numericalDensity } from './invert.js';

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
    case 'screen': case 'covering': return m.screen(k, L.tau0);
    case 'gamma': case 'gamma_u': return m.gamma(k, L.mean, L.theta);
    case 'poisson': return m.poissonClumps(k, L.N, L.tauc);
    case 'slab': return m.slab(k, L.tau0);
    case 'sphere': return m.sphere(k, L.tau0);
    case 'lognormal': return m.lognormal(k, Math.log(L.mean) - (L.sigma * L.sigma) / 2, L.sigma); // mu from the mean
    case 'stable': return m.stable(k, L.a, L.p);
    case 'tempered': return m.temperedStable(k, L.a, L.b, L.p);
    case 'two': return m.laplaceNumeric(k, [L.tau1, L.tau2], [L.frac, 1 - L.frac]);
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
