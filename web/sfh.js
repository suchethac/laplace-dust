// sfh.js: the star formation histories of the page, as SSP weights (fiducial tab), as weights of the synthetic
// galaxy's log-age bins (Synthetic galaxy tab), and as the line drawn in the SFH panel.
// An SFH is {choice, seed, sigma, tbreak}: seed, sigma [dex] and tbreak [Myr] matter only for the bursty choice.
import { sfhConstant, sfhDelayed, sfhWeights } from './model.js';
import { STEP_MYR, WINDOW_YR, unitOffset } from './stochastic.js';

export const CHOICES = [ // value, label
  ['c30', 'constant over the last 30 Myr'],
  ['c100', 'constant over the last 100 Myr'],
  ['c1000', 'constant over the last 1 Gyr'],
  ['c10000', 'constant over the last 10 Gyr'],
  ['delayed', 'delayed, τ = 1 Gyr, age 5 Gyr'],
  ['exp6', 'declining, exp(−t / 6 Gyr), the synthetic galaxy'],
  ['burst', 'old burst 5 Gyr ago (one SSP age)'],
  ['bursty', 'bursty (stochastic)'],
];
export const DEFAULT_BURSTY = { seed: 1, sigma: 0.35, tbreak: 300 }; // the paper's scatter; break inside its 100 Myr to 1 Gyr
const BURST_AGE_YR = 5e9; // the old burst
const BASE_YR = 1e10; // the bursty SFH scatters around a constant SFR over the last 10 Gyr
const EXP_AGE_YR = 1e10; // the declining SFH starts 10 Gyr ago, like the synthetic galaxy's oldest bin
export const T_MAX_YR = 1.3e10; // the SFH panel runs to 13 Gyr

const offsets = new Map(); // unit offsets by seed and break timescale: drawing them is the only costly step

function unit(s) {
  const key = `${s.seed}|${s.tbreak}`;
  if (!offsets.has(key)) offsets.set(key, unitOffset(s.seed, s.tbreak));
  return offsets.get(key);
}

// psi(t) at lookback time t [yr] in Msun/yr up to a constant, for every choice except the single burst.
export function sfrFunction(s) {
  const c = s.choice;
  if (c.startsWith('c')) { const d = Number(c.slice(1)) * 1e6; return (t) => (t < d ? 1 : 0); } // constant SFR
  if (c === 'delayed') return (t) => sfhDelayed([t], 5e9, 1e9)[0]; // delayed tau = 1 Gyr at age 5 Gyr
  if (c === 'exp6') return (t) => (t < EXP_AGE_YR ? Math.exp(-t / 6e9) : 0); // the synthetic galaxy's SFH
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

// The age of the table nearest the burst (in log age).
function nearest(values, target) {
  return values.reduce((best, v, i) => (Math.abs(Math.log(v / target)) < Math.abs(Math.log(values[best] / target)) ? i : best), 0);
}

// Mass formed in each SSP age bin (fiducial tab), as ssp.py's sfh_weights, and for the bursty SFH as test29 does it:
// the 1 Myr steps of the window are summed into the bins they fall in, and the base fills the bins beyond the window.
export function sspWeights(ageYr, s) {
  if (s.choice === 'burst') { const i = nearest(ageYr, BURST_AGE_YR); return ageYr.map((_, j) => (j === i ? 1 : 0)); }
  if (s.choice.startsWith('c')) return sfhWeights(ageYr, sfhConstant(ageYr, Number(s.choice.slice(1)) * 1e6));
  if (s.choice === 'delayed') return sfhWeights(ageYr, sfhDelayed(ageYr, 5e9, 1e9));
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
  if (s.choice === 'burst') { const i = nearest(ages, BURST_AGE_YR); return ages.map((_, j) => (j === i ? 1 : 0)); }
  const psi = sfrFunction(s);
  return ages.map((t) => psi(t) * t);
}

// The SFH panel: log10 of psi / its mean over the time since star formation began, on a log time axis.
export function sfhCurve(s) {
  if (s.choice === 'burst') return { burst: Math.log10(BURST_AGE_YR) };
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
