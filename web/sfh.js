// sfh.js: the star formation histories of the page, as SSP weights (fiducial tab), as weights of the synthetic
// galaxy's log-age bins (Synthetic galaxy tab), and as the line drawn in the SFH panels.
// An SFH is {choice, duration, dtau, dage, etau, falling, burst_age, seed, sigma, tbreak}; each choice reads its own
// parameters (times in Myr or Gyr as their names say in SFH_PARAMS).  t is always lookback time.
import { sfhConstant, sfhDelayed, sfhWeights } from './model.js';
import { STEP_MYR, WINDOW_YR, unitOffset } from './stochastic.js';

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
