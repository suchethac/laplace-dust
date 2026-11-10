// stochastic.js: bursty star formation histories, ported from the paper's analysis script test29_stochastic.py.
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
