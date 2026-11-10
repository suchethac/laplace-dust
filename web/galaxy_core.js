// galaxy_core.js: the synthetic galaxy of the paper's Figures 1 and 2 (figures/toy_galaxy.py), rebuilt in the browser
// from the stored ingredients of a subsample of its star particles, for other generation parameters.
//
// Each particle's V-band column is
//     tau = column / Z(s) * smooth * exp(s g) * F_front(u * scale)  +  [in a cloud] cloud_scale * cloud * exp(-t / t_clear)
// smooth: the dust pattern at the particle's pixel without its small-scale term; g: the Gaussian field there;
// Z(s): the light-weighted mean of smooth * exp(s g) over the disk, so that `column` stays the light-weighted mean column;
// u: the unit height draw, scale 0.3 for stars still in clusters and h(age) * height_scale for the others;
// cloud: the cluster's Gamma(1.5, 2.0) draw, kept unless the cluster's breakout uniform is below f_break.
import { interp } from './core.js';

// Decode a base64 string of little-endian float32 (or uint8) values.
export function decode(text, type = Float32Array) {
  const bytes = Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
  return type === Uint8Array ? bytes : new type(bytes.buffer);
}

// The fraction of the dust column in front of a star at height z (dust scale height 1): front_fraction in build().
export function frontFraction(z) {
  return z > 0 ? 0.5 * Math.exp(-z) : 1 - 0.5 * Math.exp(z);
}

// Values stored quantized ({q: base64 uint16 or uint8, lo, hi, log, bits}): value = lo + (hi - lo) q / (2^bits - 1),
// exponentiated when log.
export function decodeQ(stored) {
  const raw = decode(stored.q, Uint8Array);
  const q = stored.bits === 8 ? raw : new Uint16Array(raw.buffer);
  const top = stored.bits === 8 ? 255 : 65535;
  return Float64Array.from(q, (v) => { const x = stored.lo + ((stored.hi - stored.lo) * v) / top; return stored.log ? Math.exp(x) : x; });
}

// The particles' ingredients from galaxy.json, as typed arrays (cloud and breakout per particle; set outside clusters).
export function unpackParticles(sub) {
  const clustered = decode(sub.clustered, Uint8Array);
  const breakoutC = decodeQ(sub.breakout);
  const cloudC = decodeQ(sub.cloud);
  const breakout = new Float64Array(sub.n).fill(1); // dispersed stars: never in a cloud
  const cloud = new Float64Array(sub.n);
  let c = 0;
  for (let i = 0; i < sub.n; i++) {
    if (clustered[i]) { breakout[i] = breakoutC[c]; cloud[i] = cloudC[c]; c += 1; } // clustered values come in order
  }
  return {
    n: sub.n, bin: decode(sub.bin, Uint8Array), logAge: decodeQ(sub.log_age), smooth: decodeQ(sub.smooth), g: decodeQ(sub.g),
    unitZ: decodeQ(sub.unit_z), clustered, breakout, cloud,
    pixel: new Uint16Array(decode(sub.pixel, Uint8Array).buffer), // map pixel under each particle
  };
}

// The normalization Z(s), interpolated in log on its table (exact at the tabulated s, every 0.01).
export function normalization(s, sGrid, lnZ) {
  return Math.exp(interp(s, sGrid, lnZ));
}

// The columns of all particles for parameters p = {column, s, cloud_scale, t_clear_yr, f_break, height_scale}.
export function particleColumns(P, p, Z) {
  const tau = new Float64Array(P.n);
  for (let i = 0; i < P.n; i++) {
    const scale = P.clustered[i] ? 0.3 : (0.3 + (2.2 * (P.logAge[i] - 6)) / 4) * p.height_scale; // height scale of its layer
    let t = (p.column / Z) * P.smooth[i] * Math.exp(p.s * P.g[i]) * frontFraction(P.unitZ[i] * scale); // diffuse dust in front
    if (P.clustered[i] && P.breakout[i] >= p.f_break) { // still inside its birth cloud
      t += p.cloud_scale * P.cloud[i] * Math.exp(-(10 ** P.logAge[i]) / p.t_clear_yr); // the cloud clears with age
    }
    tau[i] = t;
  }
  return tau;
}

// T(k, t) of each age bin: the mean of exp(-k tau) over its particles (the exact sum), on k = 0, dk, 2 dk, ...
// exp(-k tau) is advanced by one factor exp(-dk tau) per step.
export function transformOfBins(tau, bins, nBins, nK, dk) {
  const sums = Array.from({ length: nBins }, () => new Float64Array(nK));
  const counts = new Float64Array(nBins);
  for (let i = 0; i < tau.length; i++) {
    const row = sums[bins[i]];
    const step = Math.exp(-dk * tau[i]);
    let value = 1; // exp(-0 tau)
    for (let j = 0; j < nK; j++) { row[j] += value; value *= step; }
    counts[bins[i]] += 1;
  }
  return sums.map((row, b) => Array.from(row, (v) => v / counts[b]));
}

// Histogram of the columns of each age bin on the given edges (counts; the page scales each row to its peak).
export function columnHistogram(tau, bins, nBins, edges) {
  const n = edges.length - 1;
  const lo = edges[0];
  const width = (edges[n] - lo) / n; // equal bins
  const rows = Array.from({ length: nBins }, () => new Array(n).fill(0));
  for (let i = 0; i < tau.length; i++) {
    const j = Math.floor((tau[i] - lo) / width);
    if (j >= 0 && j < n) rows[bins[i]][j] += 1;
    else if (tau[i] === edges[n]) rows[bins[i]][n - 1] += 1; // the last edge belongs to the last bin, as numpy
  }
  return rows;
}

// A light Gaussian blur of an n x n map (sigma in pixels), returning a new map.
function blur(map, n, sigma) {
  // three passes of a box filter of radius r in each direction approximate a Gaussian of this sigma (running sums,
  // so the cost does not grow with sigma); edges repeat
  const r = Math.max(1, Math.round(Math.sqrt(sigma * sigma + 1) - 0.5));
  const width = 2 * r + 1;
  let src = Float64Array.from(map);
  let out = new Float64Array(n * n);
  for (let pass = 0; pass < 6; pass++) {
    const horizontal = pass % 2 === 0;
    for (let line = 0; line < n; line++) {
      const at = (j) => (horizontal ? line * n + Math.min(Math.max(j, 0), n - 1) : Math.min(Math.max(j, 0), n - 1) * n + line);
      let sum = 0;
      for (let j = -r; j <= r; j++) sum += src[at(j)];
      for (let j = 0; j < n; j++) {
        out[at(j)] = sum / width;
        sum += src[at(j + r + 1)] - src[at(j - r)];
      }
    }
    [src, out] = [out, src];
  }
  return src;
}

// Smooth transmission maps of the young (< 100 Myr) and old (> 1 Gyr) stars at opacity k: the blurred map of
// mass x exp(-k tau) over the blurred map of mass (1 where there are no stars), one pass over the particles.
export function transmissionMaps(P, tau, weights, k, n, sigma = 3) {
  const sums = { young: [new Float64Array(n * n), new Float64Array(n * n)], old: [new Float64Array(n * n), new Float64Array(n * n)] };
  for (let i = 0; i < P.n; i++) {
    const group = P.logAge[i] < 8 ? sums.young : P.logAge[i] > 9 ? sums.old : null;
    if (!group) continue;
    const mass = weights[P.bin[i]];
    group[0][P.pixel[i]] += mass;
    group[1][P.pixel[i]] += mass * Math.exp(-k * tau[i]);
  }
  const out = {};
  for (const [name, [all, seen]] of Object.entries(sums)) {
    const a = blur(all, n, sigma);
    const b = blur(seen, n, sigma);
    const floor = 1e-6 * Math.max(...a);
    out[name] = a.map((v, q) => (v > floor ? b[q] / v : 1));
  }
  return out;
}
