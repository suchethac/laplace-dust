// Compare web/model.js with the numbers the Python package wrote into data.json ("reference" block).
// Run from the repository root:  node web/test_model.mjs   (exits non-zero if any difference exceeds the tolerance)
import { readFileSync } from 'node:fs';
import * as m from './model.js';
import { unitOffset } from './stochastic.js';
import { decode, normalization, particleColumns, transformOfBins, unpackParticles } from './toy_galaxy.js';

const TOLERANCE = 1e-4; // max relative difference; the shipped tables are rounded to 5 significant digits
const data = JSON.parse(readFileSync(new URL('./data.json', import.meta.url), 'utf8'));
const ref = data.reference;
const inv = data.inv_lam_um; // the 300-point 1/lambda grid
const lam = inv.map((x) => 1e4 / x); // in Angstrom
const ssp = data.ssp;
const fid = data.fiducial;
const MW = data.grains.MW;

// The largest relative difference between two arrays (or numbers).
function maxRel(js, py) {
  const a = [].concat(js);
  const b = [].concat(py);
  if (a.length !== b.length) return Infinity; // shapes must agree
  return Math.max(...a.map((x, i) => Math.abs(x - b[i]) / Math.max(Math.abs(b[i]), 1e-12)));
}

// The fiducial model on the smoothed spectra.
const kFid = m.effectiveOpacity(MW, lam, fid.eta, fid.f_C);
const names = Object.keys(data.landmarks_A);
const kLandList = m.effectiveOpacity(MW, names.map((n) => data.landmarks_A[n]), fid.eta, fid.f_C);
const kLand = Object.fromEntries(names.map((n, i) => [n, kLandList[i]]));
const wConst = m.sfhWeights(ssp.age_yr, m.sfhConstant(ssp.age_yr, 1e9)); // constant SFH over the last 1 Gyr
const wDelayed = m.sfhWeights(ssp.age_yr, m.sfhDelayed(ssp.age_yr, 5e9, 1e9)); // delayed tau = 1 Gyr at 5 Gyr
const aConst = m.galaxyAttenuation(kFid, ssp.age_yr, ssp.L_smooth, wConst, fid);
const aDelayed = m.galaxyAttenuation(kFid, ssp.age_yr, ssp.L_smooth, wDelayed, fid);
const ro = m.readouts(inv, aConst, kLand, fid, ssp.age_yr, ssp.L_smooth, wConst);
const rr = ref.readout_const1Gyr;
const worked = m.attenuation(m.laplaceNumeric([1, 3], [0.1, 3.0], [0.5, 0.5])); // Section 2 worked example

// The synthetic galaxy of the paper's Figures 1 and 2 (galaxy.json): eta = 0, f_C = 1, its own SFH.
const G = JSON.parse(readFileSync(new URL('./galaxy.json', import.meta.url), 'utf8'));
const nBins = G.lt_c.length;
const rows = (flat, n) => Array.from({ length: flat.length / n }, (_, b) => Array.from(flat.slice(b * n, (b + 1) * n)));
const kh = m.effectiveOpacity(MW, lam, 0, 1); // the extinction curve
const Lb = m.sspAtLogAges(G.lt_c, ssp.age_yr, ssp.L_smooth);
const W = Lb.map((row, b) => row.map((l) => G.mass_per_dex[b] * l));
const vInv = 1 / 0.551; // V of Figure 2
const fuvInv = 1 / 0.1528; // GALEX FUV

// A_FUV/A_V of the galaxy, the extinction curve and the paper's two ages, from T(k, t) on kgrid.
function figure2(Tk, kgrid) {
  const Tl = m.transmissionFromTransform(kh, kgrid, Tk);
  const A = m.attenuationFromBins(Tl, W);
  const ratioOfAge = (b) => {
    const av = -2.5 * Math.log10(m.interp(1, kgrid, Tk[b])); // A_V of this age, at k = 1
    return m.interp(fuvInv, inv, Tl[b].map((t) => -2.5 * Math.log10(t) / av));
  };
  return {
    A,
    ratios: {
      ratio_galaxy: m.interp(fuvInv, inv, A) / m.interp(vInv, inv, A),
      ratio_extinction: m.interp(fuvInv, inv, kh),
      ratio_3Myr: ratioOfAge(4),
      ratio_3Gyr: ratioOfAge(34),
    },
  };
}
const kExact = Array.from({ length: G.n_k }, (_, i) => (i * G.k_max) / (G.n_k - 1));
const exact = figure2(rows(decode(G.Tk), G.n_k), kExact); // all 160,000 particles
const fig2 = exact.ratios;
const f2 = G.reference;
// the tweakable path: columns rebuilt from the subsample's ingredients
const P = unpackParticles(G.sub);
const dk = G.k_max / (G.n_k_sub - 1);
const kSub = Array.from({ length: G.n_k_sub }, (_, i) => i * dk);
const subsample = (p) => {
  const tau = particleColumns(P, p, normalization(p.s, G.s_grid, G.lnZ));
  return { tau, ...figure2(transformOfBins(tau, P.bin, nBins, G.n_k_sub, dk), kSub) };
};
const dflt = subsample(G.defaults);
const tw = subsample(G.reference.tweaked.params);
const twTau = decode(G.reference.tweaked.tau);
const maxAbs = (a, b) => Math.max(...Array.from(a, (x, i) => Math.abs(x - b[i])));

const checks = [
  ['k_fiducial_MW', kFid, ref.k_fiducial_MW],
  ['k_SMC_bar_eta0.5_fC1.2', m.effectiveOpacity(data.grains.SMC_bar, lam, 0.5, 1.2), ref['k_SMC_bar_eta0.5_fC1.2']],
  ['T_d_fiducial', m.transmissionDiffuse(kFid, fid), ref.T_d_fiducial],
  ['T_bc_fiducial', m.transmissionBirthcloud(kFid, fid), ref.T_bc_fiducial],
  ['A_galaxy_fiducial_const1Gyr', aConst, ref.A_galaxy_fiducial_const1Gyr],
  ['A_galaxy_fiducial_delayed', aDelayed, ref.A_galaxy_fiducial_delayed],
  ['readout A_V', ro.A_V, rr.A_V],
  ['readout S', ro.S, rr.S],
  ['readout E(B-V) ratio', ro.ebvRatio, rr.ebv_ratio],
  ['readout bump', ro.bump, rr.bump],
  ['readout young light 1500', ro.young1500, rr.young_1500],
  ['readout young light V', ro.youngV, rr.young_V],
  ['worked_example.A_V', worked[0], ref.worked_example.A_V],
  ['worked_example.ratio', worked[1] / worked[0], ref.worked_example.ratio],
  ['figure2 A_galaxy', exact.A, f2.A_galaxy],
  ['figure2 ratio_galaxy', fig2.ratio_galaxy, f2.ratio_galaxy],
  ['figure2 ratio_extinction', fig2.ratio_extinction, f2.ratio_extinction],
  ['figure2 ratio_3Myr', fig2.ratio_3Myr, f2.ratio_3Myr],
  ['figure2 ratio_3Gyr', fig2.ratio_3Gyr, f2.ratio_3Gyr],
  ['figure2 vs paper (02_laplace.json)', Object.values(fig2), Object.keys(fig2).map((k) => f2.paper[k])],
  ['subsample, defaults, vs Python', Object.values(dflt.ratios), Object.keys(fig2).map((k) => f2.default_subsample[k])],
  ['subsample, tweaked, vs Python', Object.values(tw.ratios), Object.keys(fig2).map((k) => f2.tweaked[k]), 1e-3],
];

let failed = 0;
for (const [name, js, py, tol = TOLERANCE] of checks) {
  const d = maxRel(js, py);
  const ok = d < tol;
  if (!ok) failed += 1;
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name.padEnd(36)} max relative difference ${d.toExponential(2)}`);
}

// The bursty SFH: the same seed gives the same history, another seed another one, unit scatter.
const a1 = unitOffset(42, 300);
const a2 = unitOffset(42, 300);
const a3 = unitOffset(43, 300);
const sd = Math.sqrt(a1.reduce((s, x) => s + x * x, 0) / a1.length);
const sameSeed = a1.every((x, i) => x === a2[i]);
const otherSeed = a1.some((x, i) => x !== a3[i]);
const unitSd = Math.abs(sd - 1) < 1e-9;
const colDiff = maxAbs(tw.tau, twTau);
console.log(`${colDiff < 1e-4 ? 'ok  ' : 'FAIL'} ${'subsample, tweaked: particle columns'.padEnd(36)} max absolute difference ${colDiff.toExponential(2)}`);
if (!(colDiff < 1e-4)) failed += 1;
const near = Math.abs(dflt.ratios.ratio_galaxy - fig2.ratio_galaxy) < 0.03
  && Math.abs(dflt.ratios.ratio_3Myr - fig2.ratio_3Myr) < 0.05 && Math.abs(dflt.ratios.ratio_3Gyr - fig2.ratio_3Gyr) < 0.05;
for (const [name, ok] of [['subsample at the defaults near all particles', near], ['bursty: same seed, same history', sameSeed], ['bursty: new seed, new history', otherSeed],
  ['bursty: unit standard deviation', unitSd]]) {
  if (!ok) failed += 1;
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}`);
}

console.log(`fiducial, constant SFH over 1 Gyr: A_V = ${ro.A_V.toFixed(3)}, S = ${ro.S.toFixed(3)}, `
  + `E(B-V) ratio = ${ro.ebvRatio.toFixed(2)}, bump = ${ro.bump.toFixed(3)} mag; `
  + `worked example: A_V = ${worked[0].toFixed(2)}, A_FUV/A_V = ${(worked[1] / worked[0]).toFixed(2)}`);
console.log(`Figure 2: A_FUV/A_V galaxy ${fig2.ratio_galaxy.toFixed(3)}, extinction ${fig2.ratio_extinction.toFixed(3)}, `
  + `3 Myr ${fig2.ratio_3Myr.toFixed(3)}, 3 Gyr ${fig2.ratio_3Gyr.toFixed(3)}`);
console.log(`subsample (20,000 particles) at the defaults: galaxy ${dflt.ratios.ratio_galaxy.toFixed(3)}, `
  + `3 Myr ${dflt.ratios.ratio_3Myr.toFixed(3)}, 3 Gyr ${dflt.ratios.ratio_3Gyr.toFixed(3)}; tweaked: galaxy ${tw.ratios.ratio_galaxy.toFixed(3)}`);
const total = checks.length + 5;
console.log(failed ? `${failed} of ${total} checks failed` : `all ${total} checks passed`);
process.exit(failed ? 1 : 0);
