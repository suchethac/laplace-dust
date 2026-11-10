// Compare web/model.js with the numbers the Python package wrote into data.json ("reference" block).
// Run from the repository root:  node web/test_model.mjs   (exits non-zero if any difference exceeds the tolerance)
import { readFileSync } from 'node:fs';
import * as m from './model.js';

const TOLERANCE = 1e-4; // max relative difference; the shipped tables are rounded to 5 significant digits
const data = JSON.parse(readFileSync(new URL('./data.json', import.meta.url), 'utf8'));
const ref = data.reference;
const lam = data.wavelength_A; // the 146-point paper grid
const grid = { index: data.index, n_curve: data.n_curve };
const ssp = data.ssp;
const fid = data.fiducial;

// The largest relative difference between two arrays (or numbers).
function maxRel(js, py) {
  const a = [].concat(js);
  const b = [].concat(py);
  if (a.length !== b.length) return Infinity; // shapes must agree
  return Math.max(...a.map((x, i) => Math.abs(x - b[i]) / Math.max(Math.abs(b[i]), 1e-12)));
}

const kFid = m.effectiveOpacity(data.grains.MW, lam, fid.eta, fid.f_C); // fiducial grains
const wConst = m.sfhWeights(ssp.age_yr, m.sfhConstant(ssp.age_yr, 1e9)); // constant SFH over the last 1 Gyr
const wDelayed = m.sfhWeights(ssp.age_yr, m.sfhDelayed(ssp.age_yr, 5e9, 1e9)); // delayed tau = 1 Gyr at 5 Gyr
const sConst = m.summarize(kFid, grid, ssp, wConst, fid);
const sDelayed = m.summarize(kFid, grid, ssp, wDelayed, fid);
const worked = m.attenuation(m.laplaceNumeric([1, 3], [0.1, 3.0], [0.5, 0.5])); // Section 2 worked example

const checks = [
  ['k_fiducial_MW', kFid, ref.k_fiducial_MW],
  ['k_SMC_bar_eta0.5_fC1.2', m.effectiveOpacity(data.grains.SMC_bar, lam, 0.5, 1.2), ref['k_SMC_bar_eta0.5_fC1.2']],
  ['T_d_fiducial', m.transmissionDiffuse(kFid, fid), ref.T_d_fiducial],
  ['T_bc_fiducial', m.transmissionBirthcloud(kFid, fid), ref.T_bc_fiducial],
  ['A_galaxy_fiducial_const1Gyr', sConst.A, ref.A_galaxy_fiducial_const1Gyr],
  ['A_galaxy_fiducial_delayed', sDelayed.A, ref.A_galaxy_fiducial_delayed],
  ['A_V', sConst.A_V, ref.A_V],
  ['S', sConst.S, ref.S],
  ['ebv_ratio', sConst.ebvRatio, ref.ebv_ratio],
  ['worked_example.A_V', worked[0], ref.worked_example.A_V],
  ['worked_example.ratio', worked[1] / worked[0], ref.worked_example.ratio],
];

let failed = 0;
for (const [name, js, py] of checks) {
  const d = maxRel(js, py);
  const ok = d < TOLERANCE;
  if (!ok) failed += 1;
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name.padEnd(30)} max relative difference ${d.toExponential(2)}`);
}
console.log(`fiducial, constant SFH over 1 Gyr: A_V = ${sConst.A_V.toFixed(2)}, S = ${sConst.S.toFixed(2)}; ` +
  `worked example: A_V = ${worked[0].toFixed(2)}, A_FUV/A_V = ${(worked[1] / worked[0]).toFixed(2)}`);
console.log(failed ? `${failed} of ${checks.length} checks failed` : `all ${checks.length} checks passed`);
process.exit(failed ? 1 : 0);
