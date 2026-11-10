// app.js: the page.  Holds the parameters, recomputes the chain with model.js, and redraws the five panels.
import * as m from './model.js';
import { drawPlot, niceMax } from './plot.js';

const LAM_LABEL = '1/*λ* [μm^{−1}]'; // inverse wavelength axis, shared by panels (a), (d) and (e)
const INV_LAM_LIM = [0.8, 8.2]; // 10000 A to 1250 A, with a little room
const INV_LAM_TICKS = [1, 2, 3, 4, 5, 6, 7, 8];
const K_MAX = 8; // opacity range of panel (c)
const TAU_MAX = 6; // column range of panel (b)
const HALF_COLUMNS = { tau: [0.1, 3.0], weights: [0.5, 0.5] }; // the worked example of Section 2: equal light at two columns
const BURST_AGE_YR = 5e9; // the old burst

// The sliders: the paper's symbol, a plain name, the range, and how to show the value.
const PARAMS = {
  eta: { sym: '<i>η</i>', plain: 'scattering index', min: 0, max: 2, step: 0.01 },
  f_C: { sym: '<i>f</i><sub>C</sub>', plain: 'small carbonaceous grains', min: 0, max: 1.5, step: 0.01 },
  tau_d: { sym: '⟨<i>τ</i><sub>V</sub>⟩<sub>d</sub>', plain: 'mean diffuse column', min: 0.01, max: 3, step: 0.01, gamma: true },
  theta_d: { sym: '<i>θ</i><sub>d</sub>', plain: 'clumpiness of the diffuse columns', min: 0.01, max: 10, log: true, gamma: true },
  f_u: { sym: '<i>f</i><sub>u</sub>', plain: 'unobscured fraction', min: 0, max: 1, step: 0.01, gamma: true },
  tau_bc: { sym: '⟨<i>τ</i><sub>V</sub>⟩<sub>bc</sub>', plain: 'mean birth-cloud column', min: 0, max: 5, step: 0.01 },
  theta_bc: { sym: '<i>θ</i><sub>bc</sub>', plain: 'clumpiness of the birth clouds', min: 0.01, max: 10, log: true },
  t_bc: { sym: '<i>t</i><sub>bc</sub>', plain: 'cloud dispersal time', min: 1, max: 30, step: 0.5, unit: 'Myr', scale: 1e6 },
};

const $ = (sel) => document.querySelector(sel);
const fmt = (v, digits = 2) => (Number.isFinite(v) ? v.toFixed(digits) : 'n/a');
const fmtParam = (v) => v.toFixed(v >= 10 ? 1 : v > 0 && v < 0.1 ? 3 : 2); // two decimals, three below 0.1

let data; // tables from data.json
let state; // everything the panels depend on
let geom = {}; // pixel mappings of the drawn panels, for the cursor
let pending = false; // a redraw is already scheduled

// ---------------------------------------------------------------- state

function fiducialGeometry() {
  const f = data.fiducial;
  return { tau_d: f.tau_d, theta_d: f.theta_d, f_u: f.f_u, tau_bc: f.tau_bc, theta_bc: f.theta_bc, t_bc: f.t_bc };
}

function initialState() {
  const f = data.fiducial;
  return { grain: 'MW', eta: f.eta, f_C: f.f_C, ...fiducialGeometry(), sfh: 'c1000', preset: 'fiducial', columns: null, cursor: null };
}

const PRESETS = { // each returns the new state from the current one
  fiducial: (s) => ({ ...s, grain: 'MW', eta: data.fiducial.eta, f_C: data.fiducial.f_C, ...fiducialGeometry(), columns: null }),
  screen: (s) => ({ ...s, ...fiducialGeometry(), theta_d: 0.01, f_u: 0, tau_bc: 0, columns: null }),
  cf: (s) => ({ ...s, ...fiducialGeometry(), tau_d: 0.3, theta_d: 0.01, f_u: 0, tau_bc: 0.7, theta_bc: 0.01, t_bc: 1e7, columns: null }),
  clumpy: (s) => ({ ...s, ...fiducialGeometry(), theta_d: 3, columns: null }),
  half: (s) => ({ ...s, ...fiducialGeometry(), f_u: 0, tau_bc: 0, columns: HALF_COLUMNS }),
};

function setState(changes) {
  state = { ...state, ...changes };
  syncControls();
  schedule();
}

// ---------------------------------------------------------------- controls

function buildControls() {
  for (const node of document.querySelectorAll('.control[data-param]')) {
    const name = node.dataset.param;
    const p = PARAMS[name];
    const id = `in-${name}`;
    const range = p.log
      ? `min="${Math.log10(p.min)}" max="${Math.log10(p.max)}" step="0.005"` // log slider over decades
      : `min="${p.min}" max="${p.max}" step="${p.step}"`;
    node.innerHTML = `<label class="clabel" for="${id}">${p.sym}, <span class="plain">${p.plain}</span></label>`
      + `<output for="${id}" id="out-${name}"></output><input type="range" id="${id}" ${range}>`;
    node.querySelector('input').addEventListener('input', (e) => {
      const x = Number(e.target.value);
      const value = p.log ? Number((10 ** x).toPrecision(3)) : x * (p.scale || 1); // slider position -> parameter
      setState({ [name]: value, preset: state.columns ? 'half' : null });
    });
  }
  for (const radio of document.querySelectorAll('input[name="grain"]')) {
    radio.addEventListener('change', (e) => setState({ grain: e.target.value, preset: state.columns ? 'half' : null }));
  }
  $('#sfh').addEventListener('change', (e) => setState({ sfh: e.target.value }));
  for (const b of document.querySelectorAll('[data-preset]')) {
    b.addEventListener('click', () => {
      state = PRESETS[b.dataset.preset](state);
      setState({ preset: b.dataset.preset });
    });
  }
  $('#reset').addEventListener('click', () => { state = initialState(); setState({}); });
  $('#help').addEventListener('click', () => {
    const box = $('#idea');
    box.hidden = !box.hidden;
    $('#help').setAttribute('aria-expanded', String(!box.hidden));
  });
}

// Put the state into the controls (after presets, reset, or a slider move).
function syncControls() {
  for (const [name, p] of Object.entries(PARAMS)) {
    const input = $(`#in-${name}`);
    const value = state[name];
    const position = p.log ? Math.log10(value) : value / (p.scale || 1);
    if (Number(input.value) !== position && document.activeElement !== input) input.value = position;
    if (document.activeElement === input && Math.abs(Number(input.value) - position) > 1e-6) input.value = position;
    $(`#out-${name}`).textContent = p.unit ? `${fmt(value / p.scale, 1)} ${p.unit}` : fmtParam(value);
    const off = Boolean(state.columns && p.gamma); // the custom two-column layer replaces the gamma layer
    input.disabled = off;
    input.closest('.control').classList.toggle('disabled', off);
  }
  for (const radio of document.querySelectorAll('input[name="grain"]')) radio.checked = radio.value === state.grain;
  $('#sfh').value = state.sfh;
  for (const b of document.querySelectorAll('[data-preset]')) b.setAttribute('aria-pressed', String(b.dataset.preset === state.preset));
}

// ---------------------------------------------------------------- the chain

const weightsCache = {}; // the SFH weights depend only on the choice of SFH

function sfhWeights(choice) {
  if (weightsCache[choice]) return weightsCache[choice];
  const age = data.ssp.age_yr;
  let w;
  if (choice.startsWith('c')) w = m.sfhWeights(age, m.sfhConstant(age, Number(choice.slice(1)) * 1e6)); // constant SFR
  else if (choice === 'delayed') w = m.sfhWeights(age, m.sfhDelayed(age, 5e9, 1e9)); // delayed tau = 1 Gyr at 5 Gyr
  else { // a single SSP age: all the mass in the table age nearest to the burst
    const nearest = age.reduce((best, a, i) => (Math.abs(Math.log(a / BURST_AGE_YR)) < Math.abs(Math.log(age[best] / BURST_AGE_YR)) ? i : best), 0);
    w = age.map((_, i) => (i === nearest ? 1 : 0));
  }
  weightsCache[choice] = w;
  return w;
}

// Everything the panels show, computed from the state.
function compute(s) {
  const lam = data.wavelength_A; // 146 points: the attenuation curve, then the landmarks
  const nc = data.n_curve;
  const curveLam = lam.slice(0, nc);
  const grains = data.grains[s.grain];
  const p = { ...s }; // the model reads tau_d, theta_d, f_u, tau_bc, theta_bc, t_bc and columns
  if (!p.columns) delete p.columns;
  const k = m.effectiveOpacity(grains, lam, s.eta, s.f_C); // effective opacity on the full grid
  const kExt = m.effectiveOpacity(grains, curveLam, 0, s.f_C); // the extinction curve (eta = 0)
  const grid = { index: data.index, n_curve: nc };
  const summary = m.summarize(k, grid, data.ssp, sfhWeights(s.sfh), p);
  const td = m.transmissionDiffuse(k, p);
  const lines = m.transmissionLines(k, p);
  const kGrid = Array.from({ length: 161 }, (_, i) => (i * K_MAX) / 160); // opacity axis of panel (c)
  const worked = p.columns ? m.attenuation(m.laplaceNumeric([1, 3], p.columns.tau, p.columns.weights)) : null;
  return {
    p, k, kExt, curveLam, grains,
    inv: curveLam.map((l) => 1e4 / l), // 1/lambda [1/um]
    summary,
    bump: m.bumpExcess(curveLam, summary.A.slice(0, nc)),
    aYoung: m.attenuation(lines.slice(0, nc)), // stars younger than t_bc
    aOld: m.attenuation(td.slice(0, nc)), // older stars
    kGrid,
    aKd: m.attenuation(m.transmissionDiffuse(kGrid, p)), // panel (c), diffuse layer
    aKlines: m.attenuation(m.transmissionLines(kGrid, p)), // panel (c), both layers
    calz: m.calzetti2000(curveLam),
    kMarks: { V: 1, 2175: k[data.index['2175']], 1500: k[data.index['1500']] },
    worked,
  };
}

// ---------------------------------------------------------------- panel (b): the distributions of columns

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

// Gamma density of columns with mean tau and clumpiness theta (shape tau/theta, scale theta), times a weight.
function gammaDensity(x, tau, theta, weight) {
  const shape = tau / theta;
  return x.map((t) => (t <= 0 ? NaN
    : weight * Math.exp((shape - 1) * Math.log(t) - t / theta - logGamma(shape) - shape * Math.log(theta))));
}

function panelB(c, cursorK) {
  const s = state;
  const x = Array.from({ length: 721 }, (_, i) => (i * TAU_MAX) / 720);
  const series = [];
  const stems = [];
  const notes = [];
  let peak = 0.5;
  let stemLabel = null; // height of the unobscured stem, if any
  if (c.p.columns) { // the custom distribution: point masses
    c.p.columns.tau.forEach((t, i) => {
      stems.push({ x: t, height: c.p.columns.weights[i], cls: 'l-diffuse' });
      notes.push({ x: t + 0.12, y: c.p.columns.weights[i] * 0.92, text: `${c.p.columns.weights[i]} of the light`, cls: 'diffuse' });
    });
    peak = 1;
  } else {
    const d = gammaDensity(x, s.tau_d, s.theta_d, 1 - s.f_u); // the obscured light, (1 - f_u) of the total
    series.push({ x, y: d, cls: 'l-diffuse' });
    peak = Math.max(peak, ...d.filter((v, i) => x[i] > 0.06 && Number.isFinite(v)));
    if (s.f_u > 0) {
      stems.push({ x: 0, height: s.f_u, cls: 'l-diffuse' });
      stemLabel = s.f_u; // labeled once the axis height is known

      peak = Math.max(peak, s.f_u);
    }
  }
  if (s.tau_bc > 0) {
    const d = gammaDensity(x, s.tau_bc, s.theta_bc, 1);
    series.push({ x, y: d, cls: 'l-cloud' });
    peak = Math.max(peak, ...d.filter((v, i) => x[i] > 0.06 && Number.isFinite(v)));
  } else {
    notes.push({ px: 0.97, py: 0.08, text: 'no birth clouds', cls: 'cloud', anchor: 'end' });
  }
  const yMax = Math.min(niceMax(peak * 1.08, 1), 8); // very narrow distributions run off the top
  if (stemLabel !== null) { // the label sits just above the arrow head, clear of the distributions
    notes.push({ x: -0.1, y: Math.min(stemLabel, yMax * 0.86) + yMax * 0.06, text: `*f*_{u} = ${fmtParam(stemLabel)}`, cls: 'diffuse' });
  }
  const bands = [];
  if (cursorK) {
    const edge = 1 / cursorK; // columns thinner than one optical depth at this wavelength
    bands.push({ from: 0, to: Math.min(edge, TAU_MAX), cls: 'band-cursor' });
    notes.push({ x: Math.min(edge, TAU_MAX), y: yMax * 0.93, text: `  *τ*_{V} < 1/*κ̂*_{λ} = ${fmt(edge)}`, cls: 'cursor', anchor: edge > TAU_MAX * 0.55 ? 'end' : 'start' });
  }
  return drawPlot($('#plot-b'), {
    xlim: [-0.15, TAU_MAX], ylim: [0, yMax], xticks: [0, 1, 2, 3, 4, 5, 6], xlabel: 'V-band optical depth *τ*_{V}', ylabel: '*P*(*τ*_{V})',
    bands, series, stems, notes,
  });
}

// ---------------------------------------------------------------- the other panels

// A running mean over 7 grid points (edges padded), as in the paper's figures: it hides the stellar absorption
// features that the age weights imprint on the galaxy attenuation curve.  Display only; the readout is unsmoothed.
function smooth7(y) {
  const n = y.length;
  return y.map((_, i) => {
    let sum = 0;
    for (let j = i - 3; j <= i + 3; j++) sum += y[Math.min(Math.max(j, 0), n - 1)]; // edge values repeat
    return sum / 7;
  });
}

function cursorK(c) {
  if (!state.cursor) return null;
  return m.effectiveOpacity(c.grains, state.cursor, state.eta, state.f_C); // the opacity at the hovered wavelength
}

function cursorLines() {
  return state.cursor ? [{ x: 1e4 / state.cursor, cls: 'v-cursor' }] : [];
}

function render() {
  pending = false;
  const c = compute(state);
  const kCur = cursorK(c);
  const yTop = niceMax(Math.max(...c.k.slice(0, data.n_curve), ...c.kExt, ...c.summary.curve.filter(Number.isFinite)) * 1.04, 5);
  const lamNote = state.cursor
    ? [{ px: 0.97, py: 0.07, anchor: 'end', cls: 'cursor', text: `*λ* = ${Math.round(state.cursor)} Å` }] : [];

  // (a) grains
  geom.a = drawPlot($('#plot-a'), {
    xlim: INV_LAM_LIM, ylim: [0, yTop], xticks: INV_LAM_TICKS, xlabel: LAM_LABEL, ylabel: '*κ̂*_{λ} = *κ*_{λ}/*κ*_{V}',
    vlines: cursorLines(),
    series: [{ x: c.inv, y: c.kExt, cls: 'l-ref' }, { x: c.inv, y: c.k.slice(0, data.n_curve), cls: 'l-ink' }],
    notes: state.cursor ? [...lamNote, { px: 0.97, py: 0.15, anchor: 'end', cls: 'cursor', text: `*κ̂*_{λ} = ${fmt(kCur)}` }] : [],
  });

  // (b) geometry
  geom.b = panelB(c, kCur);

  // (c) the transform in opacity space
  const aMaxC = niceMax(Math.max(...c.aKlines.filter(Number.isFinite)) * 1.05, 1);
  const marks = Object.entries(c.kMarks).sort((u, v) => u[1] - v[1]);
  const notesC = [];
  let lastX = -1;
  let row = 0;
  for (const [name, kk] of marks) { // label the landmark opacities, staggered when they crowd
    row = (kk - lastX) / K_MAX < 0.2 ? row + 1 : 0; // closer than a label width: next row down
    lastX = kk;
    notesC.push({ x: kk, py: 0.06 + 0.075 * row, anchor: 'middle', text: name === 'V' ? 'V' : `${name} Å` });
  }
  const hl = [];
  if (!c.p.columns && state.f_u > 0 && state.f_u < 1) hl.push({ y: -2.5 * Math.log10(state.f_u), cls: 'l-cap' });
  if (kCur) notesC.push({ x: Math.min(kCur, K_MAX), py: 0.24, anchor: kCur > K_MAX * 0.7 ? 'end' : 'start', cls: 'cursor', text: `  *λ* = ${Math.round(state.cursor)} Å` });
  geom.c = drawPlot($('#plot-c'), {
    xlim: [0, K_MAX], ylim: [0, aMaxC], xlabel: 'opacity *κ̂*', ylabel: '−2.5 log_{10} *T*(*κ̂*) [mag]',
    vlines: [...marks.map(([, kk]) => ({ x: kk, cls: 'v-mark' })), ...(kCur ? [{ x: Math.min(kCur, K_MAX), cls: 'v-cursor' }] : [])],
    hlines: hl,
    series: [{ x: c.kGrid, y: c.aKlines, cls: 'l-cloud' }, { x: c.kGrid, y: c.aKd, cls: 'l-diffuse' }], // blue on top where they coincide
    notes: notesC,
  });

  // (d) per age
  const aMaxD = niceMax(Math.max(...c.aYoung.filter(Number.isFinite)) * 1.04, 1);
  geom.d = drawPlot($('#plot-d'), {
    xlim: INV_LAM_LIM, ylim: [0, aMaxD], xticks: INV_LAM_TICKS, xlabel: LAM_LABEL, ylabel: '*A*_{λ} [mag]',
    vlines: cursorLines(),
    series: [{ x: c.inv, y: c.aYoung, cls: 'l-cloud' }, { x: c.inv, y: c.aOld, cls: 'l-diffuse' }],
    notes: lamNote,
  });

  // (e) the galaxy
  const noDust = !(c.summary.A_V > 1e-6);
  geom.e = drawPlot($('#plot-e'), {
    xlim: INV_LAM_LIM, ylim: [0, yTop], xticks: INV_LAM_TICKS, xlabel: LAM_LABEL, ylabel: '*A*_{λ}/*A*_{V}',
    vlines: cursorLines(),
    series: [
      { x: c.inv, y: c.k.slice(0, data.n_curve), cls: 'l-ref' },
      { x: c.inv, y: c.calz, cls: 'l-calz' },
      ...(noDust ? [] : [{ x: c.inv, y: smooth7(c.summary.curve), cls: 'l-galaxy' }]),
    ],
    notes: [...lamNote, ...(noDust ? [{ px: 0.5, py: 0.5, anchor: 'middle', text: 'no attenuation at V' }] : [])],
  });

  // the readout
  $('#ro-AV').textContent = `${fmt(c.summary.A_V)} mag`;
  $('#ro-S').textContent = fmt(c.summary.S);
  $('#ro-bump').textContent = `${fmt(c.bump)} mag`;
  $('#ro-ebv').textContent = fmt(c.summary.ebvRatio);
  $('#ro-worked').hidden = !c.worked;
  if (c.worked) {
    $('#ro-worked-val').innerHTML = `<i>A</i><sub>V</sub> = ${fmt(c.worked[0])}, `
      + `<i>A</i><sub>FUV</sub>/<i>A</i><sub>V</sub> = ${fmt(c.worked[1] / c.worked[0])}`; // the paper's 0.80 and 1.34
  }
}

function schedule() {
  if (!pending) {
    pending = true;
    requestAnimationFrame(render);
  }
}

// ---------------------------------------------------------------- the linked cursor

function attachCursor() {
  for (const name of ['a', 'd', 'e']) {
    const svg = $(`#plot-${name}`);
    const move = (e) => {
      const g = geom[name];
      if (!g) return;
      const box = svg.getBoundingClientRect();
      const inv = g.xFromPixel(e.clientX - box.left); // 1/lambda under the pointer
      if (inv < 0.95 || inv > 8.05) return; // outside the attenuation-curve grid
      state = { ...state, cursor: 1e4 / Math.min(Math.max(inv, 1), 8) };
      schedule();
    };
    svg.addEventListener('pointermove', move);
    svg.addEventListener('pointerdown', move);
    svg.addEventListener('pointerleave', (e) => {
      if (e.pointerType === 'mouse') { state = { ...state, cursor: null }; schedule(); }
    });
  }
}

// ---------------------------------------------------------------- start

async function main() {
  try {
    const response = await fetch('data.json');
    if (!response.ok) throw new Error(`data.json: HTTP ${response.status}`);
    data = await response.json();
  } catch (err) {
    document.querySelector('.panels').innerHTML = `<p>Could not load the model tables (${err.message}). `
      + 'Serve this folder over HTTP, for example with python3 -m http.server -d web 8000.</p>';
    throw err;
  }
  state = initialState();
  buildControls();
  attachCursor();
  syncControls();
  new ResizeObserver(schedule).observe(document.querySelector('.panels'));
  schedule();
}

main();
