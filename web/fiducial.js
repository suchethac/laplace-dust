// fiducial.js: the "Fiducial model" tab, laid out like the Synthetic galaxy tab.  Holds its parameters, recomputes the
// chain with model.js on the 300-point grid of the smoothed spectra, and redraws the SFH and the five panels of the
// Figure 2 chain: (a) effective extinction curve, (b) P(tau_V) of the two layers, (c) the transform, (d) A_lambda of
// younger and older stars, (e) attenuation curves.
import * as m from './model.js';
import { drawPlot, niceMax } from './plot.js';
import { fmtParam, sfhControls, slider } from './controls.js';
import { T_MAX_YR, defaultSfh, sfhFromUrl, sfhToUrl, sspWeights } from './sfh.js';
import { drawSfhPanel } from './sfh_panel.js';
import { INV_LIM, INV_TICKS, LAM_LABEL, TAU_LIM, Y_CURVES, kShow, markLines, markNotes } from './axes.js';

const K_GRID_MAX = 10; // the transform is evaluated to k = 10, as in the Synthetic galaxy tab
const HALF_COLUMNS = { tau: [0.1, 3.0], weights: [0.5, 0.5] }; // the worked example of Section 2: equal light at two columns

// The sliders: the paper's symbol, a plain name, the range, and what raising it does (defaults come from data.json).
const PARAMS = {
  eta: { sym: '<i>η</i>', plain: 'scattering index', min: 0, max: 2, step: 0.01,
    hint: 'Higher: more scattered light returns to the beam; the effective extinction curve steepens in the UV.' },
  f_C: { sym: '<i>f</i><sub>C</sub>', plain: 'small carbonaceous grains', min: 0, max: 1.5, step: 0.01,
    hint: 'Higher: more small carbonaceous grains, a stronger 2175 Å bump.' },
  tau_d: { sym: '⟨<i>τ</i><sub>V</sub>⟩<sub>d</sub>', plain: 'mean diffuse column', min: 0.01, max: 3, step: 0.01, gamma: true,
    hint: 'Higher: more diffuse dust in front of every star.' },
  theta_d: { sym: '<i>θ</i><sub>d</sub>', plain: 'diffuse clumpiness', min: 0.01, max: 10, log: true, gamma: true,
    hint: 'Higher: the diffuse columns spread out, with more thin and more thick sightlines at the same mean.' },
  f_u: { sym: '<i>f</i><sub>u</sub>', plain: 'unobscured fraction', min: 0, max: 1, step: 0.01, gamma: true,
    hint: 'Higher: more light leaves with no diffuse dust in front of it.' },
  tau_bc: { sym: '⟨<i>τ</i><sub>V</sub>⟩<sub>bc</sub>', plain: 'mean cloud column', min: 0, max: 5, step: 0.01,
    hint: 'Higher: thicker birth clouds around the young stars.' },
  theta_bc: { sym: '<i>θ</i><sub>bc</sub>', plain: 'cloud clumpiness', min: 0.01, max: 10, log: true,
    hint: 'Higher: the birth-cloud columns spread out, so some young stars are nearly clear.' },
  t_bc: { sym: '<i>t</i><sub>bc</sub>', plain: 'cloud dispersal time', min: 1, max: 30, step: 0.5, unit: 'Myr', scale: 1e6,
    hint: 'Longer: stars stay inside their birth clouds for longer.' },
};

const $ = (sel) => document.querySelector(sel);
const fmt = (v, digits = 2) => (Number.isFinite(v) ? v.toFixed(digits) : 'n/a');

// log Gamma(x) by the Lanczos approximation, for the gamma density of panel (b).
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

export function createFiducialTab(data, notify = () => {}) {
  const inv = data.inv_lam_um; // 0.3 to 8 per micron, increasing
  const lam = inv.map((x) => 1e4 / x);
  const drawn = inv.map((x) => x >= INV_LIM[0] - 1e-9 && x <= INV_LIM[1] + 1e-9); // points inside the plot range
  const invDrawn = inv.filter((_, j) => drawn[j]);
  const clip = (y) => y.filter((_, j) => drawn[j]);
  const landmarkNames = Object.keys(data.landmarks_A);
  const landmarkLam = landmarkNames.map((n) => data.landmarks_A[n]);
  const f = data.fiducial;
  const geometry = () => ({ tau_d: f.tau_d, theta_d: f.theta_d, f_u: f.f_u, tau_bc: f.tau_bc, theta_bc: f.theta_bc, t_bc: f.t_bc });
  const initial = () => ({ grain: 'MW', eta: f.eta, f_C: f.f_C, ...geometry(), columns: null, preset: 'fiducial',
    sfh: defaultSfh('constant'), cursor: null, pinned: null });
  const PRESETS = { // each returns the new state from the current one
    fiducial: (s) => ({ ...s, grain: 'MW', eta: f.eta, f_C: f.f_C, ...geometry(), columns: null }),
    screen: (s) => ({ ...s, ...geometry(), theta_d: 0.01, f_u: 0, tau_bc: 0, columns: null }),
    cf: (s) => ({ ...s, ...geometry(), tau_d: 0.3, theta_d: 0.01, f_u: 0, tau_bc: 0.7, theta_bc: 0.01, t_bc: 1e7, columns: null }),
    clumpy: (s) => ({ ...s, ...geometry(), theta_d: 3, columns: null }),
    half: (s) => ({ ...s, ...geometry(), f_u: 0, tau_bc: 0, columns: HALF_COLUMNS }),
  };
  for (const [k, p] of Object.entries(PARAMS)) p.def = f[k] / (p.scale || 1); // the paper's fiducial values
  let state = initial();
  let geom = {};
  let pending = false;
  let visible = false; // the app shows the tab
  const sliders = {};

  function setState(changes) {
    state = { ...state, ...changes };
    sync();
    schedule();
    notify(); // the URL follows the state
  }

  // ------------------------------------------------------------ controls
  for (const node of document.querySelectorAll('#tab-fid [data-param]')) {
    const name = node.dataset.param;
    sliders[name] = slider(node, `in-${name}`, PARAMS[name], (v) => setState({ [name]: v, preset: state.columns ? 'half' : null }));
  }
  for (const radio of document.querySelectorAll('input[name="grain"]')) {
    radio.addEventListener('change', (e) => setState({ grain: e.target.value, preset: state.columns ? 'half' : null }));
  }
  const sfhUI = sfhControls($('#fid-sfh'), 'fid', (c) => setState({ sfh: { ...state.sfh, ...c } }), 'constant');
  for (const b of document.querySelectorAll('#tab-fid [data-preset]')) {
    b.addEventListener('click', () => {
      state = PRESETS[b.dataset.preset](state);
      setState({ preset: b.dataset.preset });
    });
  }
  $('#reset').addEventListener('click', () => { state = initial(); setState({}); }); // everything, including the pin
  $('#fid-pin').addEventListener('click', () => setState({ pinned: state.pinned ? null : lastPin }));

  function sync() {
    for (const [name, p] of Object.entries(PARAMS)) sliders[name].set(state[name], Boolean(state.columns && p.gamma));
    for (const radio of document.querySelectorAll('input[name="grain"]')) radio.checked = radio.value === state.grain;
    sfhUI.set(state.sfh);
    for (const b of document.querySelectorAll('#tab-fid [data-preset]')) b.setAttribute('aria-pressed', String(b.dataset.preset === state.preset));
    $('#fid-pin').textContent = state.pinned ? 'Unpin' : 'Pin';
    $('#fid-pin').setAttribute('aria-pressed', String(Boolean(state.pinned)));
  }

  // ------------------------------------------------------------ the chain
  let lastPin = null; // what Pin would freeze now
  const weightCache = new Map();
  function weights(s) {
    const key = JSON.stringify(s);
    if (!weightCache.has(key)) weightCache.set(key, sspWeights(data.ssp.age_yr, s));
    return weightCache.get(key);
  }

  function compute(s) {
    const grains = data.grains[s.grain];
    const p = { tau_d: s.tau_d, theta_d: s.theta_d, f_u: s.f_u, tau_bc: s.tau_bc, theta_bc: s.theta_bc, t_bc: s.t_bc };
    if (s.columns) p.columns = s.columns; // the worked example replaces the gamma layer
    const k = m.effectiveOpacity(grains, lam, s.eta, s.f_C); // effective opacity on the grid
    const kExt = m.effectiveOpacity(grains, lam, 0, s.f_C); // the extinction curve (eta = 0)
    const kl = m.effectiveOpacity(grains, landmarkLam, s.eta, s.f_C); // at the exact landmark wavelengths
    const kLand = Object.fromEntries(landmarkNames.map((n, i) => [n, kl[i]]));
    const w = weights(s.sfh);
    const A = m.galaxyAttenuation(k, data.ssp.age_yr, data.ssp.L_smooth, w, p);
    const ro = m.readouts(inv, A, kLand, p, data.ssp.age_yr, data.ssp.L_smooth, w);
    const td = m.transmissionDiffuse(k, p);
    const lines = m.transmissionLines(k, p);
    const kGrid = Array.from({ length: 201 }, (_, i) => (i * K_GRID_MAX) / 200); // opacity axis of panel (c)
    const [aYoungV, aOldV] = [m.attenuation(m.transmissionLines([1], p))[0], m.attenuation(m.transmissionDiffuse([1], p))[0]];
    return {
      p, k, kExt, kLand, grains, ro, A,
      curve: A.map((a) => a / ro.A_V), // A_lambda / A_V
      aYoung: m.attenuation(lines), // stars younger than t_bc
      aOld: m.attenuation(td), // older stars
      youngCurve: m.attenuation(lines).map((a) => a / aYoungV), // A_lambda / A_V of the stars younger than t_bc
      oldCurve: m.attenuation(td).map((a) => a / aOldV), // and of the older stars
      kGrid,
      aKd: m.attenuation(m.transmissionDiffuse(kGrid, p)), // panel (c), diffuse layer
      aKlines: m.attenuation(m.transmissionLines(kGrid, p)), // panel (c), both layers
      calz: m.calzetti2000(lam),
      worked: p.columns ? m.attenuation(m.laplaceNumeric([1, 3], p.columns.tau, p.columns.weights)) : null,
    };
  }

  // ------------------------------------------------------------ panels
  function panelB(c, kCur) {
    const s = state;
    const TAU_MAX = TAU_LIM[1];
    const x = Array.from({ length: 961 }, (_, i) => (i * TAU_MAX) / 960);
    const series = [];
    const stems = [];
    const notes = [];
    let peak = 0.5;
    let stemLabel = null; // height of the unobscured stem, if any
    if (c.p.columns) { // the custom distribution: point masses
      c.p.columns.tau.forEach((t, i) => {
        stems.push({ x: t, height: c.p.columns.weights[i], cls: 'l-layer-d' });
        notes.push({ x: t + 0.12, y: c.p.columns.weights[i] * 0.92, text: `${c.p.columns.weights[i]} of the light`, cls: 'layer-d' });
      });
      peak = 1;
    } else {
      const d = gammaDensity(x, s.tau_d, s.theta_d, 1 - s.f_u); // the obscured light, (1 - f_u) of the total
      series.push({ x, y: d, cls: 'l-layer-d' });
      peak = Math.max(peak, ...d.filter((v, i) => x[i] > 0.06 && Number.isFinite(v)));
      if (s.f_u > 0) {
        stems.push({ x: 0, height: s.f_u, cls: 'l-layer-d' });
        stemLabel = s.f_u;
        peak = Math.max(peak, s.f_u);
      }
    }
    if (s.tau_bc > 0) {
      const d = gammaDensity(x, s.tau_bc, s.theta_bc, 1);
      series.push({ x, y: d, cls: 'l-layer-bc' });
      peak = Math.max(peak, ...d.filter((v, i) => x[i] > 0.06 && Number.isFinite(v)));
    } else {
      notes.push({ px: 0.97, py: 0.1, text: 'no birth clouds', cls: 'layer-bc', anchor: 'end' });
    }
    const yMax = Math.min(niceMax(peak * 1.08, 1), 8); // very narrow distributions run off the top
    if (stemLabel !== null) { // the label sits just above the arrow head, clear of the distributions
      notes.push({ x: -0.15, y: Math.min(stemLabel, yMax * 0.86) + yMax * 0.06, text: `*f*_{u} = ${fmtParam(stemLabel)}`, cls: 'layer-d' });
    }
    const bands = [];
    if (kCur) {
      const edge = 1 / kCur; // columns thinner than one optical depth at this wavelength
      bands.push({ from: 0, to: Math.min(edge, TAU_MAX), cls: 'band-cursor' });
      notes.push({ x: Math.min(edge, TAU_MAX), y: yMax * 0.9, text: `  *τ*_{V} < 1/*κ̂*_{λ} = ${fmt(edge)}  `, cls: 'cursor', anchor: edge > TAU_MAX * 0.55 ? 'end' : 'start' });
    }
    return drawPlot($('#fb'), {
      xlim: [-0.2, TAU_MAX], ylim: [0, yMax], xticks: [0, 2, 4, 6, 8],
      xlabel: 'V-band optical depth *τ*_{V}', ylabel: '*P*(*τ*_{V})', bands, series, stems, notes,
    });
  }

  function panelS(c) { // the star formation history, with t_bc
    $('#ro-young1500').textContent = fmt(c.ro.young1500);
    $('#ro-youngV').textContent = fmt(c.ro.youngV);
    return drawSfhPanel($('#fs'), state.sfh, { xlim: [6, Math.log10(T_MAX_YR)], tbc: Math.log10(state.t_bc) });
  }

  function render() {
    pending = false;
    if (!visible) return;
    const c = compute(state);
    const kCur = state.cursor ? m.effectiveOpacity(c.grains, state.cursor, state.eta, state.f_C) : null;
    const lamLines = state.cursor ? [{ x: 1e4 / state.cursor, cls: 'v-cursor' }] : [];
    const yTop = Math.max(Y_CURVES, niceMax(Math.max(...clip(c.k), ...clip(c.kExt)) * 1.04)); // as the other tab
    const lamNote = state.cursor ? [{ px: 0.97, py: 0.94, anchor: 'end', cls: 'cursor', text: `*λ* = ${Math.round(state.cursor)} Å` }] : [];
    const kTop = kShow(c.k, inv); // opacity range of (c), by the same rule as the other tab

    geom.s = panelS(c);

    geom.a = drawPlot($('#fa'), { // (a) the effective extinction curve, with the extinction curve (eta = 0)
      xlim: INV_LIM, ylim: [0, yTop], xticks: INV_TICKS, xlabel: LAM_LABEL, ylabel: '*κ̂*_{λ} = *κ*_{λ}/*κ*_{V}',
      vlines: [...markLines(), ...lamLines],
      series: [{ x: invDrawn, y: clip(c.kExt), cls: 'l-ext' }, { x: invDrawn, y: clip(c.k), cls: 'l-ink' }],
      notes: [...markNotes(), ...lamNote],
    });

    geom.b = panelB(c, kCur); // (b) the columns of the two layers

    // (c) the transform as attenuation for older and younger stars, with the opacities of the marked wavelengths
    const inRange = c.kGrid.map((k) => k <= kTop);
    const aMaxC = niceMax(Math.max(...c.aKlines.filter((v, i) => inRange[i] && Number.isFinite(v))) * 1.05, 1);
    const hl = [];
    if (!c.p.columns && state.f_u > 0 && state.f_u < 1) hl.push({ y: -2.5 * Math.log10(state.f_u), cls: 'l-cap' });
    geom.c = drawPlot($('#fc'), {
      xlim: [0, kTop], ylim: [0, aMaxC], xlabel: 'opacity *κ̂*', ylabel: '−2.5 log_{10} *T*(*κ̂*) [mag]',
      vlines: [...markLines().map((v) => ({ ...v, x: m.interp(v.x, inv, c.k) })), ...(kCur ? [{ x: Math.min(kCur, kTop), cls: 'v-cursor' }] : [])],
      hlines: hl,
      series: [{ x: c.kGrid, y: c.aKlines, cls: 'l-young-solid' }, { x: c.kGrid, y: c.aKd, cls: 'l-old-solid' }], // what young and old stars see
    });

    const aMaxD = niceMax(Math.max(...clip(c.aYoung).filter(Number.isFinite)) * 1.04, 1); // (d) per age group
    geom.d = drawPlot($('#fd'), {
      xlim: INV_LIM, ylim: [0, aMaxD], xticks: INV_TICKS, xlabel: LAM_LABEL, ylabel: '*A*_{λ} [mag]',
      vlines: [...markLines(), ...lamLines],
      series: [{ x: invDrawn, y: clip(c.aYoung), cls: 'l-young-solid' }, { x: invDrawn, y: clip(c.aOld), cls: 'l-old-solid' }],
      notes: lamNote,
    });

    // (e) attenuation curves: the galaxy, the two age groups, the effective extinction curve, Calzetti, the pin
    const noDust = !(c.ro.A_V > 1e-6);
    lastPin = noDust ? null : { y: clip(c.curve), A_V: c.ro.A_V, S: c.ro.S };
    const pin = state.pinned;
    geom.e = drawPlot($('#fe'), {
      xlim: INV_LIM, ylim: [0, yTop], xticks: INV_TICKS, xlabel: LAM_LABEL, ylabel: '*A*_{λ}/*A*_{V}',
      vlines: [...markLines(), ...lamLines],
      series: [
        { x: invDrawn, y: clip(c.k), cls: 'l-ext' },
        { x: invDrawn, y: clip(c.calz), cls: 'l-calz' },
        ...(state.tau_bc > 0 ? [{ x: invDrawn, y: clip(c.youngCurve), cls: 'l-young' }] : []),
        { x: invDrawn, y: clip(c.oldCurve), cls: 'l-old' },
        ...(pin ? [{ x: invDrawn, y: pin.y, cls: 'l-pin' }] : []),
        ...(noDust ? [] : [{ x: invDrawn, y: clip(c.curve), cls: 'l-galaxy' }]),
      ],
      notes: [...lamNote,
        ...(pin ? [{ px: 0.03, py: 0.08, cls: 'pin', text: `pinned: *A*_{V} = ${fmt(pin.A_V)}, *S* = ${fmt(pin.S)}` }] : []),
        ...(noDust ? [{ px: 0.5, py: 0.5, anchor: 'middle', text: 'no attenuation at V' }] : [])],
    });

    $('#ro-AV').textContent = `${fmt(c.ro.A_V)} mag`;
    $('#ro-S').textContent = fmt(c.ro.S);
    $('#ro-bump').textContent = `${fmt(c.ro.bump)} mag`;
    $('#ro-ebv').textContent = fmt(c.ro.ebvRatio);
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

  // ------------------------------------------------------------ the linked cursor
  for (const name of ['a', 'd', 'e']) {
    const svg = $(`#f${name}`);
    const move = (e) => {
      const g = geom[name];
      if (!g) return;
      const box = svg.getBoundingClientRect();
      const x = g.xFromPixel(e.clientX - box.left); // 1/lambda under the pointer
      if (x < INV_LIM[0] - 0.05 || x > INV_LIM[1] + 0.05) return; // outside the drawn grid
      state = { ...state, cursor: 1e4 / Math.min(Math.max(x, INV_LIM[0]), INV_LIM[1]) };
      schedule();
    };
    svg.addEventListener('pointermove', move);
    svg.addEventListener('pointerdown', move);
    svg.addEventListener('pointerleave', (e) => {
      if (e.pointerType === 'mouse') { state = { ...state, cursor: null }; schedule(); }
    });
  }

  // ------------------------------------------------------------ the state in the URL
  function urlState() { // what differs from the defaults, in the units shown
    const out = {};
    for (const [k, p] of Object.entries(PARAMS)) {
      const shown = state[k] / (p.scale || 1);
      if (Math.abs(shown - p.def) > 1e-9 * Math.max(1, Math.abs(p.def))) out[k] = Number(shown.toPrecision(4));
    }
    if (state.grain !== 'MW') out.grain = state.grain;
    if (state.columns) out.half = 1;
    return { ...out, ...sfhToUrl(state.sfh, 'constant') };
  }

  function applyUrl(q) { // unknown or out-of-range values keep their defaults
    const next = initial();
    for (const [k, p] of Object.entries(PARAMS)) {
      const v = Number(q[k]);
      if (q[k] !== undefined && Number.isFinite(v) && v >= p.min && v <= p.max) next[k] = v * (p.scale || 1);
    }
    if (data.grains[q.grain]) next.grain = q.grain;
    if (q.half === '1') Object.assign(next, { f_u: 0, tau_bc: 0, columns: HALF_COLUMNS });
    next.sfh = sfhFromUrl(q, 'constant');
    next.preset = Object.keys(q).length ? (next.columns ? 'half' : null) : 'fiducial';
    state = next;
    sync();
    schedule();
  }

  sync();
  return {
    schedule, urlState, applyUrl,
    show(on) { visible = on; if (on) schedule(); },
  };
}
