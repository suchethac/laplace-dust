// parametric.js: the "Parametric model" tab (the fiducial model is its default preset).  Two dust layers, each any
// column distribution of families.py with an unobscured fraction, and an age dependence f_esc(t):
//     T(t) = T_d(k) { f_esc(t) + [1 - f_esc(t)] T_bc(k) }.
// Recomputes the chain with core.js on the 300-point grid of the smoothed spectra and redraws the SFH and the five
// panels of Figure 2: (a) effective extinction curve, (b) P(tau_V) of the layers, (c) the transform, (d) A_lambda per
// age, (e) attenuation curves.
import { AGE_DEFAULTS, FAMILIES, LAYER_DEFAULTS, PARAM_SPEC, PRESETS, PRESET_GROUPS, SUB_DEFAULT, T_MAX_YR, defaultSfh, familyMean, layerDensity, layerMoments, layerT, sfhFromUrl, sfhToUrl, sspWeights, withFamily } from './core.js';
import { INV_LIM, INV_TICKS, LAM_LABEL, TAU_LIM, Y_CURVES, drawPlot, drawSfhPanel, kShow, markLines, markNotes, niceMax, sfhControls, slider } from './ui.js';
import { perfLog } from './ui.js';
import * as m from './core.js';

const K_GRID_MAX = 10; // the transform is evaluated to k = 10, as in the Synthetic galaxy tab
const GRAINS = {
  eta: { sym: '<i>η</i>', plain: 'scattering index', min: 0, max: 2, step: 0.01,
    hint: 'Higher: more scattered light returns to the beam; the effective extinction curve steepens in the UV.' },
  f_C: { sym: '<i>f</i><sub>C</sub>', plain: 'small carbonaceous grains', min: 0, max: 1.5, step: 0.01,
    hint: 'Higher: more small carbonaceous grains, a stronger 2175 Å bump.' },
};
const AGE = {
  t_bc: { sym: '<i>t</i><sub>bc</sub>', plain: 'cloud dispersal time', min: 1, max: 30, step: 0.5, unit: 'Myr', scale: 1e6, def: 10,
    hint: 'Longer: stars stay inside their birth clouds for longer.' },
  t_esc: { sym: '<i>t</i><sub>esc</sub>', plain: 'escape timescale', min: 1, max: 100, log: true, unit: 'Myr', def: 10,
    hint: 'Longer: the light leaves the birth clouds more slowly, f_esc = 1 − exp(−t/t_esc).' },
};
const AGE_MODES = [['step', 'step at the dispersal time'], ['smooth', 'smooth escape'], ['none', 'none (one population)']];
const LAYER_NAMES = { d: 'diffuse', bc: 'clouds' };
const SMOOTH_AGES = [1e6, null, 1e9]; // the representative ages of a smooth escape (null: t_esc)

const $ = (sel) => document.querySelector(sel);
const fmt = (v, digits = 2) => (Number.isFinite(v) ? v.toFixed(digits) : 'n/a');
const ageText = (t) => (t < 1e9 ? `${Number((t / 1e6).toPrecision(2))} Myr` : `${Number((t / 1e9).toPrecision(2))} Gyr`);
const close = (a, b) => Math.abs(a - b) <= 1e-9 * Math.max(1, Math.abs(b));

export function createFiducialTab(data, notify = () => {}) {
  const inv = data.inv_lam_um; // 0.3 to 8 per micron, increasing
  const lam = inv.map((x) => 1e4 / x);
  const drawn = inv.map((x) => x >= INV_LIM[0] - 1e-9 && x <= INV_LIM[1] + 1e-9); // points inside the plot range
  const invDrawn = inv.filter((_, j) => drawn[j]);
  const clip = (y) => y.filter((_, j) => drawn[j]);
  const landmarkNames = Object.keys(data.landmarks_A);
  const landmarkLam = landmarkNames.map((n) => data.landmarks_A[n]);
  const f = data.fiducial;
  GRAINS.eta.def = f.eta;
  GRAINS.f_C.def = f.f_C;
  const initial = () => ({ grain: 'MW', eta: f.eta, f_C: f.f_C, ...PRESETS.fiducial.make(), preset: 'fiducial',
    sfh: defaultSfh('constant'), cursor: null, pinned: null });
  let state = initial();
  let geom = {};
  let pending = false;
  let visible = false; // the app shows the tab
  let lastPin = null; // what Pin would freeze now

  function setState(changes) {
    state = { ...state, ...changes };
    sync();
    schedule();
    notify(); // the URL follows the state
  }

  // ------------------------------------------------------------ controls
  const grainSliders = Object.fromEntries(Object.entries(GRAINS).map(([k, p]) => [k,
    slider($(`[data-param="${k}"]`), `in-${k}`, p, (v) => setState({ [k]: v }))]));
  for (const radio of document.querySelectorAll('input[name="grain"]')) {
    radio.addEventListener('change', (e) => setState({ grain: e.target.value }));
  }
  const PARAM_KEYS = [...new Set(Object.values(FAMILIES).flatMap((F) => F.params))];
  const familyOptions = (withNone) => [...(withNone ? [['none', 'none']] : []), ...Object.entries(FAMILIES).map(([v, F]) => [v, F.label])]
    .map(([v, label]) => `<option value="${v}">${label}</option>`).join('');
  const layerSliders = {};
  const subSliders = {};
  for (const layer of ['d', 'bc']) {
    const box = $(`#${layer}-params`);
    const select = $(`#${layer}-family`);
    select.innerHTML = familyOptions(layer === 'bc');
    select.addEventListener('change', () => { // carry the mean column over to the new family where it has one
      const L = state[layer];
      const mean = L.family === 'none' ? familyMean({ ...LAYER_DEFAULTS[layer] }) : familyMean(L);
      setState({ [layer]: withFamily(L, select.value, mean), preset: null });
    });
    layerSliders[layer] = {};
    for (const key of [...PARAM_KEYS, 'f_u']) {
      const node = document.createElement('div');
      node.dataset.key = key;
      box.appendChild(node);
      const spec = { ...PARAM_SPEC[key], def: LAYER_DEFAULTS[layer][key] };
      if (key === 'f_u' && layer === 'bc') spec.plain = 'unobscured fraction (optional extension)';
      layerSliders[layer][key] = slider(node, `in-${layer}-${key}`, spec,
        (v) => setState({ [layer]: { ...state[layer], [key]: v }, preset: null }));
    }
    // an optional second sub-layer inside this layer (independent layers multiply), added only on request
    const subBox = $(`#${layer}-sub`);
    subBox.innerHTML = `<div class="control subhead"><label class="clabel" for="${layer}-subfamily">times a second sub-layer</label>
      <select id="${layer}-subfamily">${familyOptions(false)}</select></div><div class="layerparams" id="${layer}-subparams"></div>
      <button type="button" class="linkbtn" id="${layer}-subremove">remove the sub-layer</button>`;
    $(`#${layer}-addsub`).addEventListener('click', () => setState({ [layer]: { ...state[layer], sub: { ...SUB_DEFAULT } }, preset: null }));
    $(`#${layer}-subremove`).addEventListener('click', () => setState({ [layer]: { ...state[layer], sub: null }, preset: null }));
    $(`#${layer}-subfamily`).addEventListener('change', (e) => {
      const sub = state[layer].sub;
      setState({ [layer]: { ...state[layer], sub: { ...withFamily(sub, e.target.value, familyMean(sub)), f_u: 0 } }, preset: null });
    });
    subSliders[layer] = {};
    for (const key of PARAM_KEYS) {
      const node = document.createElement('div');
      node.dataset.key = key;
      $(`#${layer}-subparams`).appendChild(node);
      subSliders[layer][key] = slider(node, `in-${layer}-sub-${key}`, { ...PARAM_SPEC[key], def: SUB_DEFAULT[key] },
        (v) => setState({ [layer]: { ...state[layer], sub: { ...state[layer].sub, [key]: v } }, preset: null }));
    }
  }
  const modeSelect = $('#age-mode');
  modeSelect.innerHTML = AGE_MODES.map(([v, label]) => `<option value="${v}">${label}</option>`).join('');
  modeSelect.addEventListener('change', () => setState({ age: { ...state.age, mode: modeSelect.value }, preset: null }));
  const ageSliders = Object.fromEntries(Object.entries(AGE).map(([k, p]) => [k,
    slider($(`[data-age="${k}"]`), `in-${k}`, p, (v) => setState({ age: { ...state.age, [k]: v }, preset: null }))]));
  const sfhUI = sfhControls($('#fid-sfh'), 'fid', (c) => setState({ sfh: { ...state.sfh, ...c } }), 'constant');
  $('#presets').innerHTML = PRESET_GROUPS.map(([caption, names]) => `<div class="presetgroup"><span class="presetcaption">${caption}</span>`
    + names.map((n) => `<button type="button" data-preset="${n}" title="${PRESETS[n].title.replace(/"/g, '&quot;')}">${PRESETS[n].label}</button>`).join('')
    + '</div>').join('');
  for (const b of document.querySelectorAll('#tab-fid [data-preset]')) {
    b.addEventListener('click', () => setState({ ...PRESETS[b.dataset.preset].make(), preset: b.dataset.preset }));
  }
  $('#reset').addEventListener('click', () => { state = initial(); setState({}); }); // everything, including the pin
  $('#fid-pin').addEventListener('click', () => setState({ pinned: state.pinned ? null : lastPin }));

  function sync() {
    for (const [k, sl] of Object.entries(grainSliders)) sl.set(state[k]);
    for (const radio of document.querySelectorAll('input[name="grain"]')) radio.checked = radio.value === state.grain;
    for (const layer of ['d', 'bc']) {
      const L = state[layer];
      $(`#${layer}-family`).value = L.family;
      $(`#${layer}-family`).closest('.control').classList.toggle('changed', L.family !== LAYER_DEFAULTS[layer].family);
      const shown = L.family === 'none' ? [] : [...FAMILIES[L.family].params, 'f_u'];
      for (const [key, sl] of Object.entries(layerSliders[layer])) {
        sl.set(L[key]);
        $(`#${layer}-params [data-key="${key}"]`).hidden = !shown.includes(key);
      }
      $(`#${layer}-addsub`).hidden = Boolean(L.sub) || L.family === 'none';
      $(`#${layer}-sub`).hidden = !L.sub || L.family === 'none';
      if (L.sub) {
        $(`#${layer}-subfamily`).value = L.sub.family;
        for (const [key, sl] of Object.entries(subSliders[layer])) {
          sl.set(L.sub[key]);
          $(`#${layer}-subparams [data-key="${key}"]`).hidden = !FAMILIES[L.sub.family].params.includes(key);
        }
      }
    }
    modeSelect.value = state.age.mode;
    modeSelect.closest('.control').classList.toggle('changed', state.age.mode !== AGE_DEFAULTS.mode);
    ageSliders.t_bc.set(state.age.t_bc);
    ageSliders.t_esc.set(state.age.t_esc);
    $('[data-age="t_bc"]').hidden = state.age.mode !== 'step';
    $('[data-age="t_esc"]').hidden = state.age.mode !== 'smooth';
    $('#group-bc').classList.toggle('off', state.age.mode === 'none'); // the clouds play no part
    $('#group-bc').title = state.age.mode === 'none' ? 'Ignored: with no age dependence every star sees only the diffuse dust' : '';
    sfhUI.set(state.sfh);
    for (const b of document.querySelectorAll('#tab-fid [data-preset]')) b.setAttribute('aria-pressed', String(b.dataset.preset === state.preset));
    $('#fid-pin').textContent = state.pinned ? 'Unpin' : 'Pin';
    $('#fid-pin').setAttribute('aria-pressed', String(Boolean(state.pinned)));
  }

  // ------------------------------------------------------------ the chain
  const weightCache = new Map();
  function weights(s) {
    const key = JSON.stringify(s);
    if (!weightCache.has(key)) weightCache.set(key, sspWeights(data.ssp.age_yr, s));
    return weightCache.get(key);
  }

  function compute(s) {
    const grains = data.grains[s.grain];
    const none = s.age.mode === 'none';
    const fesc = (age) => m.escapeFraction(age, s.age.mode, s.age.t_bc, s.age.t_esc * 1e6);
    const both = (kk) => { const a = layerT(kk, s.d); const b = none ? kk.map(() => 1) : layerT(kk, s.bc); return a.map((t, j) => t * b[j]); };
    const k = m.effectiveOpacity(grains, lam, s.eta, s.f_C); // effective opacity on the grid
    const kExt = m.effectiveOpacity(grains, lam, 0, s.f_C); // the extinction curve (eta = 0)
    const kl = m.effectiveOpacity(grains, landmarkLam, s.eta, s.f_C); // at the exact landmark wavelengths
    const kLand = Object.fromEntries(landmarkNames.map((n, i) => [n, kl[i]]));
    const td = layerT(k, s.d);
    const tbc = none ? k.map(() => 1) : layerT(k, s.bc);
    const w = weights(s.sfh);
    const A = m.attenuationOfAges(m.transmissionWithEscape(td, tbc, data.ssp.age_yr, fesc), data.ssp.L_smooth, w);
    const ro = m.readouts(inv, A, kLand, {}, data.ssp.age_yr, data.ssp.L_smooth, w, {
      linesT: both, // the lines form around the youngest stars: both layers (the diffuse layer alone with no clouds)
      inCloud: (age) => (none ? 0 : 1 - fesc(age)),
    });
    const kGrid = Array.from({ length: 201 }, (_, i) => (i * K_GRID_MAX) / 200); // opacity axis of panel (c)
    // the populations drawn in (d) and (e): two groups for a step, three ages for a smooth escape, one without clouds
    const pops = [];
    const tAt = (t1, kk) => { const fe = fesc(t1); const a = layerT(kk, s.d); const b = none ? kk.map(() => 1) : layerT(kk, s.bc); return a.map((v, j) => v * (fe + (1 - fe) * b[j])); };
    if (none) pops.push({ label: 'all stars', T: td, TV: layerT([1], s.d)[0], cls: 'old' });
    else if (s.age.mode === 'step') {
      pops.push({ label: `younger than ${ageText(s.age.t_bc)}`, T: td.map((t, j) => t * tbc[j]), TV: both([1])[0], cls: 'young' });
      pops.push({ label: 'older', T: td, TV: layerT([1], s.d)[0], cls: 'old' });
    } else {
      SMOOTH_AGES.forEach((t0, i) => {
        const t1 = t0 ?? s.age.t_esc * 1e6;
        pops.push({ label: ageText(t1), T: tAt(t1, k), TV: tAt(t1, [1])[0], cls: ['young', 'mid', 'old'][i] });
      });
    }
    for (const p of pops) {
      p.A = m.attenuation(p.T);
      p.curve = p.A.map((a) => a / m.attenuation([p.TV])[0]); // A_lambda / A_V of this population
    }
    return {
      k, kExt, kLand, grains, ro, A, w, pops, fesc,
      curve: A.map((a) => a / ro.A_V), // A_lambda / A_V of the galaxy
      kGrid,
      aKd: m.attenuation(layerT(kGrid, s.d)), // panel (c), outside the clouds
      aKlines: m.attenuation(both(kGrid)), // panel (c), inside them
      calz: m.calzetti2000(lam),
      worked: s.d.family === 'two' ? m.attenuation(layerT([1, 3], s.d)) : null, // the worked example at k = 1 and 3
    };
  }

  // ------------------------------------------------------------ caches
  // Moving the cursor or pinning changes no number: the chain and the densities (some by numerical inversion) are
  // computed once per parameter set and reused, so a cursor move only redraws.
  let lastChain = { key: null, value: null };
  function chain(s) {
    const key = JSON.stringify({ ...s, cursor: null, pinned: null, preset: null });
    if (lastChain.key !== key) lastChain = { key, value: compute(s) };
    return lastChain.value;
  }
  const densityCache = new Map();
  function density(layer, x) {
    const key = JSON.stringify(layer);
    if (!densityCache.has(key)) {
      if (densityCache.size > 50) densityCache.clear();
      densityCache.set(key, layerDensity(layer, x));
    }
    return densityCache.get(key);
  }

  // ------------------------------------------------------------ panels
  function panelB(c, kCur) {
    const s = state;
    const tauMax = TAU_LIM[1];
    const x = Array.from({ length: 961 }, (_, i) => (i * tauMax) / 960);
    const series = [];
    const stems = [];
    const notes = [];
    let peak = 0.5;
    const layers = s.age.mode === 'none' || s.bc.family === 'none' ? ['d'] : ['d', 'bc'];
    const texts = [];
    const narrow = $('#fb').clientWidth < 280; // the notes would reach the tick labels on one line
    for (const layer of layers) {
      const { y, stems: st, numerical, note } = density(s[layer], x);
      const cls = layer === 'd' ? 'l-layer-d' : 'l-layer-bc';
      if (y) {
        series.push({ x, y, cls: numerical ? `${cls} numerical` : cls });
        peak = Math.max(peak, ...y.filter((v, i) => x[i] > 0.06 && Number.isFinite(v)));
      }
      for (const stem of st) {
        stems.push({ x: stem.x, height: stem.height, cls });
        peak = Math.max(peak, stem.height);
      }
      const mo = layerMoments(s[layer]); // each layer's mean column and variance-to-mean ratio
      const name = LAYER_NAMES[layer];
      if (!Number.isFinite(mo.mean)) texts.push([layer, narrow ? `${name}: infinite mean` : `${name}: mean and variance infinite`]);
      else if (narrow) texts.push([layer, `${name}: ⟨*τ*⟩ = ${fmt(mo.mean)}`], [layer, `var/mean = ${fmt(mo.vmr)}`]); // two short lines
      else texts.push([layer, `${name}: ⟨*τ*⟩ = ${fmt(mo.mean)}, var/mean = ${fmt(mo.vmr)}`]);
      if (numerical) texts.push([layer, narrow ? 'dashed: numerical' : 'dashed: density by numerical inversion']);
      if (note) texts.push([layer, note]);
    }
    const yMax = Math.min(niceMax(peak * 1.08, 1), 8); // very narrow distributions run off the top
    if (layers.length === 1) texts.push(['bc', 'no birth clouds']);
    texts.forEach(([layer, text], i) => notes.push({ px: 0.97, py: 0.08 + 0.08 * i, anchor: 'end', cls: layer === 'd' ? 'layer-d' : 'layer-bc', text }));
    const bands = [];
    if (kCur) {
      const edge = 1 / kCur; // columns thinner than one optical depth at this wavelength
      bands.push({ from: 0, to: Math.min(edge, tauMax), cls: 'band-cursor' });
      notes.push({ x: Math.min(edge, tauMax), py: Math.max(0.3, 0.1 + 0.08 * texts.length), text: `  *τ*_{V} < 1/*κ̂*_{λ} = ${fmt(edge)}  `, cls: 'cursor', anchor: edge > tauMax * 0.55 ? 'end' : 'start' });
    }
    return drawPlot($('#fb'), {
      xlim: [-0.2, tauMax], ylim: [0, yMax], xticks: [0, 2, 4, 6, 8],
      xlabel: 'V-band optical depth *τ*_{V}', ylabel: '*P*(*τ*_{V})', bands, series, stems, notes,
    });
  }

  function panelS(c) { // the star formation history, with t_bc or the escape fraction
    $('#ro-young1500').textContent = fmt(c.ro.young1500);
    $('#ro-youngV').textContent = fmt(c.ro.youngV);
    const opts = { xlim: [6, Math.log10(T_MAX_YR)] };
    if (state.age.mode === 'step') opts.tbc = Math.log10(state.age.t_bc);
    if (state.age.mode === 'smooth') opts.fesc = c.fesc; // shaded where the light is still in the clouds
    return drawSfhPanel($('#fs'), state.sfh, opts);
  }

  function legend(id, items) { // [cls, label] pairs
    $(id).innerHTML = items.map(([cls, label]) => `<span><i class="sw ${cls}"></i>${label}</span>`).join('');
  }

  function render() { // timed for the performance check (window.__perf, see ui.js)
    const t0 = performance.now();
    renderNow();
    perfLog('fid', performance.now() - t0);
  }

  function renderNow() {
    pending = false;
    if (!visible) return;
    const c = chain(state);
    const kCur = state.cursor ? m.effectiveOpacity(c.grains, state.cursor, state.eta, state.f_C) : null;
    const lamLines = state.cursor ? [{ x: 1e4 / state.cursor, cls: 'v-cursor' }] : [];
    const yTop = Math.max(Y_CURVES, niceMax(Math.max(...clip(c.k), ...clip(c.kExt)) * 1.04)); // as the other tab
    const lamNote = state.cursor ? [{ px: 0.97, py: 0.94, anchor: 'end', cls: 'cursor', text: `*λ* = ${Math.round(state.cursor)} Å` }] : [];
    const kTop = kShow(c.k, inv); // opacity range of (c), by the same rule as the other tab
    const none = state.age.mode === 'none';

    geom.s = panelS(c);

    geom.a = drawPlot($('#fa'), { // (a) the effective extinction curve, with the extinction curve (eta = 0)
      xlim: INV_LIM, ylim: [0, yTop], xticks: INV_TICKS, xlabel: LAM_LABEL, ylabel: '*κ̂*_{λ} = *κ*_{λ}/*κ*_{V}',
      vlines: [...markLines(), ...lamLines],
      series: [{ x: invDrawn, y: clip(c.kExt), cls: 'l-ext' }, { x: invDrawn, y: clip(c.k), cls: 'l-ink' }],
      notes: [...markNotes(), ...lamNote],
    });

    geom.b = panelB(c, kCur); // (b) the columns of the layers

    // (c) the transform as attenuation outside and inside the clouds, with the opacities of the marked wavelengths
    const inRange = c.kGrid.map((k) => k <= kTop);
    const aMaxC = niceMax(Math.max(...(none ? c.aKd : c.aKlines).filter((v, i) => inRange[i] && Number.isFinite(v))) * 1.05, 1);
    const hl = [];
    if (state.d.f_u > 0 && state.d.f_u < 1) hl.push({ y: -2.5 * Math.log10(state.d.f_u), cls: 'l-cap' });
    geom.c = drawPlot($('#fc'), {
      xlim: [0, kTop], ylim: [0, aMaxC], xlabel: 'opacity *κ̂*', ylabel: '−2.5 log_{10} *T*(*κ̂*) [mag]',
      vlines: [...markLines().map((v) => ({ ...v, x: m.interp(v.x, inv, c.k) })), ...(kCur ? [{ x: Math.min(kCur, kTop), cls: 'v-cursor' }] : [])],
      hlines: hl,
      series: [...(none ? [] : [{ x: c.kGrid, y: c.aKlines, cls: 'l-young-solid' }]), { x: c.kGrid, y: c.aKd, cls: 'l-old-solid' }],
    });
    legend('#leg-c', [['old', none ? 'all stars, <i>T</i><sub>d</sub>' : 'outside clouds, <i>T</i><sub>d</sub>'],
      ...(none ? [] : [['young', 'inside, <i>T</i><sub>d</sub><i>T</i><sub>bc</sub>']]), ['cap', 'cap']]);

    const aMaxD = niceMax(Math.max(...c.pops.flatMap((p) => clip(p.A)).filter(Number.isFinite)) * 1.04, 1); // (d) per age
    geom.d = drawPlot($('#fd'), {
      xlim: INV_LIM, ylim: [0, aMaxD], xticks: INV_TICKS, xlabel: LAM_LABEL, ylabel: '*A*_{λ} [mag]',
      vlines: [...markLines(), ...lamLines],
      series: c.pops.map((p) => ({ x: invDrawn, y: clip(p.A), cls: `l-${p.cls}-solid` })),
      notes: lamNote,
    });
    legend('#leg-d', c.pops.map((p) => [p.cls, p.label]));

    // (e) attenuation curves: the galaxy, the populations, the effective extinction curve, Calzetti, the pin
    const noDust = !(c.ro.A_V > 1e-6);
    lastPin = noDust ? null : { y: clip(c.curve), A_V: c.ro.A_V, S: c.ro.S };
    const pin = state.pinned;
    geom.e = drawPlot($('#fe'), {
      xlim: INV_LIM, ylim: [0, yTop], xticks: INV_TICKS, xlabel: LAM_LABEL, ylabel: '*A*_{λ}/*A*_{V}',
      vlines: [...markLines(), ...lamLines],
      series: [
        { x: invDrawn, y: clip(c.k), cls: 'l-ext' },
        { x: invDrawn, y: clip(c.calz), cls: 'l-calz' },
        ...(c.pops.length > 1 ? c.pops.map((p) => ({ x: invDrawn, y: clip(p.curve), cls: `l-${p.cls}` })) : []),
        ...(pin ? [{ x: invDrawn, y: pin.y, cls: 'l-pin' }] : []),
        ...(noDust ? [] : [{ x: invDrawn, y: clip(c.curve), cls: 'l-galaxy' }]),
      ],
      notes: [...lamNote,
        ...(pin ? [{ px: 0.03, py: 0.08, cls: 'pin', text: `pinned: *A*_{V} = ${fmt(pin.A_V)}, *S* = ${fmt(pin.S)}` }] : []),
        ...(noDust ? [{ px: 0.5, py: 0.5, anchor: 'middle', text: 'no attenuation at V' }] : [])],
    });
    legend('#leg-e', [['ink thick', 'galaxy'], ...(c.pops.length > 1 ? c.pops.map((p) => [`${p.cls} dashed`, p.label.replace('younger than', '<')]) : []),
      ['ext', 'extinction'], ['calz', 'Calzetti']]);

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
    for (const [k, p] of Object.entries(GRAINS)) if (!close(state[k], p.def)) out[k] = Number(state[k].toPrecision(4));
    if (state.grain !== 'MW') out.grain = state.grain;
    for (const layer of ['d', 'bc']) {
      const L = state[layer];
      const D = LAYER_DEFAULTS[layer];
      if (L.family !== D.family) out[`${layer}_family`] = L.family;
      for (const key of Object.keys(PARAM_SPEC)) if (!close(L[key], D[key])) out[`${layer}_${key}`] = Number(L[key].toPrecision(4));
      if (L.sub) {
        out[`${layer}_sub_family`] = L.sub.family;
        for (const key of FAMILIES[L.sub.family].params) out[`${layer}_sub_${key}`] = Number(L.sub[key].toPrecision(4));
      }
    }
    if (state.age.mode !== AGE_DEFAULTS.mode) out.age = state.age.mode;
    if (!close(state.age.t_bc, AGE_DEFAULTS.t_bc)) out.t_bc = Number((state.age.t_bc / 1e6).toPrecision(4));
    if (!close(state.age.t_esc, AGE_DEFAULTS.t_esc)) out.t_esc = Number(state.age.t_esc.toPrecision(4));
    return { ...out, ...sfhToUrl(state.sfh, 'constant') };
  }

  function applyUrl(q) { // unknown or out-of-range values keep their defaults
    const next = initial();
    const ok = (v, p) => v !== undefined && Number.isFinite(Number(v)) && Number(v) >= p.min && Number(v) <= p.max;
    for (const [k, p] of Object.entries(GRAINS)) if (ok(q[k], p)) next[k] = Number(q[k]);
    if (data.grains[q.grain]) next.grain = q.grain;
    for (const layer of ['d', 'bc']) {
      const L = { ...next[layer] };
      const fam = q[`${layer}_family`];
      if (FAMILIES[fam] || (layer === 'bc' && fam === 'none')) L.family = fam;
      for (const [key, p] of Object.entries(PARAM_SPEC)) if (ok(q[`${layer}_${key}`], p)) L[key] = Number(q[`${layer}_${key}`]);
      if (FAMILIES[q[`${layer}_sub_family`]]) {
        L.sub = { ...SUB_DEFAULT, family: q[`${layer}_sub_family`] };
        for (const [key, p] of Object.entries(PARAM_SPEC)) if (ok(q[`${layer}_sub_${key}`], p)) L.sub[key] = Number(q[`${layer}_sub_${key}`]);
      }
      next[layer] = L;
    }
    if (AGE_MODES.some(([v]) => v === q.age)) next.age = { ...next.age, mode: q.age };
    if (ok(q.t_bc, AGE.t_bc)) next.age = { ...next.age, t_bc: Number(q.t_bc) * 1e6 };
    if (ok(q.t_esc, AGE.t_esc)) next.age = { ...next.age, t_esc: Number(q.t_esc) };
    next.sfh = sfhFromUrl(q, 'constant');
    const geometryKeys = Object.keys(q).filter((k) => !['eta', 'f_C', 'grain'].includes(k) && !k.startsWith('sfh') && !(k in next.sfh));
    next.preset = geometryKeys.length ? null : 'fiducial';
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
