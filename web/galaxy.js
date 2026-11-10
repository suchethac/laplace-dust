// galaxy.js: the "Synthetic galaxy" tab: the synthetic galaxy of the paper's Figures 1 (maps) and 2 (panels a to e),
// from its particle columns with no parametric model.  At the paper's build parameters the panels use all 160,000
// particles (galaxy.json); when a build parameter moves, the columns of 20,000 of them are rebuilt from their stored
// ingredients (galaxy_core.js) and P(tau_V | t), T(k, t), A_lambda(t) and the attenuation curves follow.
import { binWeights, defaultSfh, sfhFromUrl, sfhToUrl } from './core.js';
import { AGE_TICKS, FUV_INV, INV_LIM, INV_TICKS, LAM_LABEL, MARKS, TAU_LIM, V_INV, Y_CURVES, activeTheme, colormap, drawPlot, drawSfhPanel, heatmapURL, kShow, markLines, markNotes, niceMax, sfhControls, slider } from './ui.js';
import { perfLog } from './ui.js';
import * as m from './core.js';
import * as tg from './galaxy_core.js';

const A_MAX = 3; // top of the color range of the attenuation maps [mag], as the paper
const AGE_LABEL = 'age *t*';
const PAPER_MARKERS = [4, 34]; // the age bins of the paper's 3 Myr and 3 Gyr slices
const MARGIN_LEFT = 68; // room for the age labels
const N_BINS = 40; // age bins of the synthetic galaxy
const GRAINS = {
  eta: { sym: '<i>η</i>', plain: 'scattering index', min: 0, max: 2, step: 0.01,
    hint: 'Higher: more scattered light returns to the beam; the effective extinction curve steepens in the UV.' },
  f_C: { sym: '<i>f</i><sub>C</sub>', plain: 'small carbonaceous grains', min: 0, max: 1.5, step: 0.01,
    hint: 'Higher: more small carbonaceous grains, a stronger 2175 Å bump.' },
};
const BUILD = { // the generation parameters of the synthetic galaxy; defaults are the paper's (toy_galaxy.py)
  column: { sym: '⟨<i>τ</i><sub>V</sub>⟩', plain: 'mean diffuse column (light-weighted)', min: 0.1, max: 5, step: 0.01, def: 1.6,
    hint: 'Higher: more dust in the disk overall.' },
  s: { sym: '<i>s</i>', plain: 'dust clumpiness (log-normal width)', min: 0, max: 1.5, step: 0.01, def: 0.75,
    hint: 'Higher: the dust gathers into dense clumps with clearer gaps between them.' },
  cloud_scale: { sym: '<i>c</i><sub>bc</sub>', plain: 'birth-cloud column scale', min: 0, max: 3, step: 0.01, def: 1,
    hint: 'Higher: thicker birth clouds around the young clusters.' },
  t_clear: { sym: '<i>t</i><sub>clear</sub>', plain: 'cloud clearing time', min: 1, max: 50, log: true, unit: 'Myr', def: 8,
    hint: 'Longer: the clouds clear more slowly, so young stars stay hidden longer.' },
  f_break: { sym: '<i>f</i><sub>break</sub>', plain: 'breaks out at birth', min: 0, max: 1, step: 0.01, def: 0.12,
    hint: 'Higher: more stars start outside their clouds.' },
  height: { sym: '<i>h</i>', plain: 'stellar scale-height growth', min: 0.2, max: 3, step: 0.01, def: 1,
    hint: 'Higher: older stars rise higher above the dust layer, so more of them sit in front of it.' },
};
const $ = (sel) => document.querySelector(sel);
const fmt = (v, digits = 2) => (Number.isFinite(v) ? v.toFixed(digits) : 'n/a');
const ageText = (logAge) => {
  const t = 10 ** logAge;
  return t < 1e9 ? `${Number((t / 1e6).toPrecision(2))} Myr` : `${Number((t / 1e9).toPrecision(2))} Gyr`;
};
const defaultBuild = () => Object.fromEntries(Object.entries(BUILD).map(([k, p]) => [k, p.def]));
const isDefault = (b) => Object.entries(BUILD).every(([k, p]) => b[k] === p.def);
const modelParams = (b) => ({ column: b.column, s: b.s, cloud_scale: b.cloud_scale, t_clear_yr: b.t_clear * 1e6,
  f_break: b.f_break, height_scale: b.height });

export function createSyntheticTab(data, notify = () => {}) {
  let G = null; // galaxy.json, loaded when the tab first opens
  let ctx = null; // what is derived from it once
  const inv = data.inv_lam_um;
  const lam = inv.map((x) => 1e4 / x);
  const MW = data.grains.MW;
  const kPaper = m.effectiveOpacity(MW, lam, 0, 1); // the extinction curve of the paper (eta = 0, f_C = 1)
  const paperState = () => ({ eta: 0, f_C: 1, sfh: defaultSfh('exp'), markers: [...PAPER_MARKERS], build: defaultBuild(),
    mapMode: 'observed', cursorInv: null, cursorBin: null, pinned: null }); // everything the reset restores
  let state = paperState();
  let geom = {};
  let pending = false;
  let visible = false;
  let dragging = null; // which age marker is being dragged, and where
  let lastPin = null;

  function setState(changes) {
    state = { ...state, ...changes };
    sync();
    schedule();
    notify(); // the URL follows the state
  }

  // ------------------------------------------------------------ controls
  const grainSliders = {
    eta: slider($('#g-eta'), 'g-in-eta', { ...GRAINS.eta, def: 0 }, (v) => setState({ eta: v })),
    f_C: slider($('#g-fC'), 'g-in-fC', { ...GRAINS.f_C, def: 1 }, (v) => setState({ f_C: v })),
  };
  const buildSliders = Object.fromEntries(Object.entries(BUILD).map(([k, p]) => [k,
    slider($(`#gb-${k}`), `gb-in-${k}`, p, (v) => setState({ build: { ...state.build, [k]: v } }))]));
  const sfhUI = sfhControls($('#gal-sfh'), 'gal', (c) => setState({ sfh: { ...state.sfh, ...c } }), 'exp');
  $('#gal-reset').addEventListener('click', () => setState(paperState())); // build, grains, SFH, ages, cursor, pin
  for (const radio of document.querySelectorAll('input[name="mapmode"]')) {
    radio.addEventListener('change', () => setState({ mapMode: radio.value }));
  }
  $('#gal-pin').addEventListener('click', () => setState({ pinned: state.pinned ? null : lastPin }));

  function sync() {
    grainSliders.eta.set(state.eta);
    grainSliders.f_C.set(state.f_C);
    for (const [k, s] of Object.entries(buildSliders)) s.set(state.build[k]);
    sfhUI.set(state.sfh);
    for (const radio of document.querySelectorAll('input[name="mapmode"]')) radio.checked = radio.value === state.mapMode;
    $('#gal-pin').textContent = state.pinned ? 'Unpin' : 'Pin';
    $('#gal-pin').setAttribute('aria-pressed', String(Boolean(state.pinned)));
  }

  // ------------------------------------------------------------ data
  function prepare(json) {
    const nBins = json.lt_c.length;
    const rows = (flat, n) => Array.from({ length: flat.length / n }, (_, b) => Array.from(flat.slice(b * n, (b + 1) * n)));
    const exactTk = rows(tg.decode(json.Tk), json.n_k);
    const exactP = rows(Array.from(new Uint16Array(tg.decode(json.P2, Uint8Array).buffer), (v) => v / 65535), json.tau_edges.length - 1);
    const dkSub = json.k_max / (json.n_k_sub - 1);
    const lb = m.sspAtLogAges(json.lt_c, data.ssp.age_yr, data.ssp.L_smooth); // SSP light of each age bin
    const size = json.maps.size;
    const intrinsic = { // the pictures of Figure 1 (stretched, 0 to 255), drawn in the active theme's colors
      young: rows(tg.decode(json.maps.young, Uint8Array), size), old: rows(tg.decode(json.maps.old, Uint8Array), size),
    };
    return {
      intrinsic, intrinsicURL: {},
      nBins, lb, size, dkSub,
      lV: lb.map((row) => m.interp(V_INV, inv, row)), // V light of each age bin
      ltLo: json.lt_edges[0], ltHi: json.lt_edges[nBins], tauLo: json.tau_edges[0], tauHi: json.tau_edges[json.tau_edges.length - 1],
      exact: { kgrid: Array.from({ length: json.n_k }, (_, i) => (i * json.k_max) / (json.n_k - 1)), Tk: exactTk, P: exactP },
      kSub: Array.from({ length: json.n_k_sub }, (_, i) => i * dkSub),
      particles: tg.unpackParticles(json.sub),
      mapSmooth: tg.decodeQ(json.maps.smooth), mapG: tg.decodeQ(json.maps.g),
    };
  }

  const cache = new Map(); // by build parameters: columns, transform, histogram and pictures of the subsample
  function subsample(b) {
    const key = JSON.stringify(b);
    if (!cache.has(key)) {
      const p = modelParams(b);
      const tau = tg.particleColumns(ctx.particles, p, tg.normalization(p.s, G.s_grid, G.lnZ));
      const Tk = tg.transformOfBins(tau, ctx.particles.bin, ctx.nBins, G.n_k_sub, ctx.dkSub);
      const P = tg.columnHistogram(tau, ctx.particles.bin, ctx.nBins, G.tau_edges);
      if (cache.size > 30) cache.clear();
      cache.set(key, { tau, Tk, P, kgrid: ctx.kSub });
    }
    return cache.get(key);
  }

  const pictures = new Map(); // heat-map images of P and T(k, t), by data path
  function images(dataKey, path) {
    const theme = activeTheme();
    const key = `${theme}|${dataKey}`;
    if (!pictures.has(key)) {
      const pRows = path.P.map((row) => { const peak = Math.max(...row, 1e-300); return row.map((v) => Math.sqrt(v / peak)); });
      if (pictures.size > 30) pictures.clear();
      pictures.set(key, {
        p: heatmapURL(pRows, (v) => v, colormap('greys', theme)), // each row scaled to its peak, square-root stretch
        ak: heatmapURL(path.Tk.map((row) => row.map((t) => -2.5 * Math.log10(t))), (a) => a / A_MAX, colormap('oranges', theme)),
      });
    }
    return pictures.get(key);
  }

  let dustKey = null;
  function drawDustMap(b) { // the dust column of Figure 1 for this column and clumpiness
    const key = `${b.column}|${b.s}|${activeTheme()}`;
    if (key === dustKey) return;
    dustKey = key;
    const Z = tg.normalization(b.s, G.s_grid, G.lnZ);
    const n = ctx.size;
    const flat = Float64Array.from(ctx.mapSmooth, (smooth, q) => (b.column / Z) * smooth * Math.exp(b.s * ctx.mapG[q]));
    $('#map-dust').src = heatmapURL({ flat, width: n }, (v) => Math.sqrt(Math.max(v, 0) / G.tau_d_vmax), colormap('greys', activeTheme()));
  }

  // Fraction of the old stars' V light at tau_V < 0.1, and the V-light-weighted mean column of young and old stars.
  function derived(sub, w) {
    const P = ctx.particles;
    let oldAll = 0; let oldClear = 0; let youngW = 0; let youngTau = 0; let oldTau = 0;
    for (let i = 0; i < P.n; i++) {
      const weight = w[P.bin[i]] * ctx.lV[P.bin[i]]; // V light the particle carries
      if (P.logAge[i] > 9) { oldAll += weight; oldTau += weight * sub.tau[i]; if (sub.tau[i] < 0.1) oldClear += weight; }
      if (P.logAge[i] < 7) { youngW += weight; youngTau += weight * sub.tau[i]; }
    }
    return { oldClear: oldClear / oldAll, youngTau: youngTau / youngW, oldTau: oldTau / oldAll };
  }

  // ------------------------------------------------------------ the chain, read from the transform
  let alCache = { key: null, url: null };
  function alImage(Al, key) { // the picture of A_lambda(t): drawn once per change of the data, not on cursor moves
    if (alCache.key !== key) alCache = { key, url: heatmapURL(Al, (a) => a / A_MAX, colormap('oranges', activeTheme())) };
    return alCache.url;
  }

  // the cursor, the markers and the pin change no number: the chain is computed once per parameter set
  let lastChain = { key: null, value: null };
  function chain(s) {
    const key = `${JSON.stringify([s.build, s.sfh, s.eta, s.f_C])}|${activeTheme()}`;
    if (lastChain.key !== key) lastChain = { key, value: compute(s) };
    return lastChain.value;
  }

  function compute(s) {
    const sub = subsample(s.build);
    const exact = isDefault(s.build);
    const path = exact ? ctx.exact : sub;
    const pics = images(exact ? 'exact' : JSON.stringify(s.build), path);
    const kh = m.effectiveOpacity(MW, lam, s.eta, s.f_C); // the opacity of each wavelength
    const Tl = m.transmissionFromTransform(kh, path.kgrid, path.Tk); // T_lambda(t) = T(k_lambda, t)
    const Al = Tl.map((row) => row.map((t) => -2.5 * Math.log10(t)));
    const w = binWeights(G.lt_c, s.sfh); // mass formed per dex of age in each bin
    const W = ctx.lb.map((row, b) => row.map((l) => w[b] * l)); // light of each age bin
    const A = m.attenuationFromBins(Tl, W);
    const aV = m.interp(V_INV, inv, A);
    const avOfBin = path.Tk.map((row) => -2.5 * Math.log10(m.interp(1, path.kgrid, row))); // A_V of each age, at k = 1
    const ageCurve = (b) => Al[b].map((a) => a / avOfBin[b]); // A_lambda / A_V of one age
    return {
      exact, pics, kh, Al, A, aV, w, ageCurve,
      image: alImage(Al, `${JSON.stringify([s.build, s.eta, s.f_C])}|${activeTheme()}`), // cached per data
      galaxy: A.map((a) => a / aV),
      ratioGalaxy: m.interp(FUV_INV, inv, A) / aV,
      ratioExt: m.interp(FUV_INV, inv, kh),
      ratioAge: (b) => m.interp(FUV_INV, inv, ageCurve(b)),
      stats: derived(sub, w),
    };
  }

  // ------------------------------------------------------------ panels
  function ageLines() { // markers (dashed, draggable) and the age cursor, across the heat maps
    const lines = state.markers.map((b, i) => ({ y: G.lt_c[b], cls: i === 0 ? 'h-young' : 'h-old' }));
    if (state.cursorBin !== null) lines.push({ y: G.lt_c[state.cursorBin], cls: 'h-cursor' });
    return lines;
  }

  function render() { // timed for the performance check (window.__perf, see ui.js)
    const t0 = performance.now();
    renderNow();
    perfLog('gal', performance.now() - t0);
  }

  function renderNow() {
    pending = false;
    if (!visible || !G) return;
    const c = chain(state);
    const { ltLo, ltHi, tauLo, tauHi } = ctx;
    drawDustMap(state.build);
    drawStarMaps(c);
    const kCur = state.cursorInv !== null ? m.interp(state.cursorInv, inv, c.kh) : null;
    const lamLines = state.cursorInv !== null ? [{ x: state.cursorInv, cls: 'v-cursor' }] : [];
    const kTop = kShow(c.kh, inv, G.k_max); // opacity range of (c), by the same rule as the other tab
    const lamNote = state.cursorInv !== null ? [{ px: 0.97, py: 0.94, anchor: 'end', cls: 'cursor', text: `*λ* = ${Math.round(1e4 / state.cursorInv)} Å` }] : [];
    const yTop = Math.max(Y_CURVES, niceMax(Math.max(...c.kh.filter((_, j) => inv[j] >= INV_LIM[0])) * 1.04));

    // the star formation history, with the two ages and the age bins that sample it
    geom.s = drawSfhPanel($('#gs'), state.sfh, {
      xlim: [ltLo, ltHi + 0.1], bins: { logAge: G.lt_c, weights: c.w },
      markers: state.markers.map((b, i) => ({ logAge: G.lt_c[b], cls: i === 0 ? 'h-young' : 'h-old' })),
      cursor: state.cursorBin !== null ? G.lt_c[state.cursorBin] : null,
    });

    // (a) the extinction curve (or the effective opacity when eta or f_C differ from the paper's)
    const changed = state.eta !== 0 || state.f_C !== 1;
    geom.a = drawPlot($('#ga'), {
      xlim: INV_LIM, ylim: [0, yTop], xticks: INV_TICKS,
      xlabel: LAM_LABEL, ylabel: '*κ̂*_{λ} = *κ*_{λ}/*κ*_{V}', vlines: [...markLines(), ...lamLines],
      series: [...(changed ? [{ x: inv, y: kPaper, cls: 'l-ref' }] : []), { x: inv, y: c.kh, cls: 'l-ink' }],
      notes: [...markNotes(), ...lamNote],
    });

    // (b) P(tau_V | t), each row scaled to its peak
    const bands = kCur ? [{ from: 0, to: Math.min(1 / kCur, tauHi), cls: 'band-cursor-strong' }] : [];
    geom.b = drawPlot($('#gb'), {
      xlim: TAU_LIM, ylim: [ltLo, ltHi], yticks: AGE_TICKS, marginLeft: MARGIN_LEFT, xticks: [0, 2, 4, 6, 8],
      xlabel: 'V-band optical depth *τ*_{V}', ylabel: AGE_LABEL,
      images: [{ href: c.pics.p, x0: tauLo, x1: tauHi, y0: ltLo, y1: ltHi }], bands, hlines: ageLines(),
      notes: kCur ? [{ x: Math.min(1 / kCur, tauHi), py: 0.06, cls: 'cursor', anchor: 1 / kCur > tauHi * 0.6 ? 'end' : 'start', text: `  *τ*_{V} < 1/*κ̂*_{λ}  ` }] : [],
    });

    // (c) the transform T(k, t) as attenuation, with the opacities of the marked wavelengths
    geom.c = drawPlot($('#gc'), {
      xlim: [0, kTop], ylim: [ltLo, ltHi], yticks: AGE_TICKS, marginLeft: MARGIN_LEFT,
      xlabel: 'opacity *κ̂*', ylabel: AGE_LABEL,
      images: [{ href: c.pics.ak, x0: 0, x1: G.k_max, y0: ltLo, y1: ltHi }], hlines: ageLines(),
      vlines: [...MARKS.map(([, x, cls]) => ({ x: m.interp(x, inv, c.kh), cls: `v-mark ${cls}` })),
        ...(kCur !== null ? [{ x: kCur, cls: 'v-cursor' }] : [])],
    });

    // (d) A_lambda(t) = (c) read at k = k_lambda
    geom.d = drawPlot($('#gd'), {
      xlim: INV_LIM, ylim: [ltLo, ltHi], yticks: AGE_TICKS, marginLeft: MARGIN_LEFT, xticks: INV_TICKS,
      xlabel: LAM_LABEL, ylabel: AGE_LABEL,
      images: [{ href: c.image, x0: inv[0], x1: inv[inv.length - 1], y0: ltLo, y1: ltHi }],
      hlines: ageLines(), vlines: [...markLines(), ...lamLines],
    });

    // (e) attenuation curves: two single ages, the galaxy, the extinction curve
    lastPin = { y: c.galaxy, ratio: c.ratioGalaxy };
    const pin = state.pinned;
    geom.e = drawPlot($('#ge'), {
      xlim: INV_LIM, ylim: [0, yTop], xticks: INV_TICKS,
      xlabel: LAM_LABEL, ylabel: '*A*_{λ}/*A*_{V}', vlines: [...markLines(), ...lamLines],
      series: [
        { x: inv, y: c.kh, cls: 'l-ext' },
        ...state.markers.map((b, i) => ({ x: inv, y: c.ageCurve(b), cls: i === 0 ? 'l-young' : 'l-old' })),
        ...(state.cursorBin !== null ? [{ x: inv, y: c.ageCurve(state.cursorBin), cls: 'l-agecursor' }] : []),
        ...(pin ? [{ x: inv, y: pin.y, cls: 'l-pin' }] : []),
        { x: inv, y: c.galaxy, cls: 'l-galaxy' },
      ],
      notes: [...(pin ? [{ px: 0.03, py: 0.08, cls: 'pin', text: `pinned: *A*_{FUV}/*A*_{V} = ${fmt(pin.ratio)}` }] : []), ...lamNote],
    });

    // the readout and the derived numbers
    $('#gro-AV').textContent = `${fmt(c.aV)} mag`;
    $('#gro-gal').textContent = fmt(c.ratioGalaxy);
    $('#gro-ext').textContent = fmt(c.ratioExt);
    state.markers.forEach((b, i) => {
      $(`#gro-age${i + 1}-label`).textContent = ageText(G.lt_c[b]);
      $(`#gro-age${i + 1}`).textContent = fmt(c.ratioAge(b));
    });
    $('#gal-legend-young').textContent = ageText(G.lt_c[state.markers[0]]);
    $('#gal-legend-old').textContent = ageText(G.lt_c[state.markers[1]]);
    $('#gal-source').textContent = c.exact ? `all ${G.n_particles.toLocaleString('en-US')} particles`
      : `recomputed from ${G.sub.n.toLocaleString('en-US')} of the ${G.n_particles.toLocaleString('en-US')} particles`;
    $('#gd-oldclear').textContent = fmt(c.stats.oldClear);
    $('#gd-young').textContent = fmt(c.stats.youngTau);
    $('#gd-old').textContent = fmt(c.stats.oldTau);
  }

  function schedule() {
    if (!pending) {
      pending = true;
      requestAnimationFrame(render);
    }
  }

  // ------------------------------------------------------------ cursors and draggable age markers
  const binOf = (logAge) => Math.min(Math.max(Math.floor(((logAge - ctx.ltLo) / (ctx.ltHi - ctx.ltLo)) * ctx.nBins), 0), ctx.nBins - 1);
  for (const name of ['a', 'b', 'c', 'd', 'e', 's']) {
    const svg = $(`#g${name}`);
    const heat = 'bcd'.includes(name); // age on the y axis
    const sfhPanel = name === 's'; // age on the x axis
    const point = (e) => {
      const gm = geom[name];
      const box = svg.getBoundingClientRect();
      return gm && G ? { gm, x: gm.xFromPixel(e.clientX - box.left), px: e.clientX - box.left, py: e.clientY - box.top } : null;
    };
    const move = (e) => {
      const p = point(e);
      if (!p) return;
      const changes = {};
      if (heat || sfhPanel) {
        const bin = binOf(heat ? p.gm.yFromPixel(p.py) : p.x); // the age under the pointer
        if (dragging !== null) {
          const markers = [...state.markers];
          markers[dragging] = bin;
          changes.markers = markers;
        }
        changes.cursorBin = bin;
      }
      if (!heat && !sfhPanel && p.x >= INV_LIM[0] && p.x <= INV_LIM[1]) changes.cursorInv = p.x; // a wavelength
      if (name === 'd' && p.x >= INV_LIM[0] && p.x <= INV_LIM[1]) changes.cursorInv = p.x;
      state = { ...state, ...changes };
      schedule();
    };
    svg.addEventListener('pointermove', move);
    svg.addEventListener('pointerdown', (e) => {
      const p = point(e);
      if ((heat || sfhPanel) && p) { // grab an age marker within a few pixels
        const near = state.markers.findIndex((b) => (heat
          ? Math.abs(p.gm.Y(G.lt_c[b]) - p.py) : Math.abs(p.gm.X(G.lt_c[b]) - p.px)) < 9);
        if (near >= 0) { dragging = near; svg.setPointerCapture(e.pointerId); e.preventDefault(); }
      }
      move(e);
    });
    const release = () => { dragging = null; };
    svg.addEventListener('pointerup', release);
    svg.addEventListener('pointercancel', release);
    svg.addEventListener('pointerleave', (e) => {
      if (e.pointerType === 'mouse' && dragging === null) { state = { ...state, cursorInv: null, cursorBin: null }; schedule(); }
    });
  }

  let starKey = null;
  function drawStarMaps(c) { // as observed at the cursor wavelength (V without one), or without dust (Figure 1)
    const observed = state.mapMode === 'observed';
    const lamA = state.cursorInv !== null ? 1e4 / state.cursorInv : 5500;
    const k = m.effectiveOpacity(MW, lamA, state.eta, state.f_C);
    const theme = activeTheme();
    const key = observed ? JSON.stringify([state.build, state.sfh, k, theme]) : `intrinsic|${theme}`;
    $('#map-mode-note').textContent = observed
      ? `Stars as observed at ${Math.round(lamA)} Å${state.cursorInv === null ? ' (V)' : ''}: each map dimmed by the transmission of its stars`
      : 'Stars without dust: these two maps do not depend on the dust settings (Figure 1).';
    if (key === starKey) return;
    starKey = key;
    const n = ctx.size;
    if (!observed) {
      for (const name of ['young', 'old']) {
        ctx.intrinsicURL[theme] ??= {};
        ctx.intrinsicURL[theme][name] ??= heatmapURL(ctx.intrinsic[name], (v) => v / 255, colormap(name, theme));
        $(`#map-${name}`).src = ctx.intrinsicURL[theme][name];
      }
      return;
    }
    // the full-resolution picture of Figure 1 times a smooth transmission map from the particle subsample
    const Tmaps = tg.transmissionMaps(ctx.particles, subsample(state.build).tau, c.w, k, n);
    for (const [name, strength] of [['young', 30], ['old', 15]]) { // the stretches of Figure 1
      const stretch = Math.asinh(strength) * 1.05;
      ctx.lightLUT ??= {};
      ctx.lightLUT[name] ??= Float64Array.from({ length: 256 }, (_, b) => Math.sinh((b / 255) * stretch) / strength); // undo the stretch
      ctx.intrinsicFlat ??= {};
      ctx.intrinsicFlat[name] ??= Uint8Array.from(ctx.intrinsic[name].flat());
      const lut = ctx.lightLUT[name];
      const bytes = ctx.intrinsicFlat[name];
      const T = Tmaps[name];
      const flat = new Float64Array(n * n);
      for (let q = 0; q < n * n; q++) flat[q] = Math.asinh(strength * lut[bytes[q]] * T[q]) / stretch; // dim, stretch again
      $(`#map-${name}`).src = heatmapURL({ flat, width: n }, (v) => v, colormap(name, theme));
    }
  }

  // ------------------------------------------------------------ the state in the URL
  function urlState() { // what differs from the paper's values, in the units shown
    const out = {};
    for (const [k, def] of [['eta', 0], ['f_C', 1]]) if (state[k] !== def) out[k] = Number(state[k].toPrecision(4));
    for (const [k, p] of Object.entries(BUILD)) if (Math.abs(state.build[k] - p.def) > 1e-9) out[k] = Number(state.build[k].toPrecision(4));
    if (state.markers[0] !== PAPER_MARKERS[0]) out.m1 = state.markers[0];
    if (state.markers[1] !== PAPER_MARKERS[1]) out.m2 = state.markers[1];
    if (state.mapMode !== 'observed') out.maps = 'intrinsic';
    return { ...out, ...sfhToUrl(state.sfh, 'exp') };
  }

  function applyUrl(q) { // unknown or out-of-range values keep the paper's values
    const next = paperState();
    const inRange = (k, p) => q[k] !== undefined && Number.isFinite(Number(q[k])) && Number(q[k]) >= p.min && Number(q[k]) <= p.max;
    for (const k of ['eta', 'f_C']) if (inRange(k, GRAINS[k])) next[k] = Number(q[k]);
    for (const [k, p] of Object.entries(BUILD)) if (inRange(k, p)) next.build = { ...next.build, [k]: Number(q[k]) };
    ['m1', 'm2'].forEach((k, i) => {
      const b = Number(q[k]);
      if (Number.isInteger(b) && b >= 0 && b < N_BINS) next.markers[i] = b;
    });
    if (q.maps === 'intrinsic') next.mapMode = 'intrinsic';
    next.sfh = sfhFromUrl(q, 'exp');
    state = next;
    sync();
    schedule();
  }

  async function load() {
    try {
      const response = await fetch('galaxy.json');
      if (!response.ok) throw new Error(`galaxy.json: HTTP ${response.status}`);
      G = await response.json();
      ctx = prepare(G);
      $('#gal-loading').hidden = true;
      schedule();
    } catch (err) {
      $('#gal-loading').textContent = `Could not load the synthetic galaxy (${err.message}).`;
      throw err;
    }
  }

  sync();
  return {
    schedule, urlState, applyUrl,
    show(on) {
      visible = on;
      if (on && !G && !ctx) { ctx = {}; load(); return; } // first opening: fetch the galaxy
      if (on) schedule();
    },
  };
}
