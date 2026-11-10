// synthetic.js: the "Synthetic galaxy (Figure 2)" tab.  The exact version of the paper's Figure 2, from the particle
// columns of the synthetic galaxy (figures/toy_galaxy.py), with no parametric model: P(tau_V | t) and the transform
// T(k, t) come from data.json; the grains (eta, f_C) and the SFH change only what is read from them.
import * as m from './model.js';
import { COLORMAPS, drawPlot, heatmapURL, niceMax } from './plot.js';
import { sfhControls, slider } from './controls.js';
import { DEFAULT_BURSTY, binWeights } from './sfh.js';

const A_MAX = 3; // top of the color range of the attenuation maps [mag], as the paper
const Y_MAX = 5; // height of the extinction and attenuation-curve panels, as the paper
const INV_LIM = [0.3, 8]; // the paper's 1/lambda range
const LAM_LABEL = '1/*λ* [μm^{−1}]';
const AGE_LABEL = 'age *t*';
const AGE_TICKS = [[6, '1 Myr'], [7, '10 Myr'], [8, '100 Myr'], [9, '1 Gyr'], [10, '10 Gyr']].map(([v, label]) => ({ v, label }));
const V_INV = 1 / 0.551; // V of Figure 2 [1/um]
const FUV_INV = 1 / 0.1528; // GALEX FUV
const MARKS = [['V', V_INV, 'mark-v'], ['UV bump', 1 / 0.2175, 'mark-bump'], ['FUV', FUV_INV, 'mark-fuv']]; // name, 1/lambda, class
const PAPER_MARKERS = [4, 34]; // the age bins of the paper's 3 Myr and 3 Gyr slices
const MARGIN_LEFT = 68; // room for the age labels
const $ = (sel) => document.querySelector(sel);
const fmt = (v, digits = 2) => (Number.isFinite(v) ? v.toFixed(digits) : 'n/a');
const ageText = (logAge) => {
  const t = 10 ** logAge;
  return t < 1e9 ? `${Number((t / 1e6).toPrecision(2))} Myr` : `${Number((t / 1e9).toPrecision(2))} Gyr`;
};

export function createSyntheticTab(data) {
  const g = data.galaxy;
  const inv = data.inv_lam_um;
  const lam = inv.map((x) => 1e4 / x);
  const MW = data.grains.MW;
  const nBins = g.lt_c.length;
  const kgrid = Array.from({ length: g.n_k }, (_, i) => (i * g.k_max) / (g.n_k - 1));
  const Lb = m.sspAtLogAges(g.lt_c, data.ssp.age_yr, data.ssp.L_smooth); // SSP light of each age bin
  const kPaper = m.effectiveOpacity(MW, lam, 0, 1); // the extinction curve of the paper (eta = 0, f_C = 1)
  const avOfBin = g.Tk.map((row) => -2.5 * Math.log10(m.interp(1, kgrid, row))); // A_V of each age, at k = 1
  const ltLo = g.lt_edges[0];
  const ltHi = g.lt_edges[nBins];
  const tauLo = g.tau_edges[0];
  const tauHi = g.tau_edges[g.tau_edges.length - 1];

  // the fixed pictures: P(tau_V | t) scaled to each row's peak with a square-root stretch, and the transform
  const pRows = g.P2.map((row) => { const peak = Math.max(...row); return row.map((v) => Math.sqrt(v / peak)); });
  const pImage = heatmapURL(pRows, (v) => v, COLORMAPS.greys);
  const akImage = heatmapURL(g.Tk.map((row) => row.map((t) => -2.5 * Math.log10(t))), (a) => a / A_MAX, COLORMAPS.oranges);
  drawMaps(g);

  const paperState = () => ({ eta: 0, f_C: 1, sfh: { choice: 'exp6', ...DEFAULT_BURSTY }, markers: [...PAPER_MARKERS] });
  let state = { ...paperState(), cursorInv: null, cursorBin: null, pinned: null };
  let geom = {};
  let pending = false;
  let visible = false;
  let dragging = null; // which age marker is being dragged
  let lastPin = null;

  function setState(changes) {
    state = { ...state, ...changes };
    sync();
    schedule();
  }

  const sliders = {
    eta: slider($('#g-eta'), 'g-in-eta', { sym: '<i>η</i>', plain: 'scattering index', min: 0, max: 2, step: 0.01 },
      (v) => setState({ eta: v })),
    f_C: slider($('#g-fC'), 'g-in-fC', { sym: '<i>f</i><sub>C</sub>', plain: 'small carbonaceous grains', min: 0, max: 1.5, step: 0.01 },
      (v) => setState({ f_C: v })),
  };
  const sfhUI = sfhControls($('#gal-sfh'), 'gal', (c) => setState({ sfh: { ...state.sfh, ...c } }));
  $('#gal-paper').addEventListener('click', () => setState(paperState()));
  $('#gal-pin').addEventListener('click', () => setState({ pinned: state.pinned ? null : lastPin }));

  function sync() {
    sliders.eta.set(state.eta);
    sliders.f_C.set(state.f_C);
    sfhUI.set(state.sfh);
    $('#gal-pin').textContent = state.pinned ? 'Unpin' : 'Pin';
    $('#gal-pin').setAttribute('aria-pressed', String(Boolean(state.pinned)));
  }

  // ------------------------------------------------------------ the chain, read from the transform
  let mapCache = { key: null };
  function compute(s) {
    const kh = m.effectiveOpacity(MW, lam, s.eta, s.f_C); // the opacity of each wavelength
    const key = `${s.eta}|${s.f_C}`;
    if (mapCache.key !== key) { // T_lambda(t) = T(k_lambda, t) and its picture change only with the grains
      const Tl = m.transmissionFromTransform(kh, kgrid, g.Tk);
      const Al = Tl.map((row) => row.map((t) => -2.5 * Math.log10(t)));
      mapCache = { key, Tl, Al, image: heatmapURL(Al, (a) => a / A_MAX, COLORMAPS.oranges) };
    }
    const w = binWeights(g.lt_c, s.sfh); // mass formed per dex of age in each bin
    const W = Lb.map((row, b) => row.map((l) => w[b] * l)); // light of each age bin
    const A = m.attenuationFromBins(mapCache.Tl, W);
    const aV = m.interp(V_INV, inv, A);
    const ageCurve = (b) => mapCache.Al[b].map((a) => a / avOfBin[b]); // A_lambda / A_V of one age
    return {
      kh, Al: mapCache.Al, image: mapCache.image, A, aV, ageCurve,
      galaxy: A.map((a) => a / aV),
      ratioGalaxy: m.interp(FUV_INV, inv, A) / aV,
      ratioExt: m.interp(FUV_INV, inv, kh),
      ratioAge: (b) => m.interp(FUV_INV, inv, ageCurve(b)),
    };
  }

  // ------------------------------------------------------------ panels
  function ageLines() { // markers (dashed, draggable) and the age cursor, across the heat maps
    const lines = state.markers.map((b, i) => ({ y: g.lt_c[b], cls: i === 0 ? 'h-young' : 'h-old' }));
    if (state.cursorBin !== null) lines.push({ y: g.lt_c[state.cursorBin], cls: 'h-cursor' });
    return lines;
  }

  function render() {
    pending = false;
    if (!visible) return;
    const c = compute(state);
    const kCur = state.cursorInv !== null ? m.interp(state.cursorInv, inv, c.kh) : null;
    const lamLines = state.cursorInv !== null ? [{ x: state.cursorInv, cls: 'v-cursor' }] : [];
    const markLines = MARKS.map(([, x, cls]) => ({ x, cls: `v-mark ${cls}` }));
    const markNotes = MARKS.map(([name, x, cls], i) => ({ x, py: 0.06 + 0.075 * i, anchor: i === 1 ? 'end' : 'start', text: i === 1 ? `${name} ` : ` ${name}`, cls }));
    const kShow = Math.min(Math.max(Math.ceil(Math.max(...c.kh.filter((_, j) => inv[j] <= 8)) + 0.2), 4), g.k_max); // opacity range of (c)
    const lamNote = state.cursorInv !== null ? [{ px: 0.97, py: 0.94, anchor: 'end', cls: 'cursor', text: `*λ* = ${Math.round(1e4 / state.cursorInv)} Å` }] : [];

    // (a) the extinction curve (or the effective opacity when eta or f_C differ from the paper's)
    const changed = state.eta !== 0 || state.f_C !== 1;
    geom.a = drawPlot($('#ga'), {
      xlim: INV_LIM, ylim: [0, Math.max(Y_MAX, niceMax(Math.max(...c.kh) * 1.04))], xticks: [1, 2, 3, 4, 5, 6, 7, 8],
      xlabel: LAM_LABEL, ylabel: '*κ̂*_{λ} = *κ*_{λ}/*κ*_{V}', vlines: [...markLines, ...lamLines],
      series: [...(changed ? [{ x: inv, y: kPaper, cls: 'l-ref' }] : []), { x: inv, y: c.kh, cls: 'l-ink' }],
      notes: [...markNotes, ...lamNote],
    });

    // (b) P(tau_V | t), each row scaled to its peak
    const bands = kCur ? [{ from: 0, to: Math.min(1 / kCur, tauHi), cls: 'band-cursor-strong' }] : [];
    geom.b = drawPlot($('#gb'), {
      xlim: [tauLo, tauHi], ylim: [ltLo, ltHi], yticks: AGE_TICKS, marginLeft: MARGIN_LEFT, xticks: [0, 2, 4, 6, 8],
      xlabel: 'V-band optical depth *τ*_{V}', ylabel: AGE_LABEL,
      images: [{ href: pImage, x0: tauLo, x1: tauHi, y0: ltLo, y1: ltHi }], bands, hlines: ageLines(),
      notes: kCur ? [{ x: Math.min(1 / kCur, tauHi), py: 0.06, cls: 'cursor', anchor: 1 / kCur > tauHi * 0.6 ? 'end' : 'start', text: `  *τ*_{V} < 1/*κ̂*_{λ}  ` }] : [],
    });

    // (c) the transform T(k, t) as attenuation, with the opacities of the marked wavelengths
    geom.c = drawPlot($('#gc'), {
      xlim: [0, kShow], ylim: [ltLo, ltHi], yticks: AGE_TICKS, marginLeft: MARGIN_LEFT,
      xlabel: 'opacity *κ̂*', ylabel: AGE_LABEL,
      images: [{ href: akImage, x0: 0, x1: g.k_max, y0: ltLo, y1: ltHi }], hlines: ageLines(),
      vlines: [...MARKS.map(([, x, cls]) => ({ x: m.interp(x, inv, c.kh), cls: `v-mark ${cls}` })),
        ...(kCur !== null ? [{ x: kCur, cls: 'v-cursor' }] : [])],
    });

    // (d) A_lambda(t) = (c) read at k = k_lambda
    geom.d = drawPlot($('#gd'), {
      xlim: INV_LIM, ylim: [ltLo, ltHi], yticks: AGE_TICKS, marginLeft: MARGIN_LEFT, xticks: [1, 2, 3, 4, 5, 6, 7, 8],
      xlabel: LAM_LABEL, ylabel: AGE_LABEL,
      images: [{ href: c.image, x0: inv[0], x1: inv[inv.length - 1], y0: ltLo, y1: ltHi }],
      hlines: ageLines(), vlines: [...markLines, ...lamLines],
    });

    // (e) attenuation curves: two single ages, the galaxy, the extinction curve
    lastPin = { y: c.galaxy, ratio: c.ratioGalaxy };
    const pin = state.pinned;
    const series = [
      { x: inv, y: c.kh, cls: 'l-ext' },
      ...state.markers.map((b, i) => ({ x: inv, y: c.ageCurve(b), cls: i === 0 ? 'l-young' : 'l-old' })),
      ...(state.cursorBin !== null ? [{ x: inv, y: c.ageCurve(state.cursorBin), cls: 'l-agecursor' }] : []),
      ...(pin ? [{ x: inv, y: pin.y, cls: 'l-pin' }] : []),
      { x: inv, y: c.galaxy, cls: 'l-galaxy' },
    ];
    geom.e = drawPlot($('#ge'), {
      xlim: INV_LIM, ylim: [0, Math.max(Y_MAX, niceMax(Math.max(...c.kh) * 1.04))], xticks: [1, 2, 3, 4, 5, 6, 7, 8],
      xlabel: LAM_LABEL, ylabel: '*A*_{λ}/*A*_{V}', vlines: [...markLines, ...lamLines], series,
      notes: [...(pin ? [{ px: 0.03, py: 0.08, cls: 'pin', text: `pinned: *A*_{FUV}/*A*_{V} = ${fmt(pin.ratio)}` }] : []), ...lamNote],
    });

    // the readout
    $('#gro-AV').textContent = `${fmt(c.aV)} mag`;
    $('#gro-gal').textContent = fmt(c.ratioGalaxy);
    $('#gro-ext').textContent = fmt(c.ratioExt);
    state.markers.forEach((b, i) => {
      $(`#gro-age${i + 1}-label`).textContent = ageText(g.lt_c[b]);
      $(`#gro-age${i + 1}`).textContent = fmt(c.ratioAge(b));
    });
    $('#gal-legend-young').textContent = ageText(g.lt_c[state.markers[0]]);
    $('#gal-legend-old').textContent = ageText(g.lt_c[state.markers[1]]);
  }

  function schedule() {
    if (!pending) {
      pending = true;
      requestAnimationFrame(render);
    }
  }

  // ------------------------------------------------------------ cursors and draggable age markers
  const binOf = (logAge) => Math.min(Math.max(Math.floor(((logAge - ltLo) / (ltHi - ltLo)) * nBins), 0), nBins - 1);
  for (const name of ['a', 'b', 'c', 'd', 'e']) {
    const svg = $(`#g${name}`);
    const heat = 'bcd'.includes(name);
    const point = (e) => {
      const gm = geom[name];
      const box = svg.getBoundingClientRect();
      return gm ? { gm, x: gm.xFromPixel(e.clientX - box.left), py: e.clientY - box.top } : null;
    };
    const move = (e) => {
      const p = point(e);
      if (!p) return;
      const changes = {};
      if (heat) {
        const bin = binOf(p.gm.yFromPixel(p.py)); // the age under the pointer
        if (dragging !== null) {
          const markers = [...state.markers];
          markers[dragging] = bin;
          changes.markers = markers;
        }
        changes.cursorBin = bin;
      }
      if (name !== 'b' && name !== 'c' && p.x >= INV_LIM[0] && p.x <= 8) changes.cursorInv = p.x; // a wavelength
      state = { ...state, ...changes };
      schedule();
    };
    svg.addEventListener('pointermove', move);
    svg.addEventListener('pointerdown', (e) => {
      const p = point(e);
      if (heat && p) { // grab an age marker within a few pixels
        const near = state.markers.findIndex((b) => Math.abs(p.gm.Y(g.lt_c[b]) - p.py) < 9);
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

  sync();
  return {
    schedule,
    show(on) { visible = on; if (on) schedule(); },
  };
}

// The three maps of Figure 1: the dust column (square-root stretch), and the young and old stars (asinh stretch).
function drawMaps(g) {
  const asinh = (strength) => (v) => Math.asinh(strength * v) / Math.asinh(strength) / 1.05;
  const pictures = [
    ['#map-dust', g.maps.tau_d, (v) => Math.sqrt(Math.max(v, 0) / g.tau_d_vmax), COLORMAPS.greys],
    ['#map-young', g.maps.young, asinh(30), ['#ffffff', '#2563eb', '#0b0b0b']],
    ['#map-old', g.maps.old, asinh(15), ['#ffffff', '#dc2626', '#0b0b0b']],
  ];
  for (const [sel, rows, toUnit, stops] of pictures) $(sel).src = heatmapURL(rows, toUnit, stops);
}
