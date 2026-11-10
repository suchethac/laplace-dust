// ui.js: what both tabs draw and control with: the theme button (theme), shared axes and marks (axes), SVG
// plotting (plot), sliders and SFH controls (controls) and the SFH panel (sfh_panel).
import { CHOICES, SFH_PARAMS, sfhCurve } from './core.js';

// ==== theme: one button that cycles the color theme auto -> light -> dark (as the Furo documentation theme does).
// Auto follows prefers-color-scheme; light and dark set data-theme on <html>, which overrides the media query in
// style.css.  The choice is remembered in localStorage (not in the URL).
const KEY = 'laplace-dust-theme';
const ORDER = ['auto', 'light', 'dark'];
const LABEL = { auto: 'auto (follows the system)', light: 'light', dark: 'dark' };
const media = window.matchMedia('(prefers-color-scheme: dark)');
const listeners = [];

// The theme in effect: 'light' or 'dark'.
export function activeTheme() {
  const forced = document.documentElement.dataset.theme;
  if (forced === 'light' || forced === 'dark') return forced;
  return media.matches ? 'dark' : 'light';
}

function stored() {
  try {
    const v = window.localStorage.getItem(KEY);
    return v === 'light' || v === 'dark' ? v : 'auto';
  } catch {
    return 'auto'; // storage blocked: follow the system
  }
}

function remember(choice) {
  try {
    if (choice === 'auto') window.localStorage.removeItem(KEY);
    else window.localStorage.setItem(KEY, choice);
  } catch {
    // storage blocked: the choice holds for this visit only
  }
}

function apply(choice) {
  if (choice === 'auto') delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = choice;
  const button = document.getElementById('themetoggle');
  if (button) {
    button.dataset.mode = choice; // which icon shows
    button.setAttribute('aria-label', `Color theme: ${LABEL[choice]}. Click for ${LABEL[ORDER[(ORDER.indexOf(choice) + 1) % 3]]}.`);
    button.title = `Color theme: ${LABEL[choice]}`;
  }
  for (const f of listeners) f(activeTheme());
}

// Call f(theme) whenever the theme in effect changes.
export function onThemeChange(f) {
  listeners.push(f);
}

// Wire the button and apply the remembered choice.
export function setupThemeSwitch() {
  const button = document.getElementById('themetoggle');
  button.addEventListener('click', () => {
    const next = ORDER[(ORDER.indexOf(button.dataset.mode || 'auto') + 1) % ORDER.length];
    remember(next);
    apply(next);
  });
  media.addEventListener('change', () => { if (!document.documentElement.dataset.theme) apply('auto'); });
  apply(stored());
}

// ==== axes: axis ranges, labels and wavelength marks shared by the two tabs, so that the same quantity is drawn the
// same way in both and flipping between the tabs compares like with like.
export const INV_LIM = [1, 8]; // 1/lambda [1/um]: 10000 A to 1250 A
export const INV_TICKS = [1, 2, 3, 4, 5, 6, 7, 8];
export const LAM_LABEL = '1/*λ* [μm^{−1}]';
export const TAU_LIM = [0, 8]; // V-band columns of the P(tau_V) panels
export const V_INV = 1 / 0.551; // V of Figure 2 [1/um]
export const FUV_INV = 1 / 0.1528; // GALEX FUV
export const MARKS = [['V', V_INV, 'mark-v'], ['UV bump', 1 / 0.2175, 'mark-bump'], ['FUV', FUV_INV, 'mark-fuv']]; // name, 1/lambda, class
export const AGE_TICKS = [[6, '1 Myr'], [7, '10 Myr'], [8, '100 Myr'], [9, '1 Gyr'], [10, '10 Gyr']].map(([v, label]) => ({ v, label }));
export const Y_CURVES = 5; // the lowest top of the extinction and attenuation-curve panels, as the paper's Figure 2

// The opacity range of the transform panels: up to the largest opacity drawn in the 1/lambda panels, at least 4.
export function kShow(kh, inv, kMax = 10) {
  const top = Math.max(...kh.filter((_, j) => inv[j] >= INV_LIM[0] && inv[j] <= INV_LIM[1]));
  return Math.min(Math.max(Math.ceil(top + 0.2), 4), kMax);
}

// Vertical lines and their labels at V, the UV bump and the FUV, in a 1/lambda panel.
export const markLines = () => MARKS.map(([, x, cls]) => ({ x, cls: `v-mark ${cls}` }));
export const markNotes = () => MARKS.map(([name, x, cls], i) => ({
  x, py: 0.06 + 0.075 * i, anchor: i === 1 ? 'end' : 'start', text: i === 1 ? `${name} ` : ` ${name}`, cls,
}));

// ==== plot: a few lines of SVG plotting for the explorer (axes, ticks, lines, stems, shaded bands, heat maps, markers).
// Each call redraws one panel from a plain description; the page redraws every panel on every change.

const NS = 'http://www.w3.org/2000/svg';
const MARGIN = { left: 50, right: 10, top: 12, bottom: 36 }; // room for tick labels and axis titles

// Round numbers for the axis ticks between lo and hi (about n of them).
export function niceTicks(lo, hi, n = 5) {
  const raw = (hi - lo) / n; // the step if any step were allowed
  const mag = 10 ** Math.floor(Math.log10(raw)); // its order of magnitude
  const step = [1, 2, 2.5, 5, 10].map((f) => f * mag).find((s) => s >= raw); // the first round step that is big enough
  const first = Math.ceil(lo / step - 1e-9) * step;
  const ticks = [];
  for (let t = first; t <= hi + step * 1e-9; t += step) ticks.push(Math.abs(t) < step * 1e-9 ? 0 : t);
  return ticks;
}

// A round upper limit for an axis that has to hold vmax (at least floor).
export function niceMax(vmax, floor = 1) {
  const v = Math.max(vmax, floor);
  const mag = 10 ** Math.floor(Math.log10(v)); // order of magnitude
  return [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].map((f) => f * mag).find((s) => s >= v * 0.999);
}

// Create an SVG element with attributes.
function el(name, attrs = {}, parent = null) {
  const node = document.createElementNS(NS, name);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (parent) parent.appendChild(node);
  return node;
}

// Write text with a small markup: _{...} subscript, ^{...} superscript, *...* italic (for symbols).
export function richText(node, text) {
  const parts = text.split(/(_\{[^}]*\}|\^\{[^}]*\}|\*[^*]+\*)/).filter(Boolean);
  let shift = 0; // the current baseline shift, so that the next piece returns to the baseline
  for (const part of parts) {
    const span = el('tspan', {}, node);
    let dy = 0;
    if (part.startsWith('_{')) { dy = 0.3; span.textContent = part.slice(2, -1); span.setAttribute('font-size', '0.78em'); }
    else if (part.startsWith('^{')) { dy = -0.4; span.textContent = part.slice(2, -1); span.setAttribute('font-size', '0.78em'); }
    else if (part.startsWith('*')) { span.textContent = part.slice(1, -1); span.setAttribute('font-style', 'italic'); }
    else span.textContent = part;
    const move = dy - shift; // from the previous baseline to this one
    if (move !== 0) span.setAttribute('dy', `${move}em`);
    shift = dy;
  }
  if (shift !== 0) el('tspan', { dy: `${-shift}em` }, node).textContent = '​'; // back to the baseline
  return node;
}

// Format a tick value without trailing zeros.
const fmt = (v) => (Math.abs(v) >= 100 ? v.toFixed(0) : String(Number(v.toPrecision(3))));
// A tick is a number or {v, label}.
const tickValue = (t) => (typeof t === 'number' ? t : t.v);
const tickLabel = (t) => (typeof t === 'number' ? fmt(t) : t.label);

// Draw one panel.  spec: {xlim, ylim, xlabel, ylabel, xticks?, yticks?, marginLeft?, images, bands, series, stems,
// vlines, hlines, notes}.  Returns the mapping between data and pixels, used by the page to read the cursor.
export function drawPlot(svg, spec) {
  const box = svg.getBoundingClientRect();
  const W = Math.max(box.width, 120); // drawing size in CSS pixels
  const H = Math.max(box.height, 100);
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.replaceChildren();
  const left = spec.marginLeft || MARGIN.left;
  const top = MARGIN.top;
  const [x0, x1] = spec.xlim;
  const [y0, y1] = spec.ylim;
  const pw = W - left - MARGIN.right; // plotting area
  const ph = H - top - MARGIN.bottom;
  const X = (x) => left + ((x - x0) / (x1 - x0)) * pw; // data -> pixel
  const Y = (y) => top + (1 - (y - y0) / (y1 - y0)) * ph;
  const clipId = `clip-${svg.id}`;
  const clip = el('clipPath', { id: clipId }, el('defs', {}, svg));
  el('rect', { x: left, y: top, width: pw, height: ph }, clip);

  const images = el('g', { 'clip-path': `url(#${clipId})` }, svg);
  for (const im of spec.images || []) { // heat maps: an image stretched over a data rectangle
    el('image', {
      href: im.href, x: X(im.x0), y: Y(im.y1), width: X(im.x1) - X(im.x0), height: Y(im.y0) - Y(im.y1),
      preserveAspectRatio: 'none',
    }, images);
  }
  const grid = !(spec.images && spec.images.length); // no grid lines over a heat map

  // ticks and grid lines
  const axes = el('g', { class: 'axes' }, svg);
  for (const t of spec.xticks || niceTicks(x0, x1, Math.max(3, Math.round(pw / 55)))) {
    const v = tickValue(t);
    if (grid) el('line', { class: 'grid', x1: X(v), x2: X(v), y1: top, y2: top + ph }, axes);
    el('line', { class: 'tick', x1: X(v), x2: X(v), y1: top + ph, y2: top + ph + 4 }, axes);
    el('text', { class: 'ticklabel', x: X(v), y: top + ph + 15, 'text-anchor': 'middle' }, axes).textContent = tickLabel(t);
  }
  for (const t of spec.yticks || niceTicks(y0, y1, Math.max(3, Math.round(ph / 34)))) {
    const v = tickValue(t);
    if (grid) el('line', { class: 'grid', x1: left, x2: left + pw, y1: Y(v), y2: Y(v) }, axes);
    el('line', { class: 'tick', x1: left - 4, x2: left, y1: Y(v), y2: Y(v) }, axes);
    el('text', { class: 'ticklabel', x: left - 6, y: Y(v) + 3.5, 'text-anchor': 'end' }, axes).textContent = tickLabel(t);
  }
  el('rect', { class: 'frame', x: left, y: top, width: pw, height: ph }, axes);
  richText(el('text', { class: 'axislabel', x: left + pw / 2, y: H - 4, 'text-anchor': 'middle' }, axes), spec.xlabel);
  richText(el('text', {
    class: 'axislabel', 'text-anchor': 'middle', transform: `translate(12 ${top + ph / 2}) rotate(-90)`,
  }, axes), spec.ylabel);

  const data = el('g', { 'clip-path': `url(#${clipId})` }, svg);
  for (const b of spec.bands || []) { // shaded intervals of x
    const rect = el('rect', { class: b.cls, x: X(b.from), y: top, width: Math.max(0, X(b.to) - X(b.from)) + 0.5, height: ph }, data);
    if (b.opacity != null) rect.setAttribute('fill-opacity', b.opacity);
  }
  for (const h of spec.hlines || []) {
    el('line', { class: h.cls, x1: left, x2: left + pw, y1: Y(h.y), y2: Y(h.y) }, data);
  }
  for (const v of spec.vlines || []) {
    el('line', { class: v.cls, x1: X(v.x), x2: X(v.x), y1: top, y2: top + ph }, data);
  }
  for (const s of spec.series || []) { // lines; points with non-finite y break the line
    let d = '';
    let pen = false;
    s.x.forEach((x, i) => {
      const y = s.y[i];
      if (!Number.isFinite(y)) { pen = false; return; }
      const yy = Math.min(Math.max(y, y0 - (y1 - y0)), y1 + (y1 - y0)); // keep far points near the frame
      d += `${pen ? 'L' : 'M'}${X(x).toFixed(1)},${Y(yy).toFixed(1)}`;
      pen = true;
    });
    el('path', { class: s.cls, d }, data);
  }
  for (const s of spec.stems || []) { // point masses: a line from the bottom with an arrow head
    const tip = Math.max(Y(Math.min(s.height, y1)), top + 1);
    const base = s.base != null ? Y(s.base) : Y(0);
    el('line', { class: `stem ${s.cls}`, x1: X(s.x), x2: X(s.x), y1: base, y2: tip }, data);
    el('path', { class: `stemhead ${s.cls}`, d: `M${X(s.x) - 3.5},${tip + 6}L${X(s.x)},${tip}L${X(s.x) + 3.5},${tip + 6}Z` }, data);
  }
  for (const d of spec.dots || []) { // points
    if (Number.isFinite(d.y)) el('circle', { class: d.cls, cx: X(d.x), cy: Y(d.y), r: d.r || 2.3 }, data);
  }
  const labels = el('g', {}, svg); // text on top of everything, outside the clip
  for (const t of spec.notes || []) {
    const anchor = t.anchor || 'start';
    const px = t.px != null ? left + t.px * pw : X(t.x); // position in data or as a fraction of the frame
    const py = t.py != null ? top + t.py * ph : Y(t.y);
    richText(el('text', { class: `note ${t.cls || ''}`, x: px, y: py, 'text-anchor': anchor }, labels), t.text);
  }
  return {
    X, Y, left, top, width: pw, height: ph,
    xFromPixel: (px) => x0 + ((px - left) / pw) * (x1 - x0), // pixel -> data
    yFromPixel: (py) => y0 + (1 - (py - top) / ph) * (y1 - y0),
  };
}

// Color maps of the pictures.  Light theme: the paper's white-to-dark maps (matplotlib's Oranges and Greys, and white
// to the star color to black).  Dark theme: from the dark panel background, light meaning "more".
const COLORMAPS = {
  light: {
    oranges: ['#fff5eb', '#fee6ce', '#fdd0a2', '#fdae6b', '#fd8d3c', '#f16913', '#d94801', '#a63603', '#7f2704'],
    greys: ['#ffffff', '#f0f0f0', '#d9d9d9', '#bdbdbd', '#969696', '#737373', '#525252', '#252525', '#000000'],
    young: ['#ffffff', '#2563eb', '#0b0b0b'],
    old: ['#ffffff', '#c62828', '#0b0b0b'],
  },
  dark: {
    oranges: ['#131416', '#33261c', '#5a3416', '#8a4511', '#bb5a0d', '#e07a10', '#f59e0b', '#fbbf24', '#fde68a'],
    greys: ['#131416', '#2a2f37', '#3f454f', '#59606b', '#767d88', '#959ba5', '#b6bbc3', '#d8dbe0', '#f5f6f8'],
    young: ['#131416', '#2f62d9', '#c7d8ff'],
    old: ['#131416', '#d03a3a', '#ffd0d0'],
  },
};

// The stops of a named color map in a theme ('light' or 'dark').
export function colormap(name, theme) {
  return COLORMAPS[theme === 'dark' ? 'dark' : 'light'][name];
}

// Interpolate a list of hex colors at u in [0, 1]; returns [r, g, b].
export function colorAt(stops, u) {
  const x = Math.min(Math.max(Number.isFinite(u) ? u : 1, 0), 1) * (stops.length - 1);
  const i = Math.min(Math.floor(x), stops.length - 2);
  const f = x - i;
  const rgb = (h) => [1, 3, 5].map((o) => parseInt(h.slice(o, o + 2), 16));
  const [a, b] = [rgb(stops[i]), rgb(stops[i + 1])];
  return a.map((c, j) => Math.round(c + f * (b[j] - c)));
}

// A picture as a PNG data URL: rows[i][j] (row 0 at the bottom) mapped through value -> [0, 1] -> color (256 levels).
export function heatmapURL(rows, toUnit, stops) {
  // rows: an array of rows, or {flat, width} with the rows one after another
  const w = rows.width || rows[0].length;
  const h = rows.width ? rows.flat.length / w : rows.length;
  const value = rows.width ? (i, j) => rows.flat[i * w + j] : (i, j) => rows[i][j];
  const lut = new Uint8ClampedArray(256 * 3); // the color map at 256 levels, looked up per pixel
  for (let q = 0; q < 256; q++) lut.set(colorAt(stops, q / 255), q * 3);
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  const img = ctx.createImageData(w, h);
  for (let i = 0; i < h; i++) {
    for (let j = 0; j < w; j++) {
      const u = toUnit(value(i, j));
      const q = 3 * Math.round(255 * Math.min(Math.max(Number.isFinite(u) ? u : 1, 0), 1));
      const o = ((h - 1 - i) * w + j) * 4; // row 0 drawn at the bottom
      img.data[o] = lut[q];
      img.data[o + 1] = lut[q + 1];
      img.data[o + 2] = lut[q + 2];
      img.data[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return canvas.toDataURL();
}

// ==== controls: sliders and the star formation history controls, shared by the two tabs.
// A slider shows its value in an editable number field (Enter applies, clamped to the range); a double click on the
// slider or the reset glyph returns it to its default; a changed value is marked; a one-line hint says what raising
// the parameter does (as a tooltip, and visible while the control has focus).

// Two decimals, three below 0.1, one at 10 or more, none at 1000 or more.
export const fmtParam = (v) => v.toFixed(v >= 1000 ? 0 : v >= 10 ? 1 : v > 0 && v < 0.1 ? 3 : 2);
const close = (a, b) => Math.abs(a - b) <= 1e-9 * Math.max(1, Math.abs(b));

// A slider inside `node`: p = {sym, plain, min, max, step | log, unit, scale, def, hint} (min, max and def in the units
// shown; the parameter is the shown value times `scale`).  onInput(value) receives the parameter.  Returns {set}.
export function slider(node, id, p, onInput) {
  const scale = p.scale || 1;
  const range = p.log
    ? `min="${Math.log10(p.min)}" max="${Math.log10(p.max)}" step="0.005"` // log slider over decades
    : `min="${p.min}" max="${p.max}" step="${p.step}"`;
  node.classList.add('control');
  if (p.hint) node.title = p.hint;
  node.innerHTML = `<label class="clabel" for="${id}">${p.sym}, <span class="plain">${p.plain}</span></label>`
    + `<span class="valuebox"><button type="button" class="undo" title="Back to the default" aria-label="Back to the default">↺</button>`
    + `<input type="number" class="num" id="${id}-num" step="any" min="${p.min}" max="${p.max}" aria-label="${p.plain}">`
    + `${p.unit ? `<span class="unit">${p.unit}</span>` : ''}</span>`
    + `<input type="range" id="${id}" ${range}>${p.hint ? `<span class="hint">${p.hint}</span>` : ''}`;
  const input = node.querySelector('input[type="range"]');
  const num = node.querySelector('.num');
  const send = (shown) => onInput(Math.min(Math.max(shown, p.min), p.max) * scale); // clamped to the range
  input.addEventListener('input', () => {
    const x = Number(input.value);
    send(p.log ? Number((10 ** x).toPrecision(3)) : x); // slider position -> value
  });
  input.addEventListener('dblclick', () => send(p.def));
  node.querySelector('.undo').addEventListener('click', () => send(p.def));
  num.addEventListener('change', () => { // Enter or leaving the field applies a typed value
    const v = Number(num.value);
    if (num.value.trim() !== '' && Number.isFinite(v)) send(v);
  });
  num.addEventListener('keydown', (e) => { if (e.key === 'Enter') num.blur(); });
  return {
    set(value, disabled = false) {
      const shown = value / scale;
      const position = p.log ? Math.log10(shown) : shown;
      if (Math.abs(Number(input.value) - position) > 1e-9) input.value = position;
      if (document.activeElement !== num) num.value = fmtParam(shown);
      input.disabled = disabled;
      num.disabled = disabled;
      node.classList.toggle('disabled', disabled);
      node.classList.toggle('changed', p.def !== undefined && !close(shown, p.def)); // differs from the default
    },
  };
}

// The SFH selector with each choice's parameters (and, for the bursty choice, its seed).
// onChange(changes) receives a partial SFH.  Returns {set(sfh)}.
export function sfhControls(node, prefix, onChange, defaultChoice) {
  node.innerHTML = `
    <div class="control" title="The star formation history weights the stellar ages">
      <label class="clabel" for="${prefix}-sfh">Star formation history</label>
      <select id="${prefix}-sfh">${CHOICES.map(([v, l]) => `<option value="${v}">${l}</option>`).join('')}</select>
    </div>
    <div class="sfhparams">
      ${Object.keys(SFH_PARAMS).map((k) => `<div data-k="${k}"></div>`).join('')}
      <label class="check" data-for="exp" title="Turn the exponential around: most stars formed long ago">
        <input type="checkbox" id="${prefix}-falling"> declining toward today, exp(+<i>t</i>/<i>τ</i>)</label>
      <div class="control seedrow" data-for="bursty" title="Another random history with the same statistics">
        <label class="clabel" for="${prefix}-seed">seed</label>
        <span class="seedbox"><input type="number" id="${prefix}-seed" class="num seed" min="0" max="999999" step="1">
          <button type="button" id="${prefix}-newseed">New seed</button></span>
      </div>
    </div>`;
  const select = node.querySelector('select');
  const seed = node.querySelector(`#${prefix}-seed`);
  const falling = node.querySelector(`#${prefix}-falling`);
  select.addEventListener('change', () => onChange({ choice: select.value }));
  falling.addEventListener('change', () => onChange({ falling: falling.checked }));
  seed.addEventListener('change', () => {
    const v = Math.round(Number(seed.value));
    if (Number.isFinite(v) && v >= 0) onChange({ seed: Math.min(v, 999999) }); // a valid seed; otherwise the old one stays
  });
  node.querySelector(`#${prefix}-newseed`).addEventListener('click', () => onChange({ seed: Math.floor(Math.random() * 1e6) }));
  const sliders = Object.fromEntries(Object.entries(SFH_PARAMS).map(([k, p]) => [k,
    slider(node.querySelector(`[data-k="${k}"]`), `${prefix}-${k}`, p, (v) => onChange({ [k]: v }))]));
  const label = node.querySelector('label.clabel');
  return {
    set(s) {
      select.value = s.choice;
      label.parentElement.classList.toggle('changed', s.choice !== defaultChoice);
      if (document.activeElement !== seed) seed.value = s.seed;
      falling.checked = Boolean(s.falling);
      for (const [k, sl] of Object.entries(sliders)) {
        sl.set(s[k]);
        node.querySelector(`[data-k="${k}"]`).hidden = SFH_PARAMS[k].choice !== s.choice; // only this choice's parameters
      }
      for (const el of node.querySelectorAll('[data-for]')) el.hidden = el.dataset.for !== s.choice;
    },
  };
}

// ==== sfh_panel: the star formation history panel of both tabs: SFR / mean SFR against lookback time, both on log axes.

const TIME_TICKS = [[6, '1 Myr'], [7, '10 Myr'], [8, '100 Myr'], [9, '1 Gyr'], [10, '10 Gyr']].map(([v, label]) => ({ v, label }));
const RATE_TICKS = [-2, -1, 0, 1, 2].map((v) => ({ v, label: v % 2 === 0 ? String(10 ** v) : '' })); // every other label: the panel is short

// Draw the panel.  opts: {xlim, tbc (log yr), bins: {logAge, weights} (the age bins that sample the SFH, drawn as dots),
// markers: [{logAge, cls}] (vertical lines, e.g. the two ages of the Synthetic galaxy tab), cursor (log yr)}.
export function drawSfhPanel(svg, sfh, opts) {
  const curve = sfhCurve(sfh);
  const spec = {
    xlim: opts.xlim, ylim: [-2, 2], xticks: TIME_TICKS.filter((t) => t.v >= opts.xlim[0] && t.v <= opts.xlim[1]),
    yticks: RATE_TICKS, xlabel: 'lookback time *t*', ylabel: 'SFR / mean SFR',
    hlines: [{ y: 0, cls: 'v-mark' }], vlines: [], notes: [], series: [], stems: [], dots: [],
  };
  if (opts.tbc != null) {
    spec.vlines.push({ x: opts.tbc, cls: 'v-tbc' });
    spec.notes.push({ x: opts.tbc, py: 0.08, text: ' *t*_{bc}', cls: 'young' });
  }
  if (opts.fesc) { // shade by the share of the light still inside its birth clouds, 1 - f_esc(t)
    spec.bands = [];
    const n = 60;
    for (let i = 0; i < n; i++) {
      const lo = opts.xlim[0] + ((opts.xlim[1] - opts.xlim[0]) * i) / n;
      const hi = opts.xlim[0] + ((opts.xlim[1] - opts.xlim[0]) * (i + 1)) / n;
      const inside = 1 - opts.fesc(10 ** ((lo + hi) / 2));
      if (inside > 0.01) spec.bands.push({ from: lo, to: hi, cls: 'band-fesc', opacity: 0.35 * inside });
    }
    spec.notes.push({ px: 0.02, py: 0.08, text: 'shaded: light still in its clouds', cls: 'young' });
  }
  for (const mk of opts.markers || []) spec.vlines.push({ x: mk.logAge, cls: mk.cls });
  if (opts.cursor != null) spec.vlines.push({ x: opts.cursor, cls: 'v-cursor' });
  if (curve.burst) { // a single age: an arrow
    spec.stems.push({ x: curve.burst, height: 1.6, base: -2, cls: 'l-ink' });
    spec.notes.push({ x: curve.burst, py: 0.08, anchor: 'end', text: 'all stars 5 Gyr old ' });
  } else {
    spec.series.push({ x: curve.logT, y: curve.y, cls: 'l-ink thin' });
    if (opts.bins) { // the SFR each age bin carries: its weight over its age (mass per dex / t)
      opts.bins.logAge.forEach((la, b) => {
        const rate = opts.bins.weights[b] / 10 ** la;
        if (rate > 0) spec.dots.push({ x: la, y: Math.log10(rate / curve.mean), cls: 'dot-bin' });
      });
    }
  }
  return drawPlot(svg, spec);
}

// ==== perf: render durations for the performance check: window.__perf[tab] holds the last 200 render times [ms] and
// window.__perf.firstRender the time of the first drawn frame since navigation start.
export function perfLog(tab, ms) {
  const perf = (window.__perf ||= {});
  if (perf.firstRender === undefined) perf.firstRender = performance.now();
  const list = (perf[tab] ||= []);
  list.push(ms);
  if (list.length > 200) list.shift();
}
