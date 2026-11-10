// plot.js: a few lines of SVG plotting for the explorer (axes, ticks, lines, stems, shaded bands, markers).
// Each call redraws one panel from a plain description; the page redraws every panel on every change.

const NS = 'http://www.w3.org/2000/svg';
const MARGIN = { left: 44, right: 10, top: 12, bottom: 36 }; // room for tick labels and axis titles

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

// Draw one panel.  spec: {xlim, ylim, xlabel, ylabel, xticks?, bands, series, stems, vlines, hlines, notes}.
// Returns the mapping between data and pixels, used by the page to read the cursor.
export function drawPlot(svg, spec) {
  const box = svg.getBoundingClientRect();
  const W = Math.max(box.width, 120); // drawing size in CSS pixels
  const H = Math.max(box.height, 100);
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.replaceChildren();
  const [x0, x1] = spec.xlim;
  const [y0, y1] = spec.ylim;
  const pw = W - MARGIN.left - MARGIN.right; // plotting area
  const ph = H - MARGIN.top - MARGIN.bottom;
  const X = (x) => MARGIN.left + ((x - x0) / (x1 - x0)) * pw; // data -> pixel
  const Y = (y) => MARGIN.top + (1 - (y - y0) / (y1 - y0)) * ph;
  const clipId = `clip-${svg.id}`;
  const clip = el('clipPath', { id: clipId }, el('defs', {}, svg));
  el('rect', { x: MARGIN.left, y: MARGIN.top, width: pw, height: ph }, clip);

  // ticks and grid lines
  const axes = el('g', { class: 'axes' }, svg);
  for (const t of spec.xticks || niceTicks(x0, x1, Math.max(3, Math.round(pw / 55)))) {
    el('line', { class: 'grid', x1: X(t), x2: X(t), y1: MARGIN.top, y2: MARGIN.top + ph }, axes);
    el('line', { class: 'tick', x1: X(t), x2: X(t), y1: MARGIN.top + ph, y2: MARGIN.top + ph + 4 }, axes);
    el('text', { class: 'ticklabel', x: X(t), y: MARGIN.top + ph + 15, 'text-anchor': 'middle' }, axes).textContent = fmt(t);
  }
  for (const t of niceTicks(y0, y1, Math.max(3, Math.round(ph / 34)))) {
    el('line', { class: 'grid', x1: MARGIN.left, x2: MARGIN.left + pw, y1: Y(t), y2: Y(t) }, axes);
    el('line', { class: 'tick', x1: MARGIN.left - 4, x2: MARGIN.left, y1: Y(t), y2: Y(t) }, axes);
    el('text', { class: 'ticklabel', x: MARGIN.left - 6, y: Y(t) + 3.5, 'text-anchor': 'end' }, axes).textContent = fmt(t);
  }
  el('rect', { class: 'frame', x: MARGIN.left, y: MARGIN.top, width: pw, height: ph }, axes);
  richText(el('text', { class: 'axislabel', x: MARGIN.left + pw / 2, y: H - 4, 'text-anchor': 'middle' }, axes), spec.xlabel);
  richText(el('text', {
    class: 'axislabel', 'text-anchor': 'middle', transform: `translate(11 ${MARGIN.top + ph / 2}) rotate(-90)`,
  }, axes), spec.ylabel);

  const data = el('g', { 'clip-path': `url(#${clipId})` }, svg);
  for (const b of spec.bands || []) { // shaded intervals of x
    el('rect', { class: b.cls, x: X(b.from), y: MARGIN.top, width: Math.max(0, X(b.to) - X(b.from)), height: ph }, data);
  }
  for (const h of spec.hlines || []) {
    el('line', { class: h.cls, x1: MARGIN.left, x2: MARGIN.left + pw, y1: Y(h.y), y2: Y(h.y) }, data);
  }
  for (const v of spec.vlines || []) {
    el('line', { class: v.cls, x1: X(v.x), x2: X(v.x), y1: MARGIN.top, y2: MARGIN.top + ph }, data);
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
  for (const s of spec.stems || []) { // point masses: a line from zero with an arrow head
    const top = Math.max(Y(Math.min(s.height, y1)), MARGIN.top + 1);
    el('line', { class: `stem ${s.cls}`, x1: X(s.x), x2: X(s.x), y1: Y(0), y2: top }, data);
    el('path', { class: `stemhead ${s.cls}`, d: `M${X(s.x) - 3.5},${top + 6}L${X(s.x)},${top}L${X(s.x) + 3.5},${top + 6}Z` }, data);
  }
  const labels = el('g', {}, svg); // text on top of everything, outside the clip
  for (const t of spec.notes || []) {
    const anchor = t.anchor || 'start';
    const px = t.px != null ? MARGIN.left + t.px * pw : X(t.x); // position in data or as a fraction of the frame
    const py = t.py != null ? MARGIN.top + t.py * ph : Y(t.y);
    richText(el('text', { class: `note ${t.cls || ''}`, x: px, y: py, 'text-anchor': anchor }, labels), t.text);
  }
  return { X, Y, xFromPixel: (px) => x0 + ((px - MARGIN.left) / pw) * (x1 - x0), left: MARGIN.left, width: pw };
}
