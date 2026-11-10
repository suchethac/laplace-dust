// sfh_panel.js: the star formation history panel of both tabs: SFR / mean SFR against lookback time, both on log axes.
import { drawPlot } from './plot.js';
import { sfhCurve } from './sfh.js';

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
