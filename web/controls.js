// controls.js: sliders and the star formation history controls, shared by the two tabs.
import { CHOICES } from './sfh.js';

// Two decimals, three below 0.1, one above 10.
export const fmtParam = (v) => v.toFixed(v >= 10 ? 1 : v > 0 && v < 0.1 ? 3 : 2);

// A slider inside `node`: {sym, plain, min, max, step, log, unit, scale, digits}; onInput(value) receives the parameter.
// Returns {set(value, disabled)} to put a value into it.
export function slider(node, id, p, onInput) {
  const range = p.log
    ? `min="${Math.log10(p.min)}" max="${Math.log10(p.max)}" step="0.005"` // log slider over decades
    : `min="${p.min}" max="${p.max}" step="${p.step}"`;
  node.classList.add('control');
  node.innerHTML = `<label class="clabel" for="${id}">${p.sym}, <span class="plain">${p.plain}</span></label>`
    + `<output for="${id}"></output><input type="range" id="${id}" ${range}>`;
  const input = node.querySelector('input');
  const output = node.querySelector('output');
  input.addEventListener('input', () => {
    const x = Number(input.value);
    onInput(p.log ? Number((10 ** x).toPrecision(3)) : x * (p.scale || 1)); // slider position -> parameter
  });
  return {
    set(value, disabled = false) {
      const position = p.log ? Math.log10(value) : value / (p.scale || 1);
      if (Math.abs(Number(input.value) - position) > 1e-9) input.value = position;
      const shown = p.scale ? value / p.scale : value;
      output.textContent = p.unit ? `${shown.toFixed(p.digits ?? 1)} ${p.unit}` : fmtParam(shown);
      input.disabled = disabled;
      node.classList.toggle('disabled', disabled);
    },
  };
}

// The SFH selector with the bursty controls (seed, scatter, break timescale) shown only for the bursty choice.
// onChange(changes) receives a partial SFH {choice | seed | sigma | tbreak}.  Returns {set(sfh)}.
export function sfhControls(node, prefix, onChange) {
  node.innerHTML = `
    <div class="control">
      <label class="clabel" for="${prefix}-sfh">Star formation history</label>
      <select id="${prefix}-sfh">${CHOICES.map(([v, l]) => `<option value="${v}">${l}</option>`).join('')}</select>
    </div>
    <div class="bursty">
      <div class="control seedrow">
        <label class="clabel" for="${prefix}-seed">seed</label>
        <span class="seedbox"><input type="number" id="${prefix}-seed" min="0" max="999999" step="1">
          <button type="button" id="${prefix}-newseed">New seed</button></span>
      </div>
      <div data-k="sigma"></div>
      <div data-k="tbreak"></div>
    </div>`;
  const select = node.querySelector('select');
  const seed = node.querySelector(`#${prefix}-seed`);
  const bursty = node.querySelector('.bursty');
  select.addEventListener('change', () => onChange({ choice: select.value }));
  seed.addEventListener('change', () => {
    const v = Math.round(Number(seed.value));
    if (Number.isFinite(v) && v >= 0) onChange({ seed: v }); // a valid seed; otherwise the old one stays
  });
  node.querySelector(`#${prefix}-newseed`).addEventListener('click', () => onChange({ seed: Math.floor(Math.random() * 1e6) }));
  const sigma = slider(node.querySelector('[data-k="sigma"]'), `${prefix}-sigma`,
    { sym: '<i>σ</i>', plain: 'scatter of log SFR [dex]', min: 0, max: 1, step: 0.01 }, (v) => onChange({ sigma: v }));
  const tbreak = slider(node.querySelector('[data-k="tbreak"]'), `${prefix}-tbreak`,
    { sym: '<i>τ</i><sub>break</sub>', plain: 'break timescale', min: 10, max: 3000, log: true, unit: 'Myr', digits: 0 },
    (v) => onChange({ tbreak: v }));
  return {
    set(s) {
      select.value = s.choice;
      if (document.activeElement !== seed) seed.value = s.seed;
      sigma.set(s.sigma);
      tbreak.set(s.tbreak);
      bursty.hidden = s.choice !== 'bursty';
    },
  };
}
