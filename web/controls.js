// controls.js: sliders and the star formation history controls, shared by the two tabs.
// A slider shows its value in an editable number field (Enter applies, clamped to the range); a double click on the
// slider or the reset glyph returns it to its default; a changed value is marked; a one-line hint says what raising
// the parameter does (as a tooltip, and visible while the control has focus).
import { CHOICES, SFH_PARAMS } from './sfh.js';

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
