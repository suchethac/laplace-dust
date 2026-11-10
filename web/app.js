// app.js: loads the tables, starts the two tabs, and switches between them.
import { createFiducialTab } from './fiducial.js';
import { createSyntheticTab } from './synthetic.js';

const $ = (sel) => document.querySelector(sel);

async function loadData() {
  const response = await fetch('data.json');
  if (!response.ok) throw new Error(`data.json: HTTP ${response.status}`);
  return response.json();
}

function setupTabs(tabs) {
  const buttons = [...document.querySelectorAll('[role="tab"]')];
  const select = (name) => {
    for (const b of buttons) {
      const on = b.dataset.tab === name;
      b.setAttribute('aria-selected', String(on));
      b.tabIndex = on ? 0 : -1;
      $(`#${b.getAttribute('aria-controls')}`).hidden = !on;
      tabs[b.dataset.tab].show(on); // a hidden tab does not draw; it redraws when shown
    }
  };
  buttons.forEach((b, i) => {
    b.addEventListener('click', () => select(b.dataset.tab));
    b.addEventListener('keydown', (e) => { // arrow keys move between the tabs
      const step = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0;
      if (step) { const next = buttons[(i + step + buttons.length) % buttons.length]; next.focus(); select(next.dataset.tab); }
    });
  });
  select('fid');
}

async function main() {
  let data;
  try {
    data = await loadData();
  } catch (err) {
    $('main').innerHTML = `<p>Could not load the model tables (${err.message}). `
      + 'Serve this folder over HTTP, for example with python3 -m http.server -d web 8000.</p>';
    throw err;
  }
  const tabs = { fid: createFiducialTab(data), gal: createSyntheticTab(data) };
  setupTabs(tabs);
  $('#help').addEventListener('click', () => {
    const box = $('#idea');
    box.hidden = !box.hidden;
    $('#help').setAttribute('aria-expanded', String(!box.hidden));
  });
  new ResizeObserver(() => { tabs.fid.schedule(); tabs.gal.schedule(); }).observe($('main'));
}

main();
