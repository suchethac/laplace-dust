// app.js: loads the tables, starts the tabs, switches between them, and keeps the view in the URL hash
// (#tab=gal&g.column=3&f.eta=1.2 ...) so that a view can be shared by copying the address and survives a reload.
// Only the default tab's code and data load first; another tab's module (and its data) is fetched when it first opens.
import { createFiducialTab } from './parametric.js';
import { onThemeChange, setupThemeSwitch } from './ui.js';

const $ = (sel) => document.querySelector(sel);
const PREFIX = { fid: 'f', gal: 'g' }; // URL prefix of each tab's parameters
let tabs = {};
let current = 'fid';
let hashTimer = null;

async function loadData() {
  const response = await fetch('data.json');
  if (!response.ok) throw new Error(`data.json: HTTP ${response.status}`);
  return response.json();
}

// The hash as {tab, fid: {...}, gal: {...}}.
function readHash() {
  const out = { tab: 'fid', fid: {}, gal: {} };
  for (const [key, value] of new URLSearchParams(window.location.hash.slice(1))) {
    if (key === 'tab' && (value === 'fid' || value === 'gal')) out.tab = value;
    for (const [tab, prefix] of Object.entries(PREFIX)) if (key.startsWith(`${prefix}.`)) out[tab][key.slice(2)] = value;
  }
  return out;
}

function writeHash() { // debounced: the URL follows the state without flooding the history
  clearTimeout(hashTimer);
  hashTimer = setTimeout(() => {
    const q = new URLSearchParams({ tab: current });
    for (const [tab, prefix] of Object.entries(PREFIX)) {
      for (const [k, v] of Object.entries(tabs[tab].urlState())) q.set(`${prefix}.${k}`, v);
    }
    history.replaceState(null, '', `#${q.toString()}`);
  }, 150);
}

// A tab whose module loads on first show; until then it keeps its URL parameters as they came.
function lazyTab(load, data, pending) {
  let tab = null;
  let loading = null;
  let wanted = false;
  return {
    urlState: () => (tab ? tab.urlState() : pending),
    schedule: () => tab && tab.schedule(),
    show(on) {
      wanted = on;
      if (tab) { tab.show(on); return; }
      if (!on || loading) return;
      loading = load().then((mod) => {
        tab = mod.createSyntheticTab(data, writeHash);
        tab.applyUrl(pending);
        tab.show(wanted);
      }).catch((err) => {
        $('#gal-loading').textContent = `Could not load this tab (${err.message}).`;
      });
    },
  };
}

function setupTabs(first) {
  const buttons = [...document.querySelectorAll('[role="tab"]')];
  const select = (name) => {
    current = name;
    for (const b of buttons) {
      const on = b.dataset.tab === name;
      b.setAttribute('aria-selected', String(on));
      b.tabIndex = on ? 0 : -1;
      $(`#${b.getAttribute('aria-controls')}`).hidden = !on;
      tabs[b.dataset.tab].show(on); // a hidden tab does not draw; it redraws when shown
    }
    writeHash();
  };
  buttons.forEach((b, i) => {
    b.addEventListener('click', () => select(b.dataset.tab));
    b.addEventListener('keydown', (e) => { // arrow keys move between the tabs
      const step = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0;
      if (step) { const next = buttons[(i + step + buttons.length) % buttons.length]; next.focus(); select(next.dataset.tab); }
    });
  });
  select(first);
}

function setupCopyLink() {
  const button = $('#copylink');
  button.addEventListener('click', async () => {
    writeHash();
    await new Promise((r) => setTimeout(r, 200)); // let the hash catch up
    try {
      await navigator.clipboard.writeText(window.location.href);
      button.textContent = 'Link copied';
    } catch {
      window.prompt('Copy this link:', window.location.href); // no clipboard access (e.g. plain http)
    }
    setTimeout(() => { button.textContent = 'Copy link'; }, 1500);
  });
}

async function main() {
  setupThemeSwitch(); // works even before the data arrive
  let data;
  try {
    data = await loadData();
  } catch (err) {
    $('#loading').textContent = `Could not load the model tables (${err.message}). `
      + 'Serve this folder over HTTP, for example with python3 -m http.server -d web 8000.';
    $('#loading').classList.add('error');
    return;
  }
  $('#loading').hidden = true;
  const start = readHash();
  tabs = { fid: createFiducialTab(data, writeHash), gal: lazyTab(() => import('./galaxy.js'), data, start.gal) };
  tabs.fid.applyUrl(start.fid);
  setupTabs(start.tab);
  setupCopyLink();
  onThemeChange(() => { tabs.fid.schedule(); tabs.gal.schedule(); }); // pictures are redrawn in the new colors
  $('#help').addEventListener('click', () => {
    const box = $('#idea');
    box.hidden = !box.hidden;
    $('#help').setAttribute('aria-expanded', String(!box.hidden));
  });
  let resizeTimer = null; // redraw when any plot changes size, debounced
  const observer = new ResizeObserver(() => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => { tabs.fid.schedule(); tabs.gal.schedule(); }, 60);
  });
  for (const plot of document.querySelectorAll('svg.plot')) observer.observe(plot);
}

main();
