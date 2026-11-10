// theme.js: one button that cycles the color theme auto -> light -> dark (as the Furo documentation theme does).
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
