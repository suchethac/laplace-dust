// theme.js: the Auto / Light / Dark switch.  Auto follows prefers-color-scheme; Light and Dark set data-theme on <html>,
// which overrides the media query in style.css.  The choice is remembered in localStorage (not in the URL).
const KEY = 'laplace-dust-theme';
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

function apply(choice) {
  if (choice === 'auto') delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = choice;
  for (const b of document.querySelectorAll('[data-themechoice]')) b.setAttribute('aria-pressed', String(b.dataset.themechoice === choice));
  for (const f of listeners) f(activeTheme());
}

// Call f(theme) whenever the theme in effect changes.
export function onThemeChange(f) {
  listeners.push(f);
}

// Wire the three buttons and apply the remembered choice.
export function setupThemeSwitch() {
  for (const b of document.querySelectorAll('[data-themechoice]')) {
    b.addEventListener('click', () => {
      try {
        if (b.dataset.themechoice === 'auto') window.localStorage.removeItem(KEY);
        else window.localStorage.setItem(KEY, b.dataset.themechoice);
      } catch {
        // storage blocked: the choice holds for this visit only
      }
      apply(b.dataset.themechoice);
    });
  }
  media.addEventListener('change', () => { if (!document.documentElement.dataset.theme) apply('auto'); });
  apply(stored());
}

// Apply the remembered choice before the first paint (called from the module's top level).
const early = stored();
if (early !== 'auto') document.documentElement.dataset.theme = early;
