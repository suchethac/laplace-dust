// invert.js: the density of columns P(tau) from its Laplace transform T(k), by the fixed Talbot method (Abate & Valko
// 2004), for the families whose density has no closed form (stable with p other than 1/2, tempered stable).
//     P(tau) ~ (r/M) [ T(r) e^{r tau} / 2 + sum_{j=1}^{M-1} Re( e^{tau s_j} T(s_j) (1 + i sigma_j) ) ],
//     r = 2M / (5 tau),  s_j = r theta_j (cot theta_j + i),  theta_j = j pi / M,
//     sigma_j = theta_j + (theta_j cot theta_j - 1) cot theta_j.
// T is given as a function of a complex opacity {re, im} returning {re, im}.

export const M_TALBOT = 18; // enough nodes for double precision with this contour

// Small complex helpers.
export const cx = {
  add: (a, b) => ({ re: a.re + b.re, im: a.im + b.im }),
  mul: (a, b) => ({ re: a.re * b.re - a.im * b.im, im: a.re * b.im + a.im * b.re }),
  exp: (a) => { const e = Math.exp(a.re); return { re: e * Math.cos(a.im), im: e * Math.sin(a.im) }; },
  pow: (a, p) => { // principal power: |a|^p e^{i p arg a}
    const r = Math.hypot(a.re, a.im);
    if (r === 0) return { re: 0, im: 0 };
    const t = Math.atan2(a.im, a.re);
    return { re: r ** p * Math.cos(p * t), im: r ** p * Math.sin(p * t) };
  },
  scale: (a, s) => ({ re: a.re * s, im: a.im * s }),
};

// The density at one column tau > 0.
export function talbotDensity(Tc, tau, M = M_TALBOT) {
  const r = (2 * M) / (5 * tau);
  let sum = 0.5 * Tc({ re: r, im: 0 }).re * Math.exp(r * tau);
  for (let j = 1; j < M; j++) {
    const th = (j * Math.PI) / M;
    const cot = Math.cos(th) / Math.sin(th);
    const s = { re: r * th * cot, im: r * th }; // a point on the Talbot contour
    const sigma = th + (th * cot - 1) * cot;
    const term = cx.mul(cx.mul(cx.exp(cx.scale(s, tau)), Tc(s)), { re: 1, im: sigma });
    sum += term.re;
  }
  return (r / M) * sum;
}

// The Chernoff bound on the mass below tau, P(tau_V < tau) <= min_k e^{k tau} T(k): where it is negligible the density
// is set to zero (there the contour samples T far into the left half-plane and the inversion overflows).
function massBelow(Treal, tau) {
  let best = 1;
  for (let c = 1; c <= 400; c *= 1.5) best = Math.min(best, Math.exp(c) * Treal(c / tau));
  return best;
}

// The density on a grid of columns, and whether it can be trusted: finite and not clearly negative.
// Tc is T at a complex opacity, Treal at a real one.
export function numericalDensity(Tc, Treal, x) {
  const y = x.map((t) => (!(t > 0) ? NaN : massBelow(Treal, t) < 1e-8 ? 0 : talbotDensity(Tc, t)));
  const finite = y.filter(Number.isFinite);
  const peak = Math.max(...finite.map(Math.abs));
  const ok = finite.length > 0.9 * (x.length - 1) && finite.every((v) => v > -1e-3 * peak);
  return { y: y.map((v) => (Number.isFinite(v) ? Math.max(v, 0) : NaN)), ok };
}
