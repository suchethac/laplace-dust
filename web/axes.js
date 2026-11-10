// axes.js: axis ranges, labels and wavelength marks shared by the two tabs, so that the same quantity is drawn the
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
