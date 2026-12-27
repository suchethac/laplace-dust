"""Figure 01 (fig:schematic): schematic of dust and stars of different ages. Panels (a) to (c) show a synthetic spiral seen at an
inclination: its dust, its young stars (younger than 100 Myr) and its old stars (older than 1 Gyr). Panel (d) shows edge-on sightlines:
those to young stars cross clumps, and those to the youngest also cross their birth clouds. An old star between clumps has only a thin
layer of dust on its sightline, an old star in front of the dust layer has no dust on its sightline, and one behind it has the whole
layer. Reads laplace_dust/data/figdata/01_galaxy_age.json.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm, to_rgb
from scipy.ndimage import gaussian_filter

from common import GALAXY_DUST, GALAXY_INK, GALAXY_OLD, GALAXY_OLD_END, GALAXY_OLD_RAMP, GALAXY_YOUNG, PALETTE, load_data, save_fig, style

style(size=8.5)
d = load_data("01_galaxy_age")
C_YOUNG, C_OLD, C_INK = GALAXY_YOUNG, GALAXY_OLD, PALETTE["ink"]
X0, X1, Z0, Z1, NX, NZ = -5.0, 5.0, -1.25, 1.25, 1600, 560
ZTOP = Z1 + 1.65  # image drawn up to the top of the panel
ARMS = (-3.5, -1.15, 1.45, 3.65)  # where the arms cross the plane of the drawing


def stretch(img, soft):
    """Arcsinh intensity stretch of img with softening soft, normalized to a maximum of 1."""
    return np.arcsinh(soft * img / img.max()) / np.arcsinh(soft)


def face_on(fig, gs):
    """Draw the face-on panels (dust, young stars, old stars) into grid gs of fig."""
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(d["tau_d"], cmap="Greys", norm=PowerNorm(0.5, vmin=0, vmax=d["tau_d_vmax"]), origin="lower")
    ax.set_axis_off()
    ax.set_title("(a) Dust", pad=2, fontsize=8.5)
    for j, (img, label, c, soft) in enumerate([(d["young"], "(b) Young stars", C_YOUNG, 30), (d["old"], "(c) Old stars", C_OLD, 15)]):
        ax = fig.add_subplot(gs[0, j + 1])
        ax.imshow(stretch(img, soft), cmap=LinearSegmentedColormap.from_list("s", ["white", c, GALAXY_INK]), vmin=0, vmax=1.05, origin="lower")
        ax.set_axis_off()
        ax.set_title(label, color=c, pad=2, fontsize=8.5)


def fields(rng):
    """Synthetic edge-on maps of old stars, young stars and dust optical depth, from the random generator rng."""
    x = np.linspace(X0, X1, NX)[None, :]
    z = np.linspace(Z0, ZTOP, NZ)[:, None]
    disk = np.exp(-np.abs(x) / 2.3)
    old = disk * (1 / np.cosh(z / 0.2) ** 2 + 0.3 * np.exp(-np.abs(z) / 0.5))
    r = np.hypot(x, z / 0.78)
    old = old + 1.3 * np.exp(-(r / 0.45) ** 0.9)
    old = old * np.exp(-(np.abs(x) / 4.9) ** 8) * np.exp(-(np.maximum(np.abs(z) - 0.6, 0) / 0.35) ** 2)  # soft fade to white at the edges
    young = 0.25 * disk * (1 / np.cosh(z / 0.05) ** 2) * (np.abs(x) < 4.6)
    cl = np.zeros((NZ, NX))
    px = (NX - 1) / (X1 - X0)
    pz = (NZ - 1) / (ZTOP - Z0)
    for a in ARMS:
        for _ in range(9):
            xi, zi = a + rng.normal(0, 0.28), rng.normal(0, 0.045)
            cl[int((zi - Z0) * pz), int((xi - X0) * px)] += rng.uniform(0.4, 1.0)
    young = young + gaussian_filter(cl, (3.5, 3.5)) * 120 + gaussian_filter(cl, (12, 12)) * 60  # cluster cores and glow
    noise = gaussian_filter(rng.normal(size=(NZ, NX)), (4, 26))
    noise = (noise - noise.mean()) / noise.std()
    tau = 1.3 * np.exp(-np.abs(x) / 2.6) * np.exp(-(z / 0.095) ** 2) * np.exp(1.2 * noise - 0.7)
    arm = sum(np.exp(-((x - a) / 0.45) ** 2) for a in ARMS)
    tau = tau * (0.45 + 1.1 * arm) * (np.abs(x) < 4.8)
    return old, young, tau


def render(old, young, tau):
    """RGB edge-on image from old and young star maps, attenuated by the dust map tau."""
    cm_old = LinearSegmentedColormap.from_list("o", ["white", GALAXY_OLD_RAMP, C_OLD, GALAXY_OLD_END])
    rgb = cm_old(stretch(old, 25) * 0.9)[..., :3]
    ay = np.clip(1.3 * stretch(young, 60), 0, 1)[..., None]
    rgb = rgb * (1 - ay) + np.array(to_rgb(C_YOUNG)) * ay
    T = np.exp(-1.4 * tau)[..., None]
    return rgb * T + np.array([0.16, 0.14, 0.13]) * (1 - T)


def ray(ax, x, z, c, text):
    """Draw a sightline with a marker (large star for young, small dot for old) and the label text at (x, z) on ax."""
    young = c == C_YOUNG
    for lw, al in ((9, 0.07), (5, 0.12), (2.2, 0.25), (0.9, 0.9)):
        core = lw < 1  # the old sightlines are dashed, so they read in greyscale too
        ax.plot([x, x], [z, Z1 + 0.42], color=c, lw=1.1 if (core and not young) else lw, alpha=al, solid_capstyle="round",
                ls=(0, (3, 1.6)) if (core and not young) else "-", zorder=5)
    ax.scatter([x], [z], s=90 if young else 16, marker="*" if young else "o", color=c, edgecolor="white", lw=0.6, zorder=7)
    ax.text(x, Z1 + 0.48, text, ha="center", va="bottom", fontsize=8, color=c, linespacing=0.95)


def edge_on(fig, gs):
    """Draw the edge-on panel (birth clouds, sightlines, observer arrow) into grid gs of fig."""
    ax = fig.add_subplot(gs[1, :])
    rng = np.random.default_rng(5)
    old, young, tau = fields(rng)
    ax.imshow(render(old, young, tau), extent=[X0, X1, Z0, ZTOP], origin="lower", aspect="auto", interpolation="bilinear", zorder=1)
    for (x, z) in [(-1.05, 0.0), (3.8, -0.01)]:  # birth clouds around the youngest clusters
        for rr, al in ((0.16, 0.25), (0.1, 0.45)):
            ax.add_patch(plt.Circle((x, z), rr, color=GALAXY_DUST, alpha=al, lw=0, zorder=3))
    ray(ax, -2.85, 0.0, C_YOUNG, "young")
    ray(ax, -1.05, 0.0, C_YOUNG, "youngest")
    ray(ax, 0.75, 0.03, C_OLD, "old,\nbetween\nclumps")
    ray(ax, 2.6, 0.5, C_OLD, "old,\nnear")
    ray(ax, 4.3, -0.42, C_OLD, "old,\nfar")
    ax.annotate("", xy=(-4.85, Z1 + 1.2), xytext=(-4.85, Z1 + 0.42), arrowprops=dict(arrowstyle="-|>", color=C_INK, lw=0.8))
    ax.text(-4.7, Z1 + 1.12, "observer", fontsize=8, color=C_INK, va="center", ha="left")
    ax.set_xlim(X0, X1)
    ax.set_ylim(Z0, ZTOP)
    ax.set_axis_off()
    ax.set_title("(d) Edge-on", pad=1, fontsize=8.5)


fig = plt.figure(figsize=(3.4, 2.7))  # one column, compact
gs = fig.add_gridspec(2, 3, left=0.01, right=0.99, top=0.94, bottom=0.01, height_ratios=[1.0, 1.0], wspace=0.04, hspace=0.12)
face_on(fig, gs)
edge_on(fig, gs)
save_fig(fig, "01_galaxy_age", pad=0.02)
