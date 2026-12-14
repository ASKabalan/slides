"""Slide version of the shell spacing figure of Kabalan et al. (2026c), Section 2.4: four ways of placing the shell
edges of a lightcone, and the number of particles in each shell.

Same geometry as the paper script fli-paper/figures/section_2/section_24/shell_spacing.py: one illustrative
eight-shell lightcone out to 1000 Mpc/h, the half side of a 2000 Mpc/h box at 512^3 with the observer at the centre.
Four laws: edges uniform in comoving distance, uniform in proper time (computed here, since jax-fli has no
proper-time spacing), uniform in scale factor, and equal volume with the outer shells floored at 70 Mpc/h. Top row:
the shells drawn to scale, coloured by shell index. Bottom: the mean particle count of each shell,
nbar 4/3 pi (r_far^3 - r_near^3), against shell index. No simulation is run.

Only the look changes, to the deck style of 2026_10_PhD/PhD/_common.py (slide_style): transparent background,
sans-serif type large enough for a projector, the deck palette, text as paths in the SVG.

Run with the environment of the paper repo, jax-fli taken from its working copy:
    PYTHONPATH=/home/wass/Projects/phd/field_level/jax-fli/src \
        /home/wass/Projects/phd/field_level/fli-paper/.venv/bin/python shell_spacing.py

Output (this directory): shell_spacing.svg
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from pathlib import Path

import jax

# float64 globally before jax_cosmo, as in the paper script
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import jax_cosmo as jc
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from jax_fli import resolve_geometry
from matplotlib.patches import Circle
from scipy.integrate import quad
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
OUT = HERE / "shell_spacing.svg"

# The deck palette, as in 2026_10_PhD/PhD/_common.py.
KW = "#C2560A"
KW2 = "#521463"
INK = "#2E2E2E"
BLUE = "#3B6FB6"
TEAL = "#2AA198"

MESH = 512
BOX = 2000.0
R_MAX = BOX / 2  # the observer sits at the centre, so the lightcone reaches the face
NB_SHELLS = 8
MIN_WIDTH = 70.0  # floor on the outer equal-volume shells [Mpc/h]
cosmo = jc.Planck18()


def edges(spacing, min_width=1.0):
    """Ascending shell edges from resolve_geometry, which returns its shells far to near.

    The default min_width is below every natural width, so the spacing law is read back without a floor.
    """
    _, centres, widths = resolve_geometry(
        cosmo, R_MAX, nb_shells=NB_SHELLS, shell_spacing=spacing, min_width=min_width
    )
    widths = np.asarray(widths)[np.argsort(np.asarray(centres))]
    return np.concatenate([[0.0], np.cumsum(widths)])


def cosmic_time(a):
    """t(a) = int da / (a H), from a = 1e-8."""
    return quad(lambda x: 1.0 / (x * float(jc.background.H(cosmo, jnp.atleast_1d(x))[0])), 1e-8, a)[0]


# Edges uniform in cosmic time, between today and the scale factor of R_MAX.
a_far = float(jc.background.a_of_chi(cosmo, jnp.atleast_1d(R_MAX))[0])
t_grid = np.linspace(cosmic_time(1.0), cosmic_time(a_far), NB_SHELLS + 1)
a_grid = [1.0] + [brentq(lambda a, tt=tt: cosmic_time(a) - tt, 0.9 * a_far, 1.0) for tt in t_grid[1:]]
proper_time_edges = np.array(jc.background.radial_comoving_distance(cosmo, jnp.asarray(a_grid)))
proper_time_edges[-1] = R_MAX  # remove the round-off of the root finding at the outer edge

LAWS = (
    ("comoving\ndistance", edges("comoving")),
    ("proper\ntime", proper_time_edges),
    ("scale\nfactor", edges("a")),
    ("equal\nvolume", edges("equal_vol", min_width=MIN_WIDTH)),
)
LAW_COLOURS = (BLUE, KW, TEAL, KW2)
MARKERS = ("o", "s", "^", "D")
for name, e in LAWS:
    print(f"{name.replace(chr(10), ' '):>20}: widths {np.diff(e).round(0)}")

nbar = MESH**3 / BOX**3  # particles per (Mpc/h)^3

plt.rcParams.update(
    {
        "figure.facecolor": "none",
        "savefig.facecolor": "none",
        "savefig.transparent": True,
        "axes.facecolor": "none",
        "font.family": "DejaVu Sans",
        "font.size": 13,
        "axes.labelsize": 14,
        "axes.labelcolor": INK,
        "axes.edgecolor": INK,
        "axes.linewidth": 1.0,
        "axes.unicode_minus": False,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "legend.frameon": False,
        "legend.fontsize": 12,
        "svg.fonttype": "path",
        "savefig.bbox": "tight",
    }
)

fig = plt.figure(figsize=(9.0, 5.6))
top, bottom = fig.subfigures(2, 1, height_ratios=[1.0, 1.25], hspace=0.0)

# the shells drawn to scale, coloured by shell index
shell_colours = plt.get_cmap("viridis")(np.linspace(0.05, 0.95, NB_SHELLS))
circle_axes = top.subplots(1, len(LAWS))
top.subplots_adjust(wspace=0.08, left=0.04, right=0.96, top=0.78, bottom=0.03)
for ax, (name, shell_edges) in zip(circle_axes, LAWS):
    for i in range(NB_SHELLS - 1, -1, -1):  # outermost first, so the inner ones show
        ax.add_patch(Circle((0, 0), shell_edges[i + 1], facecolor=shell_colours[i], edgecolor=INK, lw=0.6))
    ax.set(xlim=(-1.04 * R_MAX, 1.04 * R_MAX), ylim=(-1.04 * R_MAX, 1.04 * R_MAX))
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title(name, fontsize=14, color=INK, linespacing=1.15)

# the mean particle count of each shell
ax = bottom.subplots()
bottom.subplots_adjust(left=0.11, right=0.97, top=0.95, bottom=0.30)
index = np.arange(NB_SHELLS)
for j, (name, shell_edges) in enumerate(LAWS):
    count = nbar * (4 / 3) * np.pi * np.diff(shell_edges**3)
    ax.plot(
        index,
        count,
        marker=MARKERS[j],
        ms=7.0,
        lw=2.2,
        color=LAW_COLOURS[j],
        mec=INK,
        mew=0.6,
        label=name.replace("\n", " "),
    )
ax.set_yscale("log")
ax.set_xticks(index)
ax.set_xlabel("shell index, from the observer outwards")
ax.set_ylabel("particles per shell")
bottom.legend(
    loc="lower center", bbox_to_anchor=(0.54, 0.0), ncol=len(LAWS), handlelength=2.2, columnspacing=1.4
)

fig.savefig(OUT)
plt.close(fig)
print(f"wrote {OUT}")
