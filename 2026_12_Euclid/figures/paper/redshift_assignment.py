"""Slide version of the equal-volume row of Fig. 8 of Kabalan et al. (2026c): the redshift assigned to each
particle when the lightcone is painted, with one redshift per shell and with the drift on the lightcone.

Same simulation and processing as the paper script fli-paper/figures/section_2/section_25/redshift_assignment.py:
a 256^3 particle mesh in the 5000 Mpc/h box (Planck18, first-order LPT to a = 0.1, then DoubleKickDrift in 10
steps), one thick radial bin over [80, 2450] Mpc/h, a slab |z| < 120 Mpc/h and a wedge 0.1 < phi < 1.3 rad of it
(40 000 particles) drawn in the plane, with the observer at the origin. The particles are coloured by the redshift
they are assigned, with the shell edges of the published equal-volume runs of experiment 05c of jax-fli:
    10 shells, one redshift per shell    the redshift of the centre of the shell each particle falls in;
    10 shells, drifted                   the redshift of the particle's own comoving distance, z(|x|);
    30 shells, one redshift per shell    as the first panel, with the 30-shell edges.

Only the look changes, to the deck style of 2026_10_PhD/PhD/_common.py (slide_style), and the panels are written as
separate images so that the slide places them side by side with a shared colour bar.

Run with the environment of the paper repo, jax-fli taken from its working copy:
    PYTHONPATH=/home/wass/Projects/phd/field_level/jax-fli/src \
        /home/wass/Projects/phd/field_level/fli-paper/.venv/bin/python redshift_assignment.py

Outputs (this directory): redshift_eqvol10.png, redshift_drift.png, redshift_eqvol30.png, redshift_cbar.svg
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import jax_cosmo as jc
import jax_fli as jfli
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from datasets import load_dataset
from huggingface_hub import snapshot_download
from jax_fli.io import Catalog

HERE = Path(__file__).resolve().parent

# The deck palette, as in 2026_10_PhD/PhD/_common.py.
INK = "#2E2E2E"

REPO = "ASKabalan/jax-fli-experiments"
PATH_10 = "05-spacing-n-stepping/05c-equal-volume/density_spectra/spectra_exp5c_nodrift_10.parquet"
PATH_30 = "05-spacing-n-stepping/05c-equal-volume/density_spectra/spectra_exp5c_nodrift_30.parquet"
MESH_SIZE = (256, 256, 256)
BOX_SIZE = (5000.0, 5000.0, 5000.0)
NSIDE = 256
N_STEPS = 10
R0, R1 = 80.0, 2450.0

root = snapshot_download(REPO, repo_type="dataset", allow_patterns=[PATH_10, PATH_30])


def shell_edges(path):
    """Ascending shell centres and edges of a published run, from its stored centres and widths."""
    field = Catalog.from_dataset(load_dataset("parquet", data_files=f"{root}/{path}", split="train")).field[0]
    centres = np.asarray(field.comoving_centers)
    widths = np.asarray(field.density_width)
    order = np.argsort(centres)
    centres, widths = centres[order], widths[order]
    return centres, np.append(centres - 0.5 * widths, centres[-1] + 0.5 * widths[-1])


cosmo = jc.Planck18()


def redshift_of_distance(chi):
    return 1.0 / np.asarray(jc.background.a_of_chi(cosmo, jnp.atleast_1d(jnp.asarray(chi)))) - 1.0


# One thick shell over [R0, R1], evolved with a 10-step DoubleKickDrift solver, as in the paper.
ic = jfli.gaussian_initial_conditions(jax.random.PRNGKey(0), MESH_SIZE, BOX_SIZE, cosmo=cosmo, nside=NSIDE)
dx, p = jfli.lpt(cosmo, ic, ts=0.1, order=1)
part = jfli.PaintingOptions(target="particles")
pf = jfli.nbody(
    cosmo,
    dx,
    p,
    solver=jfli.DoubleKickDrift(interp_kernel=jfli.NoInterp(painting=part), t0=0.1, t1=1.0, n_steps=N_STEPS),
    ts=jnp.array([1.0 / (1.0 + redshift_of_distance(0.5 * (R0 + R1))[0])]),
    density_widths=jnp.array([R1 - R0]),
    shell_spacing="comoving",
    min_width=1.0,
)

# Recentre on the observer (box centre) and cut a thin slab and a wedge of the thick shell.
pos = np.asarray(pf.to(jfli.PositionUnit.MPC_H).array).reshape(-1, 3) - 0.5 * np.array(BOX_SIZE)
r = np.linalg.norm(pos, axis=1)
phi = np.arctan2(pos[:, 1], pos[:, 0])
idx = np.where((np.abs(pos[:, 2]) < 120.0) & (phi > 0.1) & (phi < 1.3) & (r > R0) & (r < R1))[0]
idx = np.random.default_rng(0).choice(idx, min(40000, idx.size), replace=False)
x, y, rr = pos[idx, 0], pos[idx, 1], r[idx]

centres_10, edges_10 = shell_edges(PATH_10)
centres_30, edges_30 = shell_edges(PATH_30)
print("equal volume, 10-shell edges:", edges_10.round(0))
print("equal volume, 30-shell edges:", edges_30.round(0))
band_10 = np.clip(np.digitize(rr, edges_10) - 1, 0, len(centres_10) - 1)
band_30 = np.clip(np.digitize(rr, edges_30) - 1, 0, len(centres_30) - 1)
vmin, vmax = float(redshift_of_distance(R0)[0]), float(redshift_of_distance(R1)[0])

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
        "axes.unicode_minus": False,
        "axes.linewidth": 1.0,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "svg.fonttype": "path",
        "savefig.bbox": None,
    }
)

# Fixed canvas and axes box, so that the three panels and the colour bar line up on the slide.
FIGSIZE, RECT, DPI = (3.9, 3.8), [0.2, 0.15, 0.77, 0.8], 200
for name, assigned in (
    ("redshift_eqvol10.png", redshift_of_distance(centres_10)[band_10]),
    ("redshift_drift.png", redshift_of_distance(rr)),
    ("redshift_eqvol30.png", redshift_of_distance(centres_30)[band_30]),
):
    fig = plt.figure(figsize=FIGSIZE)
    ax = fig.add_axes(RECT)
    ax.scatter(x, y, c=assigned, s=1.6, cmap="turbo", vmin=vmin, vmax=vmax, lw=0, rasterized=True)
    ax.set_xlim(-60, 2500)
    ax.set_ylim(-60, 2500)
    ax.set_aspect("equal")
    ax.set_xticks([0, 1000, 2000])
    ax.set_yticks([0, 1000, 2000])
    ax.set_xlabel(r"$x$  [Mpc/$h$]", labelpad=2)
    ax.set_ylabel(r"$y$  [Mpc/$h$]", labelpad=2)
    fig.savefig(HERE / name, dpi=DPI)
    plt.close(fig)
    print(f"wrote {name}")

fig = plt.figure(figsize=(0.95, FIGSIZE[1]))
cax = fig.add_axes([0.08, RECT[1], 0.2, RECT[3]])
cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(vmin, vmax), cmap="turbo"), cax=cax)
cb.set_label("assigned redshift $z$", labelpad=4)
cb.outline.set_linewidth(0.8)
fig.savefig(HERE / "redshift_cbar.svg")
plt.close(fig)
print("wrote redshift_cbar.svg")
