"""Slide version of Fig. 9 of Kabalan et al. (2026c): effect of the drift on the lightcone on the innermost
equal-volume shell.

Same data and processing as the paper script fli-paper/figures/section_2/section_25/drift_shell_spectrum.py:
the per-shell density spectra of experiment 05c of jax-fli (2560^3 particle mesh in the 5000 Mpc/h box,
BullFrog with 50 steps, 8 equal-volume shells painted at nside 2048 with NGP), with and without the drift on
the lightcone, the innermost shell divided by its Limber number-count prediction (halofit, times the nside-2048
pixel window), binned in linear bandpowers of 32 multipoles from l = 8, mode-weighted. The dotted line is the
PM Nyquist multipole of the shell, pi * chi / dx.

Only the look changes, to the deck style of 2026_10_PhD/PhD/_common.py (slide_style): transparent background,
sans-serif type large enough for a projector, the deck palette, text as paths in the SVG.

Run with the environment of the paper repo, jax-fli taken from its working copy:
    PYTHONPATH=/home/wass/Projects/phd/field_level/jax-fli/src \
        /home/wass/Projects/phd/field_level/fli-paper/.venv/bin/python drift_shell_spectrum.py

Output (this directory): drift_shell_spectrum.svg
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import healpy as hp
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from jax_fli import compute_theory_cl_for_density
from jax_fli.io import Catalog
from jax_fli.summary_statistics.binning import bin_bandpowers, linear_edges
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
OUT = HERE / "drift_shell_spectrum.svg"

# The deck palette, as in 2026_10_PhD/PhD/_common.py.
KW = "#C2560A"
KW2 = "#521463"
INK = "#2E2E2E"
GREY = "#6E6E6E"
BLUE = "#3B6FB6"
BAND = "#d8dde6"

REPO = "ASKabalan/jax-fli-experiments"
NB_SHELLS, SHELL = 8, 0
LMIN, LMAX, DELTA_L = 8, 1500, 32
DX = 5000.0 / 2560.0  # PM cell of the 05c runs, in Mpc/h
EDGES = np.asarray(linear_edges(DELTA_L, LMIN, LMAX))


def load_catalog(run):
    path = hf_hub_download(
        REPO,
        f"05-spacing-n-stepping/05c-equal-volume/density_spectra/spectra_exp5c_{run}_{NB_SHELLS}.parquet",
        repo_type="dataset",
    )
    return Catalog.from_dataset(load_dataset("parquet", data_files=path, split="train"))


def bin_innermost_shell(spectra):
    leff, bandpowers, _ = bin_bandpowers(
        np.asarray(spectra.wavenumber), np.asarray(spectra.array), edges=EDGES, weight="modes"
    )
    return np.asarray(leff), np.asarray(bandpowers)[SHELL]


nodrift_cat, drift_cat = load_catalog("nodrift"), load_catalog("drift")
nodrift, drift = nodrift_cat.field[0], drift_cat.field[0]
theory = compute_theory_cl_for_density(nodrift_cat.cosmology[0], nodrift, jnp.arange(LMAX + 1)) * (
    hp.pixwin(2048, lmax=LMAX) ** 2
)
ell, th = bin_innermost_shell(theory)
_, no = bin_innermost_shell(nodrift)
_, dr = bin_innermost_shell(drift)
chi = float(np.asarray(nodrift.comoving_centers)[SHELL])
width = float(np.asarray(nodrift.density_width)[SHELL])
l_nyquist = np.pi * chi / DX
for e, a, b in zip(ell, no / th - 1, dr / th - 1):
    if e <= 300:
        print(f"ell {e:6.1f}: no drift {a * 100:+6.1f}%   with drift {b * 100:+6.1f}%")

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
        "xtick.top": True,
        "ytick.right": True,
        "legend.frameon": False,
        "legend.fontsize": 12,
        "svg.fonttype": "path",
        "savefig.bbox": "tight",
    }
)

fig, ax = plt.subplots(figsize=(8.0, 4.6))
ax.axhspan(-0.05, 0.05, color=BAND, lw=0, zorder=0)
ax.axhline(0, color=INK, ls=":", lw=1.0)
ax.axvline(l_nyquist, color=GREY, ls=":", lw=1.4)
ax.semilogx(ell, no / th - 1, color=KW, lw=2.4)
ax.semilogx(ell, dr / th - 1, color=BLUE, lw=2.4)
ax.set_xlim(20, LMAX)
ax.set_ylim(-0.3, 0.3)
ax.set_xlabel(r"multipole $\ell$")
ax.set_ylabel(r"$C_\ell \,/\, C_\ell^{\rm Limber} - 1$")
ax.text(
    0.03,
    0.95,
    rf"equal volume, {NB_SHELLS} shells" + "\n" + rf"innermost shell, $\chi \in [0, {chi + 0.5 * width:.0f}]\,{{\rm Mpc}}/h$",
    transform=ax.transAxes,
    va="top",
    color=KW2,
    fontsize=13,
    linespacing=1.4,
)
ax.legend(
    handles=[
        Line2D([], [], color=KW, lw=2.4, label="no drift"),
        Line2D([], [], color=BLUE, lw=2.4, label="with drift"),
        Patch(color=BAND, label=r"$\pm 5\%$"),
        Line2D([], [], color=GREY, ls=":", lw=1.4, label=r"PM Nyquist $\ell$"),
    ],
    loc="lower left",
    ncol=2,
    handlelength=1.8,
    columnspacing=1.2,
)
fig.savefig(OUT)
plt.close(fig)
print(f"wrote {OUT}")
