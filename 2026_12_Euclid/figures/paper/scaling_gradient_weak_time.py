"""Slide version of the weak-scaling wall-clock panel of Fig. 13 of Kabalan et al. (2026c), the same panel as
fig03-weak-time.svg of experiment 12 of jax-fli: time of the backward pass against the number of GPUs, for the
reverse adjoint and for the checkpointed adjoint with 4, 8, 16 and 30 checkpoints over the 20 shells.

Same data and processing as the paper script fli-paper/figures/section_4/section_42/scaling_gradient.py: the
per-run profiler CSV of experiment 12 on the HuggingFace dataset ASKabalan/jax-fli-scaling, the weak-scaling runs
with 256^3 cells per GPU (slab decomposition, float64, KDK with 30 steps, 20 shells, 5000 Mpc/h box), the minimum
wall-clock time of 5 iterations.

Only the look changes, to the deck style of 2026_10_PhD/PhD/_common.py (slide_style): transparent background,
sans-serif type large enough for a projector, one deck colour and one marker per adjoint, text as paths in the SVG.

Run with the environment of the paper repo:
    /home/wass/Projects/phd/field_level/fli-paper/.venv/bin/python scaling_gradient_weak_time.py

Output (this directory): scaling_gradient_weak_time.svg
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from huggingface_hub import snapshot_download
from matplotlib.ticker import NullFormatter, NullLocator, ScalarFormatter

HERE = Path(__file__).resolve().parent
OUT = HERE / "scaling_gradient_weak_time.svg"

# The deck palette, as in 2026_10_PhD/PhD/_common.py.
KW = "#C2560A"
KW2 = "#521463"
INK = "#2E2E2E"
BLUE = "#3B6FB6"
TEAL = "#2AA198"
RED = "#C0392B"

REPO = "ASKabalan/jax-fli-scaling"
CSV = "12-gradient-scaling/perf/perf_pm.csv"
COLS = [
    "function", "precision", "x", "y", "z", "px", "py", "backend", "nodes", "jit_time", "min_time", "max_time",
    "mean_time", "std_div", "last_time", "generated_code", "argument_size", "output_size", "temp_size",
]
# The run name is pm30_exp12_weak_g{N}_{rev|ckpt4|ckpt8|ckpt16|ckpt30}_s0: label, colour, marker.
VARIANTS = {
    "rev": ("reverse", KW, "o"),
    "ckpt4": ("4 checkpoints", RED, "s"),
    "ckpt8": ("8 checkpoints", KW2, "^"),
    "ckpt16": ("16 checkpoints", TEAL, "D"),
    "ckpt30": ("30 checkpoints", BLUE, "v"),
}

root = snapshot_download(REPO, repo_type="dataset", allow_patterns=[CSV])
raw = pd.read_csv(f"{root}/{CSV}", header=None)
raw.columns = COLS
tokens = raw["function"].str.split("_")
raw["kind"] = tokens.str[2]
raw["variant"] = tokens.str[-2]
weak = raw[(raw.kind == "weak") & ((raw.x // raw.px) == 256) & raw.variant.isin(VARIANTS)]
gpus = sorted(weak["px"].unique())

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

fig, ax = plt.subplots(figsize=(4.6, 4.6))
for variant, (label, colour, marker) in VARIANTS.items():
    d = weak[weak.variant == variant].sort_values("px")
    ax.plot(d["px"], d["min_time"] / 1e3, color=colour, marker=marker, lw=2.2, ms=7, mec=INK, mew=0.6, label=label)
    print(f"{label:16s} " + "  ".join(f"{g}: {t / 1e3:5.1f} s" for g, t in zip(d["px"], d["min_time"])))
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xticks(gpus)
ax.set_xticklabels([str(g) for g in gpus])
ax.xaxis.set_minor_locator(NullLocator())
ax.set_yticks([5, 10, 20, 50, 100])
ax.yaxis.set_major_formatter(ScalarFormatter())
ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_ylim(5, 120)
ax.set_xlabel("number of GPUs")
ax.set_ylabel("wall-clock time of the gradient  [s]")
ax.set_title(r"weak scaling, $256^3$ cells per GPU", color=KW2, fontsize=13, pad=8)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, handlelength=1.6, columnspacing=1.0)
fig.savefig(OUT)
plt.close(fig)
print(f"wrote {OUT}")
