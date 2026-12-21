"""Regenerate docs/logo.png and docs/logo_dark.png: the brain, drawn from the
atlas itself, over "pyseg" in San Francisco bold (the overview's type).

    python docs/make_logo.py
"""
import io
import os

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pyseg
from sf import sf

HERE = os.path.dirname(os.path.abspath(__file__))
hi = ["superiortemporal_left", "supramarginal_left", "parsopercularis_left"]
fig, ax = pyseg.plot_brain({r: i for i, r in enumerate(hi)}, hemisphere="left", view="lateral",
                           sig=hi, cmap="Spectral_r", vmin=-2, vmax=4, sig_lw=6,
                           na_color="0.92", edgecolor="w", lw=2, colorbar=False, figsize=(6, 4))
buf = io.BytesIO()
fig.savefig(buf, dpi=110, bbox_inches="tight", transparent=True)
plt.close(fig)
buf.seek(0)
brain = plt.imread(buf)

for name, ink in (("logo", "#1d1d1f"), ("logo_dark", "#f5f5f7")):   # GitHub light / dark
    fig = plt.figure(figsize=(5, 4.6))
    ax = fig.add_axes([0, 0.27, 1, 0.73])
    ax.imshow(brain)
    ax.axis("off")
    fig.text(0.5, 0.11, "pyseg", ha="center", va="center", fontproperties=sf(700), size=64,
             color=ink)
    fig.savefig(os.path.join(HERE, f"{name}.png"), dpi=110, bbox_inches="tight",
                transparent=True)
    plt.close(fig)
