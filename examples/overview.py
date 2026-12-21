"""The README's overview image: every pyseg plot on made-up results, laid out
as Apple-style cards in San Francisco and Apple blue.

    python examples/overview.py      # -> examples/overview.png / .pdf

Needs macOS (for the font), fontTools, and FreeSurfer's fsaverage, here MNE's
copy (mne.datasets.fetch_fsaverage()); set FS to yours.
"""
import io
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch

import pyseg

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "docs"))
from sf import sf  # noqa: E402

FS = os.path.expanduser("~/mne_data/MNE-fsaverage-data/fsaverage")
PAGE, CARD, INK, GREY = "#f5f5f7", "#ffffff", "#1d1d1f", "#6e6e73"
BLUE = LinearSegmentedColormap.from_list("apple_blue", ["#dbe9ff", "#5ea8ff", "#0071e3", "#003a8c"])
HITS = {"dk": ["superiorparietal_left", "insula_left"], "aseg": ["hippocampus_left"],
        "jhu": ["Corticospinal tract L"], "schaefer7_400": []}
SURF_HITS = ["superiorparietal_left", "supramarginal_left", "precuneus_left"]


# ---------------------------------------------------------------- made-up results
def results(atlas):
    """Per region, 0..1: a few smooth blobs over the regions' positions in the
    figure, some noise, and the outlined hits on top."""
    xy = pyseg.as_brain_df(atlas).dropna(subset=["region"]).groupby("region")[["x", "y"]].mean()
    xy = (xy - xy.min()) / (xy.max() - xy.min()).max()
    rng = np.random.default_rng(sum(map(ord, atlas)))
    field = sum(a * np.exp(-((xy - c) ** 2).sum(axis=1) / (2 * 0.12 ** 2))
                for a, c in zip((1, 0.7, 0.5), rng.uniform(0, 1, (3, 2)) * xy.max().values))
    v = 0.55 * field / field.max() + 0.3 * rng.beta(1.5, 3, len(xy))
    v[v.index.isin(HITS[atlas])] = rng.uniform(0.9, 1)
    return v.clip(0, 1)


def vertex_results():
    """Per fsaverage vertex, 0..1: a blob on each SURF_HITS region, two weaker
    ones, a faint background. Distances on sphere.reg, so blobs follow the cortex."""
    rng = np.random.default_rng(0)
    out = []
    for h, hemi in (("lh", "left"), ("rh", "right")):
        sph = nib.freesurfer.read_geometry(f"{FS}/surf/{h}.sphere.reg")[0]
        lab, _, names = nib.freesurfer.read_annot(f"{FS}/label/{h}.aparc.annot")
        names = [n.decode() for n in names]
        cen = [sph[lab == names.index(r.rsplit("_", 1)[0])].mean(0)
               for r in SURF_HITS if r.endswith(hemi)]
        amp = [1.0] * len(cen) + [0.55, 0.45] + list(rng.uniform(0.15, 0.35, 12))
        cen += list(sph[rng.integers(len(sph), size=14)])
        width = [24] * (len(amp) - 12) + [35] * 12
        out.append(sum(a * np.exp(-((sph - c / np.linalg.norm(c) * 100) ** 2).sum(1) / (2 * w ** 2))
                       for a, c, w in zip(amp, cen, width)))
    v = np.concatenate(out)
    return v / v.max()


# ---------------------------------------------------------------- the plots
style = dict(cmap=BLUE, vmin=0, vmax=1, background=CARD, na_color="#e3e3e8", sig_color=INK,
             sig_lw=2.0, colorbar=False)
regs = pyseg.subcortical_regions()
sub = np.where(np.isin(regs, HITS["aseg"]), 0.95, np.random.default_rng(1).beta(1.5, 3, len(regs)))
panels = [
    ("Desikan-Killiany", "plot_brain()", lambda: pyseg.plot_brain(
        results("dk"), sig=HITS["dk"], edgecolor=CARD, **style)),
    ("Vertex-wise surface", 'plot_surface(style="3d")', lambda: pyseg.plot_surface(
        vertex_results(), surf=FS, mesh="pial", style="3d", hemisphere="left", sig=SURF_HITS,
        parcellation=f"{FS}/label/{{hemi}}.aparc.annot", edgecolor=CARD, lw=0.5, **style)),
    ("Aseg slices", "plot_aseg()", lambda: pyseg.plot_aseg(
        results("aseg"), sig=HITS["aseg"], edgecolor=CARD, **style)),
    ("Subcortical in 3-D", "plot_subcortical(cortex=True)", lambda: pyseg.plot_subcortical(
        sub, sig=HITS["aseg"], view="lateral", cortex=True, cortex_alpha=0.15, **style)),
    ("White-matter tracts", "plot_tracts()", lambda: pyseg.plot_tracts(
        results("jhu"), sig=HITS["jhu"], edgecolor=CARD, **style)),
    ("Schaefer 400", 'plot_brain(atlas="schaefer7_400")', lambda: pyseg.plot_brain(
        results("schaefer7_400"), atlas="schaefer7_400", edgecolor=CARD, **style)),
]


def image(make):
    f, ax = make()
    ax.set_title("")
    buf = io.BytesIO()
    f.savefig(buf, dpi=200, bbox_inches="tight", pad_inches=0.03, facecolor=CARD)
    plt.close(f)
    buf.seek(0)
    return plt.imread(buf)


# ---------------------------------------------------------------- the page
fig = plt.figure(figsize=(18, 11.5), facecolor=PAGE)
fig.text(0.5, 0.935, "pyseg", ha="center", va="center", fontproperties=sf(700), size=54, color=INK)
fig.text(0.5, 0.875, "Brain plots. Outlined where it matters.", ha="center", va="center",
         fontproperties=sf(600), size=22, color=INK)
fig.text(0.5, 0.84, "Six atlases, one call each, in matplotlib or ggplot.", ha="center",
         va="center", fontproperties=sf(400), size=15, color=GREY)
x0, x1, y0, y1 = 0.03, 0.97, 0.075, 0.805
w, h = (x1 - x0) / 3, (y1 - y0) / 2
for k, (title, call, make) in enumerate(panels):
    x, y = x0 + (k % 3) * w + 0.007, y1 - (k // 3 + 1) * h + 0.011
    cw, ch = w - 0.014, h - 0.022
    fig.add_artist(FancyBboxPatch((x, y), cw, ch, boxstyle="round,pad=0,rounding_size=0.018",
                                  mutation_aspect=18 / 11.5, transform=fig.transFigure,
                                  fc=CARD, ec="none", zorder=-1))
    fig.text(x + 0.02, y + ch - 0.042, title, fontproperties=sf(600), size=17, color=INK,
             va="center")
    fig.text(x + 0.02, y + ch - 0.075, f"pyseg.{call}", family="Menlo", size=10.5, color=GREY,
             va="center")
    ax = fig.add_axes([x + 0.015, y + 0.015, cw - 0.03, ch - 0.115])
    ax.imshow(image(make))
    ax.axis("off")
cax = fig.add_axes([0.44, 0.035, 0.12, 0.009])
cax.imshow(np.linspace(0, 1, 256)[None], cmap=BLUE, aspect="auto")
cax.axis("off")
fig.text(0.435, 0.0395, "low", ha="right", va="center", fontproperties=sf(400), size=12, color=GREY)
fig.text(0.565, 0.0395, "high", ha="left", va="center", fontproperties=sf(400), size=12, color=GREY)

out = os.path.join(HERE, "overview.png")
fig.savefig(out, dpi=150, facecolor=PAGE)
fig.savefig(out.replace(".png", ".pdf"), facecolor=PAGE)
print(out)
