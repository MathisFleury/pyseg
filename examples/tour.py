"""Every pyseg plot in one go: the code block in the README, run as is.

    python examples/tour.py

Then lays the figures out as examples/overview.png (yabplot's overview was the
model). The surface plot needs fsaverage6 in nilearn's cache and a FreeSurfer
fsaverage label folder (here MNE's copy); set FS to yours.
"""
import io
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# --- README tour: start ---
import numpy as np
import pyseg

print(pyseg.__version__)
print(pyseg.brain_atlases())                 # atlas -> number of regions
print(pyseg.brain_regions("dk")[:3])         # the names data is keyed by

def demo(atlas):
    """A made-up map: each region's height in the figure, 0 (low) to 1 (high)."""
    df = pyseg.as_brain_df(atlas).dropna(subset=["region"])
    return df.groupby("region").y.mean().rank(pct=True)   # Series: region -> value

# cortical regions, significant ones outlined on top (dim=0.3 would fade the rest)
fig, ax = pyseg.plot_brain(demo("dk"), atlas="dk", sig=["superiorparietal_left", "insula_left"],
                           cmap="viridis")

# any of the 23 atlases
fig, ax = pyseg.plot_brain(demo("schaefer7_400"), atlas="schaefer7_400", cmap="viridis")

# subcortical structures: as aseg slices, or as surfaces
fig, ax = pyseg.plot_aseg(demo("aseg"), sig=["hippocampus_left"], cmap="viridis")
regs = pyseg.subcortical_regions()
fig, ax = pyseg.plot_subcortical(np.linspace(0, 1, len(regs)), sig=["hippocampus_left"],
                                 cmap="viridis", view="lateral")

# white-matter tracts (JHU)
fig, ax = pyseg.plot_tracts(demo("jhu"), sig=["Corticospinal tract L"], cmap="viridis")

# vertex-wise map on fsaverage6 (here each vertex's height), DK borders on top,
# two touching regions outlined each on its own
FS = os.path.expanduser("~/mne_data/MNE-fsaverage-data/fsaverage/label")   # any fsaverage/label
mesh = os.path.expanduser("~/nilearn_data/fsaverage6")
import nibabel as nib
z = np.concatenate([nib.load(f"{mesh}/infl_{h}.gii.gz").darrays[0].data[:, 2]
                    for h in ("left", "right")])
fig, ax = pyseg.plot_surface(z, sig=["posteriorcingulate_left", "isthmuscingulate_left"],
                             parcellation=f"{FS}/{{hemi}}.aparc.annot", cmap="viridis",
                             hemisphere="left")
# --- README tour: end ---

# ---------------------------------------------------------------------------
# The overview: the figures above without colorbars, under the function that
# made each, with the helpers listed beside them.
plt.rcParams["font.family"] = "Arial"           # has a real bold, unlike Helvetica here
GREY, BOX = "#8a8a8a", "#e4e4e4"


def image(n):
    f = plt.figure(n)
    for a in f.axes[1:]:                     # the colorbar
        a.remove()
    f.axes[0].set_title("")
    buf = io.BytesIO()
    f.savefig(buf, dpi=200, bbox_inches="tight", pad_inches=0.02, facecolor="w")
    buf.seek(0)
    return plt.imread(buf)


def fn(name, args=""):                       # pyseg.**name**(args)
    return [("pyseg.", "normal"), (name, "bold"), (f"({args})", "normal")]


def say(fig, x, y, parts, ha="left", **kw):
    """Text in runs of normal and bold, set one after the other."""
    r = fig.canvas.get_renderer()
    for text, weight in parts:
        t = fig.text(x, y, text, weight=weight, va="center", **kw)
        x += t.get_window_extent(r).width / fig.bbox.width


dk, schaefer, aseg, sctx, tracts, surface = plt.get_fignums()
panels = [(fn("plot_brain"), dk), (fn("plot_surface"), surface),
          (fn("plot_aseg"), aseg), (fn("plot_subcortical"), sctx),
          (fn("plot_tracts"), tracts), (fn("plot_brain", 'atlas="schaefer7_400"'), schaefer)]
panels = [(t, image(n)) for t, n in panels]
helpers = [("atlas", ["brain_atlases", "brain_regions", "brain_labels", "brain_views",
                      "subcortical_regions"]),
           ("ggplot", ["geom_brain", "as_brain_df"]),
           ("3D", ["outline_meshes"])]

fig = plt.figure(figsize=(18, 10.4), facecolor="w")
T = fig.text
say(fig, 0.012, 0.955, [("pyseg", "bold"), (": ggseg-style brain plots", "normal")],
    size=34, color=GREY)
fig.add_artist(plt.Line2D([0.47, 0.988], [0.955, 0.955], color=GREY, lw=2.5))
T(0.988, 0.915, "significance outlines that stay on top", size=15, color=GREY, ha="right")

# left column: helpers
y = 0.86
for head, names in helpers:
    say(fig, 0.012, y, [(head, "bold"), (" functions", "normal")], size=20, color=GREY)
    h = 0.035 + 0.05 * len(names)
    fig.add_artist(Rectangle((0.012, y - 0.035 - h), 0.25, h, transform=fig.transFigure,
                             fill=False, ec=BOX, lw=5))
    for i, n in enumerate(names):
        say(fig, 0.03, y - 0.077 - 0.05 * i, fn(n), size=15)
    y -= h + 0.12

# right: the plots, two per row
say(fig, 0.285, 0.86, [("plotting", "bold"), (" functions", "normal")], size=20, color=GREY)
x0, x1, top, bottom = 0.285, 0.988, 0.825, 0.02
fig.add_artist(Rectangle((x0, bottom), x1 - x0, top - bottom, transform=fig.transFigure,
                         fill=False, ec=BOX, lw=5))
cw, rh = (x1 - x0) / 2, (top - bottom) / 3
for k, (title, im) in enumerate(panels):
    cx, cy = x0 + (k % 2) * cw, top - (k // 2) * rh
    say(fig, cx + 0.02, cy - 0.04, title, size=15)
    ax = fig.add_axes([cx + 0.02, cy - rh + 0.015, cw - 0.04, rh - 0.08])
    ax.imshow(im)
    ax.axis("off")

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "overview.png")
fig.savefig(out, dpi=150, facecolor="w")
print(out)
