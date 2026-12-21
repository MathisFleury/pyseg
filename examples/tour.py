"""Every pyseg plot in one go: the code block in the README, run as is.

    python examples/tour.py

Saves examples/overview.png, every figure the tour makes in one image. The
surface plot needs fsaverage6 in nilearn's cache and a FreeSurfer fsaverage
label folder (here MNE's copy); set FS to yours.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- README tour: start ---
import numpy as np
import pandas as pd
import pyseg

print(pyseg.__version__)
print(pyseg.brain_atlases())                 # atlas -> number of regions
print(pyseg.brain_regions("dk")[:3])         # the names data is keyed by

# cortical regions: values, significant ones outlined on top, the rest faded
t = {"superiorfrontal_left": 2.1, "insula_left": -1.4, "precuneus_left": 3.2,
     "lateraloccipital_left": -2.6, "superiortemporal_left": 1.2}
fig, ax = pyseg.plot_brain(t, atlas="dk", sig=["precuneus_left", "lateraloccipital_left"],
                           dim=0.5, hemisphere="left", cmap="RdBu_r", vmin=-3, vmax=3,
                           ylabel="t", title="plot_brain: dk, sig + dim")

# any of the 23 atlases; data can also be an array in brain_regions() order
regs = pyseg.brain_regions("schaefer7_400")
fig, ax = pyseg.plot_brain(np.sin(np.arange(len(regs)) / 7), atlas="schaefer7_400",
                           position="stacked", cmap="viridis",
                           title="plot_brain: schaefer7_400, stacked")

# subcortical structures: as aseg slices, or as surfaces
fig, ax = pyseg.plot_aseg({"hippocampus_left": 2.5, "thalamusproper_right": -1.0,
                           "putamen_left": 1.0}, sig=["hippocampus_left"],
                          cmap="RdBu_r", vmin=-3, vmax=3, title="plot_aseg")
regs = pyseg.subcortical_regions()
fig, ax = pyseg.plot_subcortical(np.arange(len(regs), dtype=float), sig=["hippocampus_left"],
                                 cmap="plasma", title="plot_subcortical")

# white-matter tracts (JHU)
regs = pyseg.brain_regions("jhu")
fig, ax = pyseg.plot_tracts({r: np.cos(i) for i, r in enumerate(regs)}, cmap="coolwarm",
                            title="plot_tracts: jhu")

# connectome: arcs between region centroids, over the same atlas
regs = [r for r in pyseg.brain_regions("dk") if r.endswith("_left")]
w = np.random.default_rng(0).normal(size=(len(regs), len(regs)))
fig, ax = pyseg.plot_connectome(pd.DataFrame((w + w.T) / 2, regs, regs), hemisphere="left",
                                view="lateral", threshold=1.5, title="plot_connectome")

# vertex-wise map on fsaverage6 (sulcal depth stands in for your map), with the
# DK atlas on top and two regions outlined each on its own
FS = os.path.expanduser("~/mne_data/MNE-fsaverage-data/fsaverage/label")   # any fsaverage/label
mesh = os.path.expanduser("~/nilearn_data/fsaverage6")
import nibabel as nib
d = np.concatenate([nib.load(f"{mesh}/sulc_{h}.gii.gz").darrays[0].data for h in ("left", "right")])
fig, ax = pyseg.plot_surface(d, sig=["posteriorcingulate_left", "isthmuscingulate_left"],
                             parcellation=f"{FS}/{{hemi}}.aparc.annot", hemisphere="left",
                             cmap="RdBu_r", vmin=-1.5, vmax=1.5, ylabel="sulc",
                             title="plot_surface: fsaverage6 + DK")
# --- README tour: end ---

# One image of every figure above, two per row. Each is set to the same width
# first, so their text comes out the same size.
import io
imgs = []
for n in plt.get_fignums():
    f = plt.figure(n)
    w, h = f.get_size_inches()
    f.set_size_inches(7, 7 * h / w)
    buf = io.BytesIO()
    f.savefig(buf, dpi=120, bbox_inches="tight", facecolor="w")
    buf.seek(0)
    imgs.append(plt.imread(buf))
rows = -(-len(imgs) // 2)
grid, axes = plt.subplots(rows, 2, figsize=(14, 2.8 * rows), facecolor="w")
for a in axes.flat:
    a.axis("off")
for a, im in zip(axes.flat, imgs):
    a.imshow(im)
grid.tight_layout()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "overview.png")
grid.savefig(out, dpi=110, facecolor="w")
print(out)
