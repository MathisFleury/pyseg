"""sig as a mask vs sig as region names, on FreeSurfer's fsaverage.

    python examples/surface_sig_regions.py [<fsaverage dir>]

The folder is a FreeSurfer subject (surf/, label/); the default is the copy
MNE downloads (mne.datasets.fetch_fsaverage). Writes surface_sig_regions.png
and .pdf next to this script.
"""
import os
import sys
import tempfile

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

import pyseg

fs = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
    "~/mne_data/MNE-fsaverage-data/fsaverage")
annot = os.path.join(fs, "label", "{hemi}.aparc.annot")
pair = ["posteriorcingulate", "isthmuscingulate"]

# plot_surface reads nilearn's layout, so write surf/ out as GIfTI first.
wd = tempfile.mkdtemp()
for h, hemi in (("lh", "left"), ("rh", "right")):
    v, f = nib.freesurfer.read_geometry(os.path.join(fs, "surf", f"{h}.inflated"))
    sulc = nib.freesurfer.read_morph_data(os.path.join(fs, "surf", f"{h}.sulc"))
    for stem, arrays in ((f"infl_{hemi}", [v.astype(np.float32), f.astype(np.int32)]),
                         (f"sulc_{hemi}", [sulc.astype(np.float32)])):
        nib.save(nib.GiftiImage(darrays=[nib.gifti.GiftiDataArray(a) for a in arrays]),
                 os.path.join(wd, stem + ".gii"))

mask = {}
for h, hemi in (("lh", "left"), ("rh", "right")):
    lab, _, names = nib.freesurfer.read_annot(annot.format(hemi=h))
    mask[hemi] = np.isin(np.array([n.decode() for n in names] + [""])[lab], pair)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, sig, title in ((axes[0], mask, "sig = boolean mask"),
                       (axes[1], [f"{r}_left" for r in pair], "sig = region names")):
    pyseg.plot_surface(sig=sig, surf=wd, parcellation=annot, hemisphere="left",
                       view="medial", colorbar=False, title=title, ax=ax)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "surface_sig_regions")
for ext in ("png", "pdf"):
    fig.savefig(f"{out}.{ext}", dpi=150, bbox_inches="tight")
print(out)
