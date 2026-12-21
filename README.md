<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/MathisFleury/pyseg/main/docs/logo_dark.png">
    <img src="https://raw.githubusercontent.com/MathisFleury/pyseg/main/docs/logo.png" width="260" alt="pyseg">
  </picture>
</p>

<p align="center">
  <em>ggseg-style brain plots for Python, significance outlines on top.</em>
</p>

<p align="center">
  <a href="https://pypi.org/project/pyseg-brain/"><img src="https://img.shields.io/pypi/v/pyseg-brain" alt="PyPI"></a>
  <a href="https://doi.org/10.5281/zenodo.25008530"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25008530.svg" alt="DOI"></a>
  <img src="https://img.shields.io/badge/python-3.9%2B-blue" alt="python">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="license">
  <img src="https://img.shields.io/badge/atlases-23-orange" alt="atlases">
  <img src="https://img.shields.io/badge/backend-matplotlib%20%7C%20plotnine-lightgrey" alt="backend">
</p>

---

We really like [ggseg](https://github.com/ggseg/ggseg). We also really like
Python. `pyseg` brings ggseg's look and its vocabulary across: the same atlases,
the same `position` / `hemisphere` / `view`, drawn with matplotlib — or as a
[plotnine](https://plotnine.org) layer, if you miss the grammar.

It adds the one thing we kept fixing by hand afterwards. Outlines marking
significant regions are drawn as their own pass, above every fill, so a
neighbouring region can never paint over them and the figure comes out of the
script ready to use.

## Features

- **Significance outlines that stay on top** — the reason this exists.
- **`dim=`** to fade everything that is not significant.
- **23 atlases** bundled — dk, aseg, glasser, jhu and 19 Schaefer
  parcellations — with no R needed to use them.
- **ggseg's layout**: `position`, `hemisphere`, `view`, in ggseg's own vocabulary.
- **Vertex-wise maps** on fsaverage or any FreeSurfer subject, flat or in 3-D with
  soft shading, sulci underneath, and atlas regions outlined by name.
- **Subcortical structures in 3-D**, alone or inside a see-through cortex.
- **Forgiving region names** — FreeSurfer output plots without renaming a thing.
- **Clean geometry** — stray specks and coarse corners smoothed out on load.
- **Two backends** — matplotlib, or a `plotnine` layer for the full ggplot grammar.
- **Connectomes** — arcs between region centroids, over the same atlas.
- **Outlines on someone else's 3-D scene** — silhouette a structure in a
  pyvista/yabplot render.

No pyvista, no OpenGL: everything is matplotlib, so any figure saves straight to
PDF, outlines as vector lines.

## Install

```sh
pip install "pyseg-brain[ggplot,surface]"
```

`[ggplot]` adds the plotnine layer, `[surface]` the vertex-wise maps (nibabel, nilearn);
`pip install pyseg-brain` alone is the core. It imports as `pyseg`.

## Quick start

Every plot, then the ggplot grammar. Runs as is: the surface needs fsaverage6 in nilearn's
cache, the grammar needs `plotnine`.

```python
import os
import nibabel as nib
import numpy as np
import pandas as pd
import pyseg

# what is bundled
print(pyseg.brain_atlases())                 # atlas -> number of regions
regions = pyseg.brain_regions("dk")          # the names your data is keyed by
print(regions[:3])                           # ['bankssts_left', 'bankssts_right', ...]

rng = np.random.default_rng(0)
t = pd.Series(rng.normal(0, 1.3, len(regions)), index=regions)   # a made-up t-map
hits = list(t[t.abs() > 2.3].index)                              # its "significant" regions

# cortical atlases, ggseg's layout, outlines on top
fig, ax = pyseg.plot_brain(t, sig=hits, cmap="RdBu_r", vmin=-3, vmax=3)
fig, ax = pyseg.plot_brain(t, sig=hits, dim=0.3, cmap="RdBu_r")         # fade the rest
fig, ax = pyseg.plot_brain(t, position="stacked", hemisphere="left")    # ggseg's facets
s400 = pyseg.brain_regions("schaefer7_400")
fig, ax = pyseg.plot_brain(rng.random(len(s400)), atlas="schaefer7_400",  # an array works too,
                           cmap="viridis")                                 # in brain_regions order

# subcortical: aseg slices, or 3-D inside a see-through cortex
sub = {"hippocampus_left": 2.6, "amygdala_left": 1.4, "thalamus_left": -0.8}
fig, ax = pyseg.plot_aseg(sub, sig=["hippocampus_left"], cmap="RdBu_r")
fig, ax = pyseg.plot_subcortical(sub, sig=["hippocampus_left"], cortex=True, cmap="RdBu_r")

# white-matter tracts (JHU)
fig, ax = pyseg.plot_tracts({"Corticospinal tract L": 3.0, "Forceps major": 1.2},
                            sig=["Corticospinal tract L"], cmap="Reds")

# vertex-wise maps on fsaverage6 (nilearn's cache, or any FreeSurfer subject)
mesh = os.path.expanduser("~/nilearn_data/fsaverage6")
thick = np.concatenate([nib.load(f"{mesh}/thick_{h}.gii.gz").darrays[0].data
                        for h in ("left", "right")])           # left then right
thick[thick < 1] = np.nan                                      # medial wall: no data, grey
fig, ax = pyseg.plot_surface(thick, cmap="viridis", sulc=1)                 # flat, sulci under
fig, ax = pyseg.plot_surface(thick, mesh="pial", style="3d", hemisphere="left",
                             cmap="viridis", sig=thick > 3.4)               # vertex mask outlined

# connectome: a square DataFrame indexed by region
left = [r for r in regions if r.endswith("_left")][:12]
w = pd.DataFrame(rng.normal(0, 0.3, (12, 12)), index=left, columns=left)
fig, ax = pyseg.plot_connectome((w + w.T) / 2, hemisphere="left", threshold=0.3)

fig.savefig("fig.pdf")       # every plot returns (fig, ax); none calls plt.show()

# the ggplot grammar (pip install -e ".[ggplot]")
from plotnine import (aes, coord_equal, facet_grid, geom_polygon, ggplot, labs,
                      scale_fill_gradient2, theme, theme_void)

# geom_brain is the same plot as a plotnine object: add scales, labels, themes
p = (pyseg.geom_brain(t, sig=hits)
     + scale_fill_gradient2(low="#2166ac", high="#b2182b", limits=(-3, 3))
     + labs(fill="t", title="Group difference")
     + theme(figure_size=(8, 3)))
p.save("ggplot.pdf")

# or the whole grammar from the tidy atlas: two contrasts, one facet each
long = pd.concat([pd.DataFrame({"region": regions, "t": t.values, "contrast": "group"}),
                  pd.DataFrame({"region": regions, "t": -t.values / 2, "contrast": "age"})])
atlas = pyseg.as_brain_df("dk")             # tidy polygons: region, hemi, panel, ring, x, y
df = pd.concat([atlas.assign(contrast=c) for c in long.contrast.unique()]) \
       .merge(long, on=["region", "contrast"], how="left")
p = (ggplot(df, aes("x", "y", group="ring"))
     + geom_polygon(aes(fill="t"), colour="white", size=0.2)
     + geom_polygon(data=df[df.region.isin(hits) & (df.contrast == "group")],
                    fill="none", colour="black", size=0.8)     # outlines as their own layer
     + facet_grid("contrast ~ panel")                         # views across, contrasts down
     + scale_fill_gradient2(low="#2166ac", high="#b2182b", limits=(-3, 3), na_value="#e5e5e5")
     + coord_equal() + theme_void() + labs(fill="t"))
p.save("ggplot_facets.pdf", width=10, height=4)
```

![overview](https://raw.githubusercontent.com/MathisFleury/pyseg/main/examples/overview.png)

The guide covers the rest: [`docs/guide.md`](https://github.com/MathisFleury/pyseg/blob/main/docs/guide.md).

## Cite

If pyseg helps a paper, please cite it: [doi.org/10.5281/zenodo.25008530](https://doi.org/10.5281/zenodo.25008530)
(always the latest version; GitHub's "Cite this repository" gives BibTeX).

## Credits

Atlas geometry from [ggseg](https://github.com/ggseg/ggseg) (MIT) and
[python-ggseg](https://github.com/ggseg/python-ggseg). Repository layout
inspired by [yabplot](https://github.com/teanijarv/yabplot).
