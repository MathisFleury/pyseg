<p align="center">
  <img src="docs/logo.png" width="320" alt="pyseg">
</p>

<h1 align="center">pyseg</h1>

<p align="center">
  <em>ggseg-style brain plots for Python.</em>
</p>

<p align="center">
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
- **Forgiving region names** — FreeSurfer output plots without renaming a thing.
- **Clean geometry** — stray specks and coarse corners smoothed out on load.
- **Two backends** — matplotlib, or a `plotnine` layer for the full ggplot grammar.
- **Connectomes** — arcs between region centroids, over the same atlas.
- **Outlines on someone else's 3-D scene** — silhouette a structure in a
  pyvista/yabplot render.

## Install

```sh
pip install -e .              # add [ggplot] for the plotnine layer
python test_pyseg.py       # check
```

## Quick start

Each plot, on a made-up map (every region's height), in one colormap. This is
[`examples/tour.py`](examples/tour.py), which also lays the figures out as the image below. The surface plot
needs fsaverage6 (nilearn fetches it) and a FreeSurfer `fsaverage/label` folder.

```python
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

fig.savefig("fig.pdf")     # every plot returns (fig, ax); none calls plt.show()
```

![overview](examples/overview.png)

Colours follow ggseg: white borders between regions (`edgecolor`), grey where
there is no data (`na_color`), black on top for `sig` (`sig_color`, `sig_lw`).

`data` can be a dict or `pd.Series` by region name, a `DataFrame` with names in its first column and values in
its second, or an array with one value per region in `brain_regions(atlas)` order (`subcortical_regions()` for
`plot_subcortical`). With a single value, or a constant map, the colours stretch to 0, so a positive value
gets the top of the colormap, as on its colorbar.

`colorbar="hidden"` keeps the colorbar's room but leaves it empty, so brains that share one colorbar line up
with the one that shows it.

`dim=` fades everything that is not significant, so the result carries the
figure instead of the outline having to do it alone:

```python
pyseg.plot_brain(t, sig=hits, dim=0.3)     # 0 to 1; None keeps every region solid
```

It works the same on `plot_subcortical` and `geom_brain`. Useful when a lot of
regions clear threshold and the outlines start competing with each other; at a
low value the significant regions read at a glance.

### Layout

```python
pyseg.plot_brain(t, position="stacked")   # hemispheres x views, as ggseg's facets
pyseg.plot_brain(t, hemisphere="left")
pyseg.plot_brain(t, view="lateral")
```

### ggplot

`geom_brain` returns a [plotnine](https://plotnine.org) object, so ggplot2's
grammar takes over — scales, themes, labs, and your own facetting:

```python
from plotnine import scale_fill_gradient2, labs
pyseg.geom_brain(t, sig=fdr_hits) + scale_fill_gradient2() + labs(fill="t")
```

### Subcortical surfaces

The other view of what `plot_aseg` draws as slices — the structures themselves,
in matplotlib, with no 3-D toolkit:

```python
pyseg.plot_subcortical(t, sig=hits, view="lateral", position="stacked")
pyseg.subcortical_regions()      # 16 names, same stems as aseg
```

A structure is a closed mesh of its own, so it has no shared boundary to trace
the way a cortical parcel does; what marks it out is its silhouette, and that is
what `sig` draws, occluded correctly by whatever is in front of it.

![](examples/sctx_example.png)

`cortex=True` draws the cortex around the structures, faded back so it shows where they sit and no more
(`cortex_alpha=`, 0 to 1, sets how much). It is fsaverage6's pial surface from nilearn's cache; pass any
`surf` that `plot_surface` takes instead. The structures are in fsaverage space, so use an fsaverage, not a
subject's own surfaces:

```python
pyseg.plot_subcortical(t, sig=hits, cortex=True)
```

![](examples/sctx_cortex.png)

If you would rather render with [yabplot](https://github.com/teanijarv/yabplot),
which does real 3-D through pyvista, pyseg can add the outline to the scene it
returns:

```python
import yabplot, pyseg
pl = yabplot.plot_subcortical(data=counts, custom_atlas_path=d,
                              display_type="object", views=views, layout=(1, 2))
pyseg.outline_meshes(pl, [f"{d}/{r}.vtk" for r in significant], lw=5)
pl.screenshot("fig.png")
```

`smooth=` should match how the renderer smoothed the meshes — yabplot's default
is `(15, 0.6)`, which is also pyseg's. Needs pyvista, which the renderer brought
in already.

### Cortical surface

Vertex-wise maps, drawn the same way: matplotlib only, ggseg's panels, and
`sig` traced as a border on top of everything.

```python
pyseg.plot_surface(d, sig=p_fdr < 0.05, surf="fsaverage6",   # left then right
                   cmap="RdBu_r", vmin=-0.5, vmax=0.5, ylabel="Cohen's d")
```

`d` is one value per vertex, left hemisphere first (nilearn's order), or
`{"left": ..., "right": ...}`. The mesh is read from nilearn's cache
(`~/nilearn_data/fsaverage6`), any folder laid out the same way, or a FreeSurfer subject folder
(`surf/lh.inflated`, `surf/lh.sulc`, ...) for a map on that subject's own surface. You need
nibabel; nilearn only if the mesh still has to be downloaded. `threshold=`
leaves the grey surface wherever |value| is under it.

The sulci show through the data: `sulc=` (0 to 1, default 0.5) is how much they darken it; 0 gives flat
colours, 1 the same shading as the bare grey surface.

![](examples/surface_sulc.png)

`style="3d"` draws the folded pial surface the way a 3-D renderer would: smooth light with a soft highlight, so
the folds read from the shading, in matplotlib, no pyvista. `view="oblique"` looks from the side, a little in
front and above. A border on a folded surface mostly runs down the sulcal walls, so in this style `sig` and the
parcellation are outlined around what is seen, one closed outline per region, and nothing behind a fold shows
through:

```python
fs = "$FREESURFER_HOME/subjects/fsaverage"          # a FreeSurfer subject folder works as surf=
pyseg.plot_surface(d, surf=fs, mesh="pial", style="3d", view="oblique", hemisphere="left",
                   sig=["superiorparietal_left", "precuneus_left"],
                   parcellation=f"{fs}/label/{{hemi}}.aparc.annot", cmap="RdBu_r")
```

![](examples/surface_3d.png)

`parcellation=` outlines an atlas over the map, in white under the `sig` border:

```python
fs = "$FREESURFER_HOME/subjects/fsaverage/label"
pyseg.plot_surface(d, sig=hits, parcellation=f"{fs}/{{hemi}}.aparc.annot")      # DK
pyseg.plot_surface(d, sig=hits, parcellation="{hemi}.HCP-MMP1.annot")           # Glasser
```

`{hemi}` becomes `lh` / `rh`. An annot made on fsaverage plots on fsaverage6 or
fsaverage5 as it is: the meshes are nested icospheres, so the coarser mesh's
vertices are the finer one's first ones. A label array per vertex works too. The faces are rasterised,
so a PDF stays small, but the outline stays vector. For a parcellated map, take the labels from the annot
itself: copying fsaverage5 labels onto fsaverage6 by nearest vertex leaves jagged borders and stray specks.

With `parcellation=`, `sig` can be region names, as in `plot_brain`. Each region gets its own outline:

```python
pyseg.plot_surface(d, sig=["posteriorcingulate_left", "isthmuscingulate_left"],
                   parcellation=f"{fs}/{{hemi}}.aparc.annot")
```

A boolean mask is outlined as a whole, so touching regions share one outline and the border between them is
not drawn ([`examples/surface_sig_regions.py`](examples/surface_sig_regions.py), on FreeSurfer's fsaverage):

![](examples/surface_sig_regions.png)

![](examples/surface_example.png)

### Connectome

```python
pyseg.plot_connectome(corr_df, atlas="dk", hemisphere="left", threshold=0.3)
```

## API

| | |
|---|---|
| `plot_brain(data, atlas, sig, ...)` | the workhorse; returns `(fig, ax)` |
| `plot_dk` / `plot_aseg` / `plot_tracts` | cortex / subcortical / JHU tracts |
| `plot_surface(data, sig, surf, ...)` | vertex-wise maps on fsaverage |
| `plot_connectome(edges, atlas, ...)` | arcs between region centroids |
| `geom_brain(data, atlas, sig, ...)` | the same, as a plotnine object |
| `as_brain_df(atlas)` | tidy polygons, ggseg's `as.data.frame()` |
| `brain_atlases()` | what's available, with region counts |
| `brain_regions(atlas)` | canonical region names |
| `brain_labels(atlas)` | the atlas' own labels (FreeSurfer names) |
| `brain_views(atlas)` | `(panel, hemisphere, view)` per panel |

## Region names

Names are matched loosely: `lh_bankssts`, `bankssts_left`, `L-bankssts` and
`Left bankssts` all hit the same region, so FreeSurfer output needs no renaming.
Each atlas also ships ggseg's own labels as aliases, so `Left-Thalamus` finds
`thalamusproper_left` even though FreeSurfer 7 dropped the `-Proper`. Anything
that still doesn't match warns instead of vanishing silently.

## Atlases

**23 atlases, no R required.** They ship with the package as one small gzipped
table each — 23 files, 2 MB in total.

| atlas | regions |
|---|---|
| `dk` | 70 |
| `aseg` | 26 |
| `glasser` | 359 |
| `jhu` | 21 |
| `schaefer7_100` … `schaefer7_900` | 100–884 |
| `schaefer17_100` … `schaefer17_1000` | 100–978 |

```python
pyseg.brain_atlases()      # every atlas with its region count
```

Schaefer's larger parcellations come up short of their nominal count: ggseg's
2-D traces lose the smallest parcels, so `schaefer7_900` draws 884 of 900. The
counts above are what actually draws. `schaefer7_1000` is not shipped at all —
in `ggsegSchaefer` it carries the same 884 labels as `schaefer7_900`.

To add another ggseg atlas, install its R package and run:

```sh
Rscript tools/export_ggseg_atlas.R dkt aal   # from the repo root
```

That writes `pyseg/data/<atlas>.tsv.gz`. R is a maintainer's tool, never a
user's. `atlas=` also takes a path to such a file, or to a directory of one
file per region if you trace your own.
[`pyseg/data/README.md`](pyseg/data/README.md) documents the file format.

## Geometry cleanup

ggseg's atlases were digitised region by region rather than built as a
partition, so neighbours genuinely overlap — in dk's left lateral panel 43 of
210 region pairs do, fusiform and inferior temporal by 15.6% of the smaller one.
Drawn as separate patches that reads as doubled, uneven borders. The exporter
cuts each region out of what has already been placed, smallest first, so a panel
is a true partition and every border is one line: overlap drops from 2.31% of
the panel's area to 0, and the covered area is unchanged. Set `TOPOLOGY <- FALSE`
in the exporter for ggseg's raw polygons.

The traced atlas geometry carries a few strays: sub-pixel rings, and slivers of
a parcel left in a view it barely reaches. They are invisible when filled, but
each one still takes an outline stroke, so with `sig` they show up as lone
specks and dashes. `pyseg` drops them on load — never the last shape a parcel
has, and never a hole. Outlines also get two rounds of corner cutting, since the
traces are coarse enough to look spiky once you stroke them; the cut is scaled
to each ring, so parcels keep their area to within 2% (`smooth=0` for the raw
geometry).

## Example

[`examples/dk_example.py`](examples/dk_example.py) plots a synthetic t-map on dk
and aseg, outlined regions in black. [`examples/gallery.py`](examples/gallery.py)
sweeps every layout against three outline weights.

![](examples/dk_example.png)

## Credits

Atlas geometry from [ggseg](https://github.com/ggseg/ggseg) (MIT) and
[python-ggseg](https://github.com/ggseg/python-ggseg). Repository layout
inspired by [yabplot](https://github.com/teanijarv/yabplot).
