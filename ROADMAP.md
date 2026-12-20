# Roadmap

## Next version (0.5)

### `plot_surface`: one significance outline per region

**Status: done** (on `roadmap-0.5-sig-per-region`). `sig` as region names with `parcellation=` gives one
contour per region; masks unchanged; tests and README added. Not done: `sig_per_region=True` for a mask plus
a parcellation; passing names covers it.

**Problem.** In `plot_surface`, `sig` is a boolean mask per vertex, and its border is drawn as the 0.5 contour of that
mask (`pyseg/__init__.py`, `plot_surface`, "The border of `sig` is its 0.5 contour"). When two significant regions
touch, for example posterior cingulate and isthmus cingulate, they form one connected area. They then get **one
merged outline**, and the boundary between them is not drawn. `plot_brain` (the flat ggseg-style panels) does not
have this problem: there `sig` is a list of region names, and each region is outlined on its own.

**Reproduce.**
```python
import nibabel as nib, numpy as np, pyseg
fs = "<fsaverage>/label"                                       # FreeSurfer fsaverage labels
lab = {h: nib.freesurfer.read_annot(f"{fs}/{p}.aparc.annot") for h, p in (("left", "lh"), ("right", "rh"))}
names = {h: np.array([n.decode() for n in lab[h][2]] + [""])[lab[h][0][:40962]] for h in lab}
sig = {h: np.isin(names[h], ["posteriorcingulate", "isthmuscingulate"]) for h in names}
pyseg.plot_surface(np.zeros(2 * 40962), sig=sig, parcellation=f"{fs}/{{hemi}}.aparc.annot",
                   hemisphere="left", view="medial")       # -> one outline around both regions
```

**Proposed API (backward compatible).**
- When `parcellation=` is given, also accept `sig` as **region names** (list, or `{region: bool}`), exactly as in
  `plot_brain`. The names are matched with the same forgiving rules (`lh_bankssts`, `bankssts_left`, ...).
- Each named region gets its **own** contour, drawn on top as now (`sig_color`, `sig_lw`, `smooth`).
- A boolean vertex mask keeps today's behaviour, i.e. a contour around the whole mask.
- Optional: `sig_per_region=True` for a boolean mask plus a parcellation. This splits the mask by parcel before
  contouring.

**Implementation sketch.**
- For each named region, build its vertex mask from the parcellation labels and run the existing contour code on it.
  Faces are already culled and sorted per view, so this means one extra contour pass per region.
- A cheaper equivalent: drop the vertices on any parcel border from the mask (every vertex of a face whose 3 labels
  differ), then run the current single contour. Each region becomes its own island.
  - This is what the downstream workaround in CHAMPAGNE `asd_grade.py` (`surf_figure`) does today.
  - It needs the mesh faces: `infl_{hemi}.gii.gz`, `darrays[1]`.
  - The outline then sits about half an edge inside the region.

**Test (add to `test_pyseg.py`).**
- Two adjacent DK regions given as `sig` names must produce two closed outlines (two connected components of drawn
  segments), not one.
- A single region must give the same result as passing its boolean mask.
- The boolean-mask path must stay unchanged (regression).

**Docs.**
- README "Cortical surface" section: show `sig=["posteriorcingulate_left", ...]` together with
  `parcellation="{hemi}.aparc.annot"`.
- Note that with a boolean mask, adjacent regions share one outline.

**Also worth a line in the README.** For a parcellated map, use the annot (`{hemi}.aparc.annot`) as the source of
labels. Nearest-vertex transfer from fsaverage5 labels to fsaverage6 gives jagged borders and stray specks.
