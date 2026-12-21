"""ggseg-style brain plots, with significance outlines that stay on top.

The one thing this fixes: ggseg draws each region as a single patch carrying
both its fill and its edge, so a neighbour drawn later paints over the black
outline of a significant region. Here fills and outlines are separate passes.
"""
import gzip
import os
import re
import warnings
from collections import namedtuple
from functools import lru_cache

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.patches import FancyArrowPatch, PathPatch
from matplotlib.path import Path
from matplotlib.transforms import Affine2D

__version__ = "0.5.1"
__all__ = ["plot_brain", "plot_dk", "plot_aseg", "plot_tracts", "plot_connectome",
           "geom_brain", "as_brain_df", "brain_atlases", "brain_regions",
           "brain_labels", "brain_views", "outline_meshes",
           "plot_subcortical", "subcortical_regions", "plot_surface"]

_DATA = os.path.join(os.path.dirname(__file__), "data")
_CMD = {"M": Path.MOVETO, "L": Path.LINETO, "Q": Path.CURVE3,
        "C": Path.CURVE4, "Z": Path.CLOSEPOLY}
_META = ("_aliases", "_panels")
# jhu is hand-vendored and flat; it names its own silhouette. Exported atlases
# are one directory per panel, with the silhouette in "_wall".
_FLAT_WALL = {"jhu": ["NA"]}
_HEMI = {"lh": "left", "l": "left", "left": "left", "lft": "left",
         "rh": "right", "r": "right", "right": "right", "rgt": "right"}

Panel = namedtuple("Panel", "name hemi side paths wall")


# ponytail: SVG subset the atlases use (M/L/Q/C/Z, absolute).
def _parse(svg):
    codes, verts, start = [], [], np.zeros(2)
    tokens = re.split("([A-Za-z])", svg)[1:]
    for cmd, values in zip(tokens[::2], tokens[1::2]):
        if cmd.upper() == "Z":
            points = start.reshape(1, 2)   # CLOSEPOLY repeats the subpath start,
        else:                              # so no vertex sits at a fake origin
            points = np.reshape([list(map(float, e.split(","))) for e in values.split() if e],
                                (-1, 2))
            if cmd.upper() == "M" and len(points):
                start = points[0]
        codes += [_CMD[cmd.upper()]] * len(points)
        verts.append(points)
    return np.array(codes), np.concatenate(verts)


def _canon(name):
    """Region name -> spelling-independent 'stem|hemi' key: 'lh_bankssts',
    'Left bankssts' and 'bankssts_left' all collapse to the same thing."""
    parts = re.split(r"[ _.\-]+", str(name).strip().lower())
    hemi = ""
    if len(parts) > 1 and parts[0] in _HEMI:
        hemi = _HEMI[parts.pop(0)]
    elif len(parts) > 1 and parts[-1] in _HEMI:
        hemi = _HEMI[parts.pop()]
    # FreeSurfer 7 dropped the "-Proper" suffix ggseg still carries on the thalamus.
    return "".join(parts).removesuffix("proper") + "|" + hemi


def _hemi(name):
    return _canon(name).rsplit("|", 1)[1] if name else ""


def _rings(path):
    """-> [(vertices, codes)], one per subpath."""
    at = [i for i, c in enumerate(path.codes) if c == Path.MOVETO] + [len(path.codes)]
    return [(path.vertices[a:b], path.codes[a:b]) for a, b in zip(at, at[1:])]


def _area(v):
    x, y = v[:, 0], v[:, 1]
    return abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2


def _despeckle(path, tol, ref=0.0, frac=0.02):
    """ggseg's traced geometry sheds strays: sub-pixel rings, and slivers of a
    parcel left behind in a view where the parcel barely reaches. Invisible when
    filled, but each still takes an outline stroke and shows up as a lone speck
    or dash.

    Drops a ring under `tol` across, or under `frac` of `ref` -- the area of the
    biggest ring that parcel has anywhere in the atlas. A small ring *inside* the
    shape's own main ring is a hole, and holes stay. None if nothing survives.
    """
    parts = _rings(path)
    area = [_area(v) for v, _ in parts]
    main = int(np.argmax(area))
    if area[main] < frac * ref:          # the parcel barely reaches this view
        return None
    inside = Path(*parts[main]).contains_point
    keep = [(v, c) for i, ((v, c), a) in enumerate(zip(parts, area))
            if (v.max(0) - v.min(0)).max() >= tol
            and (i == main or a >= frac * area[main] or inside(v.mean(0)))]
    if not keep:
        return None
    return Path(np.concatenate([v for v, _ in keep]), np.concatenate([c for _, c in keep]))


def _smooth(path, n, frac=0.006):
    """Corner cutting (Chaikin), cutting a distance set by the ring's own size
    rather than a fraction of each edge -- ggseg's traces are coarse enough to
    look spiky once you stroke them, but a fractional cut would visibly shrink
    the sparsely-traced parcels. Short zigzag edges round right off, long ones
    barely move. Curves are left alone."""
    if n <= 0:
        return path
    verts, codes = [], []
    for v, c in _rings(path):
        if not set(c) <= {Path.MOVETO, Path.LINETO, Path.CLOSEPOLY}:
            verts.append(v); codes.append(c); continue
        p = v[:-1]                                    # drop the CLOSEPOLY vertex
        if len(p) > 2 and np.allclose(p[0], p[-1]):
            p = p[:-1]                                # ...and the repeated first
        d = frac * (p.max(0) - p.min(0)).max()        # scaled to this ring
        for _ in range(n):
            edge = np.roll(p, -1, axis=0) - p
            t = np.minimum(0.25, d / np.maximum(np.hypot(*edge.T), 1e-12))[:, None]
            cut = np.empty((2 * len(p), 2))
            cut[0::2], cut[1::2] = p + t * edge, p + (1 - t) * edge
            p = cut
        verts.append(np.vstack([p, p[0]]))
        codes.append([Path.MOVETO] + [Path.LINETO] * (len(p) - 1) + [Path.CLOSEPOLY])
    return Path(np.concatenate(verts), np.concatenate(codes))


def _load(atlas):
    """Read an atlas -> ([(panel, hemi, side, {region: Path}, [wall])], aliases).

    Built-ins are one gzipped table each (see tools/export_ggseg_atlas.R); a
    directory of one file per region still works, for atlases you trace yourself.
    """
    packed = atlas if os.path.isfile(atlas) else os.path.join(_DATA, f"{atlas}.tsv.gz")
    if os.path.isfile(packed):
        panels, alias, paths, wall = [], {}, {}, {}
        with gzip.open(packed, "rt") as fh:
            for line in fh:
                kind, *rest = line.rstrip("\n").split("\t")
                if kind == "P":
                    panels.append(tuple(rest[:3]))
                elif kind == "A":
                    alias[rest[0]] = rest[1]
                elif kind in "RW":
                    pan, name, svg = rest
                    d = wall if kind == "W" else paths
                    d.setdefault(pan, {})[name] = Path(*_parse(svg)[::-1])
        return ([(p, h, s, paths.get(p, {}), list(wall.get(p, {}).values()))
                 for p, h, s in panels], alias)

    wd = atlas if os.path.isdir(atlas) else os.path.join(_DATA, atlas)
    if not os.path.isdir(wd):
        raise ValueError(f"unknown atlas {atlas!r}; built-in: {sorted(brain_atlases())}")
    name = os.path.basename(wd.rstrip("/"))
    spec = os.path.join(wd, "_panels")
    rows = ([ln.rstrip("\n").split("\t") for ln in open(spec) if ln.strip()]
            if os.path.isfile(spec) else [("", "", "")])
    wall_names = _FLAT_WALL.get(name, [])
    raw = []
    for pname, hemi, side in rows:
        pdir = os.path.join(wd, pname)
        paths, wall = {}, []
        for f in sorted(os.listdir(pdir)):
            if f in _META or os.path.isdir(os.path.join(pdir, f)):
                continue
            with open(os.path.join(pdir, f)) as fh:
                path = Path(*_parse(fh.read())[::-1])
            (wall.append(path) if f.startswith("_") or f in wall_names
             else paths.__setitem__(f, path))
        raw.append((pname or name, hemi, side, paths, wall))
    alias = {}
    if os.path.isfile(os.path.join(wd, "_aliases")):
        with open(os.path.join(wd, "_aliases")) as fh:
            alias = dict(ln.rstrip("\n").split("\t") for ln in fh if "\t" in ln)
    return raw, alias


@lru_cache(maxsize=None)
def _atlas(atlas, smooth=2):
    """-> (tuple of Panel, dict of ggseg label -> region name)."""
    raw, alias = _load(atlas)

    ref = {}                    # biggest each parcel gets anywhere in the atlas
    for r in raw:
        for k, pl in r[3].items():
            ref[k] = max(ref.get(k, 0.0), max(_area(v) for v, _ in _rings(pl)))

    out = []
    for pname, hemi, side, paths, wall in raw:
        # 0.003 of the panel: ggseg's strays are all under 0.002, real rings
        # start around 0.005.
        span = Path.make_compound_path(*(list(paths.values()) + wall)).get_extents()
        tol = 0.003 * max(span.width, span.height)
        out.append(Panel(pname, hemi, side,
                         {k: _smooth(c, smooth) for k, v in paths.items()
                          if (c := _despeckle(v, tol, ref[k])) is not None},
                         [_smooth(c, smooth) for w in wall
                          if (c := _despeckle(w, tol)) is not None]))

    # A parcel small enough to be all speck is still a parcel: put it back whole,
    # in whichever panel shows most of it.
    kept = {k for p in out for k in p.paths}
    for k in {k for r in raw for k in r[3]} - kept:
        i = max((i for i, r in enumerate(raw) if k in r[3]),
                key=lambda i: raw[i][3][k].get_extents().size.max())
        out[i].paths[k] = _smooth(raw[i][3][k], smooth)
    return tuple(out), alias


def brain_atlases():
    """Every built-in atlas, with its region count."""
    return {a: len(brain_regions(a)) for a in
            sorted(f[:-7] for f in os.listdir(_DATA) if f.endswith(".tsv.gz"))}


def brain_regions(atlas="dk"):
    """Region names this atlas draws."""
    return sorted({k for p in _atlas(atlas)[0] for k in p.paths})


def brain_labels(atlas="dk"):
    """The atlas' own labels (FreeSurfer names, where ggseg carries them)."""
    return sorted(_atlas(atlas)[1])


def brain_views(atlas="dk"):
    """(panel, hemisphere, view) of each panel, in ggseg's left-to-right order."""
    return [(p.name, p.hemi, p.side) for p in _atlas(atlas)[0]]


def _norm(values, vmin, vmax):
    """Colour limits from the data unless given. Equal limits (one value, or a
    constant map) are stretched to 0, as yabplot does: the value then gets its
    end of the colormap and matches the colorbar, instead of the low end."""
    lo = min(values, default=0) if vmin is None else vmin
    hi = max(values, default=1) if vmax is None else vmax
    if lo == hi:
        lo, hi = (0, hi) if hi > 0 else (lo, 0) if lo < 0 else (-0.1, 0.1)
    return mpl.colors.Normalize(lo, hi)


def _colorbar(fig, ax, norm, cmap, colorbar, has_data, ylabel):
    """colorbar : True, False, or "hidden" -- its room is kept but left empty,
    so brains that share one colorbar line up with one that has it."""
    if colorbar == "hidden" or (colorbar and has_data):
        cb = fig.colorbar(mpl.cm.ScalarMappable(norm, cmap), ax=ax,
                          fraction=0.025, pad=0.02)
        cb.set_label(ylabel)
        cb.ax.set_visible(colorbar != "hidden")


def _as_dict(data, names):
    """data -> {region: value}. A dict or Series; a DataFrame with the region
    names in its first column and the values in its second (or one column,
    indexed by region); or an array with one value per region, in `names` order."""
    if data is None:
        return {}
    if getattr(data, "ndim", 1) == 2 and hasattr(data, "iloc"):        # DataFrame
        data = (dict(zip(data.iloc[:, 0], data.iloc[:, 1])) if data.shape[1] > 1
                else data.iloc[:, 0])
    if hasattr(data, "items"):
        return dict(data.items())
    data = list(np.ravel(data))
    if len(data) != len(names):
        raise ValueError(f"data has {len(data)} values but there are {len(names)} "
                         "regions; pass a dict for some of them")
    return dict(zip(names, data))


def _match(names, data, sig, alias=(), what="atlas"):
    """Map user region names onto ours, warning about what didn't land."""
    lut = {_canon(a): k for a, k in dict(alias).items() if k in names}
    lut.update({_canon(k): k for k in names})       # a region's own name wins
    data = {lut.get(_canon(k), k): v for k, v in data.items()}
    sig = [lut.get(_canon(k), k) for k in sig]
    unknown = [k for k in list(data) + sig if k not in names]
    if unknown:
        warnings.warn(f"not in {what}, ignored: {unknown}")
    return data, sig


def _resolve(atlas, data, sig):
    ps, alias = _atlas(atlas)
    names = {k for p in ps for k in p.paths}
    return _match(names, data, sig, alias, f"atlas {atlas!r}")


def _select(ps, hemisphere, view):
    sel = [p for p in ps if view in (None, p.side)
           and (hemisphere is None or p.hemi in (hemisphere, ""))]
    if not sel:
        raise ValueError(f"no panel matches hemisphere={hemisphere!r} view={view!r}; "
                         f"have {[(p.hemi, p.side) for p in ps]}")
    return sel


def _grid(sel, position):
    """-> per-panel (dx, dy), tiling the panels ggseg-style."""
    box = [Path.make_compound_path(*(list(p.paths.values()) + p.wall)).get_extents()
           for p in sel]
    cw, ch = max(b.width for b in box), max(b.height for b in box)
    pad = 0.03 * cw
    if position not in ("dispersed", "stacked"):
        raise ValueError(f"position must be 'dispersed' or 'stacked', not {position!r}")
    # ggseg stacks hemispheres down and views across. Panels sharing neither
    # (aseg's coronal and sagittal-midline) would land in opposite corners with
    # a hole in the other two, so they stay in one row.
    rows = list(dict.fromkeys(p.hemi for p in sel))
    cols = list(dict.fromkeys(p.side for p in sel))
    cells = ([(rows.index(p.hemi), cols.index(p.side)) for p in sel]
             if position == "stacked" and len(rows) * len(cols) == len(sel)
             else [(0, i) for i in range(len(sel))])
    return [(c * (cw + pad) + (cw - b.width) / 2 - b.x0,
             r * (ch + pad) + (ch - b.height) / 2 - b.y0)
            for (r, c), b in zip(cells, box)]


def _lay_out(atlas, hemisphere, view, position, smooth):
    """-> ([(region, Path)], [wall Path]) with the panels tiled into place."""
    sel = _select(_atlas(atlas, smooth)[0], hemisphere, view)
    fills, walls = [], []
    for panel, (dx, dy) in zip(sel, _grid(sel, position)):
        move = Affine2D().translate(dx, dy).transform_path
        fills += [(k, move(v)) for k, v in panel.paths.items()
                  if not hemisphere or _hemi(k) in ("", hemisphere)]
        walls += [move(w) for w in panel.wall]
    return fills, walls


def plot_brain(data=None, atlas="dk", sig=(), hemisphere=None, view=None,
               position="dispersed", smooth=2, cmap="Spectral", vmin=None, vmax=None,
               na_color="0.85", edgecolor="w", lw=0.5, sig_color="k", sig_lw=2.0,
               dim=None,
               background="w", figsize=None, title="", ylabel="", colorbar=True,
               ax=None):
    """Plot values on a brain atlas.

    data : region name -> value (`brain_regions()`): a dict or Series, a
           DataFrame (names, values), or an array in `brain_regions()` order.
    sig  : region names to outline in `sig_color`, drawn above every fill and
           every other outline -- no more fixing the stacking in Illustrator.
           Accepts a list/set of names, or a dict of name -> bool.
    hemisphere : "left" / "right", or None for both.
    view : one of `brain_views(atlas)`'s views ("lateral", "medial", ...), or None.
    position : "dispersed" (one row, as ggseg) or "stacked" (hemispheres x
               views, as ggseg's; atlases whose panels share neither, like
               aseg, stay in one row).
    smooth : rounds of corner cutting on the outlines; 0 for ggseg's raw traces.
    dim : opacity for everything not in `sig`, 0 to 1. Fades the rest of the
          brain back so the result carries the figure, instead of relying on the
          outline alone. None leaves every region at full strength.
    colorbar : True, False, or "hidden" to keep its room empty, so brains
               that share one colorbar line up.
    Returns (fig, ax); nothing is shown or saved for you.
    """
    if isinstance(sig, dict):
        sig = [k for k, v in sig.items() if v]
    data, sig = _resolve(atlas, _as_dict(data, brain_regions(atlas)), sig)

    fills, walls = _lay_out(atlas, hemisphere, view, position, smooth)

    verts = np.concatenate([p.vertices for _, p in fills] + [w.vertices for w in walls])
    (x0, y0), (x1, y1) = verts.min(0) - 1, verts.max(0) + 1
    if ax is None:
        figsize = figsize or (14, 14 * (y1 - y0) / (x1 - x0))
        fig, ax = plt.subplots(figsize=figsize, facecolor=background)
        ax.set_facecolor(background)
    fig = ax.figure
    ax.set(xlim=(x0, x1), ylim=(y1, y0), aspect=1)   # y flipped: SVG coords
    ax.axis("off")
    ax.set_title(title)

    values = [v for k, v in data.items() if k in dict(fills)]
    cmap = cmap if isinstance(cmap, mpl.colors.Colormap) else mpl.colormaps[cmap]
    norm = _norm(values, vmin, vmax)

    wall_c = mpl.colors.to_rgba(na_color)
    if dim is not None:                 # the wall fades with everything else,
        wall_c = wall_c[:3] + (dim,)    # or it ends up the loudest thing left
    for w in walls:      # silhouette / medial wall: the "no data here" fill
        ax.add_patch(PathPatch(w, facecolor=wall_c, edgecolor="none", zorder=0))
    for name, p in fills:
        c = mpl.colors.to_rgba(cmap(norm(data[name])) if name in data else na_color)
        if dim is not None and name not in sig:
            c = c[:3] + (dim,)
        ax.add_patch(PathPatch(p, facecolor=c, edgecolor="none", zorder=1))
    for _, p in fills:                                   # every outline, then
        ax.add_patch(PathPatch(p, facecolor="none", edgecolor=edgecolor,
                               lw=lw, zorder=2))
    for name, p in fills:                                # the significant ones on top
        if name in sig:
            ax.add_patch(PathPatch(p, facecolor="none", edgecolor=sig_color,
                                   lw=sig_lw, zorder=3))

    _colorbar(fig, ax, norm, cmap, colorbar, bool(values), ylabel)
    return fig, ax


_SCTX_PANELS = [("left", "lateral", 180), ("left", "medial", 0),
                ("right", "medial", 180), ("right", "lateral", 0)]


@lru_cache(maxsize=None)
def _sctx():
    """-> ({hemi: (verts, faces, normals, structure index)}, structure names)."""
    z = np.load(os.path.join(_DATA, "sctx.npz"))
    mesh = {}
    for h in ("left", "right"):
        v, f = z[f"{h}_v"].astype(float), z[f"{h}_f"].astype(int)
        n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        if (n * (v[f].mean(1) - v[f].mean(1).mean(0))).sum() < 0:
            n, f = -n, f[:, ::-1]                   # normals point outwards
        mesh[h] = (v, f, n, z[f"{h}_lab"].astype(int))
    return mesh, [str(x) for x in z["structs"]]


def subcortical_regions():
    """Structure names `plot_subcortical` draws. Same stems as aseg, so data
    keyed for the flat atlas plots on the surfaces without renaming."""
    return sorted(f"{s}_{h}" for s in _sctx()[1] for h in ("left", "right"))


def _camera(azim, elev=0.0):
    """-> (towards the viewer, 2x3 projection onto the page), for a camera
    circling the brain at this azimuth, `elev` degrees above it."""
    a, e = np.radians(azim), np.radians(elev)
    fwd = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    right = np.array([-np.sin(a), np.cos(a), 0.0])
    return fwd, np.stack([right, np.cross(fwd, right)])


def _tile(sel, tris, position, figsize, background, ax):
    """-> (per-panel offset, fig, ax): 3-D panels tiled the way _grid tiles
    the flat ones, hemispheres down and views across when stacked."""
    box = [np.array([t.reshape(-1, 2).min(0), t.reshape(-1, 2).max(0)]) for t in tris]
    cw = max(b[1, 0] - b[0, 0] for b in box)
    ch = max(b[1, 1] - b[0, 1] for b in box)
    pad = 0.04 * cw
    if position not in ("dispersed", "stacked"):
        raise ValueError(f"position must be 'dispersed' or 'stacked', not {position!r}")
    rows = list(dict.fromkeys(h for h, _, _ in sel))
    cols = list(dict.fromkeys(s for _, s, _ in sel))
    cells = ([(rows.index(h), cols.index(s)) for h, s, _ in sel]
             if position == "stacked" and len(rows) * len(cols) == len(sel)
             else [(0, i) for i in range(len(sel))])
    off = [np.array([c * (cw + pad) + (cw - (b[1, 0] - b[0, 0])) / 2 - b[0, 0],
                     -r * (ch + pad) + (ch - (b[1, 1] - b[0, 1])) / 2 - b[0, 1]])
           for (r, c), b in zip(cells, box)]
    if ax is None:
        nrow = 1 + max(r for r, _ in cells)
        ncol = 1 + max(c for _, c in cells)
        figsize = figsize or (4.5 * ncol, 4.5 * nrow * ch / cw)
        fig, ax = plt.subplots(figsize=figsize, facecolor=background)
        ax.set_facecolor(background)
    return off, ax.figure, ax


def _silhouette(f, front):
    """Edges with a front-facing face on one side and a back-facing one on the
    other. A subcortical structure is a closed mesh of its own -- not one face
    straddles two of them -- so it has no shared boundary to trace the way a
    cortical parcel does. What marks it out is its outline against the camera."""
    e = np.sort(np.stack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], 1).reshape(-1, 2), 1)
    fid = np.repeat(np.arange(len(f)), 3)
    o = np.lexsort((e[:, 1], e[:, 0]))
    e, fid = e[o], fid[o]
    pair = np.flatnonzero((e[1:] == e[:-1]).all(1))          # closed mesh: always 2
    return e[pair][front[fid[pair]] != front[fid[pair + 1]]]


def plot_subcortical(data=None, sig=(), hemisphere=None, view=None,
                     position="dispersed", cmap="Spectral", vmin=None, vmax=None,
                     na_color="0.85", sig_color="k", sig_lw=2.0, dim=None,
                     background="w", cortex=None, cortex_alpha=0.25,
                     figsize=None, title="", ylabel="", colorbar=True, ax=None):
    """Subcortical structures as surfaces, laid out like the flat panels.

    The other view of what `plot_aseg` draws as a coronal and a sagittal slice.
    Names come from `subcortical_regions()`; FreeSurfer's (Left-Hippocampus)
    work too. `sig` structures get their silhouette drawn on top, so nothing in
    front of them can paint over it.

    view : "lateral" or "medial"; hemisphere : "left" or "right".
    position : "dispersed" (one row) or "stacked" (hemispheres x views).
    dim : opacity for everything not in `sig`, 0 to 1.
    cortex : draw that hemisphere's cortex around the structures, for where
             they sit: True for fsaverage6, or what `plot_surface` takes as
             `surf` (its pial mesh is used; the structures are in fsaverage
             space, so a subject's own surfaces will not line up).
    cortex_alpha : 0 to 1, how much the cortex stands out from the background.
    Returns (fig, ax); matplotlib only, no 3-D toolkit.
    """
    if isinstance(sig, dict):
        sig = [k for k, v in sig.items() if v]
    ctx = _cortex("fsaverage6" if cortex is True else cortex, "pial") if cortex else {}
    bg = np.asarray(mpl.colors.to_rgba(background))
    data, sig = _match(set(subcortical_regions()),
                       _as_dict(data, subcortical_regions()), sig,
                       what="the subcortical surfaces")

    mesh, structs = _sctx()
    sel = [p for p in _SCTX_PANELS if view in (None, p[1])
           and hemisphere in (None, p[0])]
    if not sel:
        raise ValueError(f"no panel matches hemisphere={hemisphere!r} view={view!r}")

    cmap = cmap if isinstance(cmap, mpl.colors.Colormap) else mpl.colormaps[cmap]
    values = [v for k, v in data.items()]
    norm = _norm(values, vmin, vmax)

    panels = []
    for hemi, side, azim in sel:
        v, f, n, lab = mesh[hemi]
        fwd, P = _camera(azim)
        uv, dep = v @ P.T, v @ fwd
        front = (n @ fwd) > 0
        order = np.argsort(dep[f].mean(1)[front])            # painter's algorithm

        light = fwd + 0.45 * P[1] - 0.25 * P[0]
        shade = 0.55 + 0.45 * np.clip(n[front] @ (light / np.linalg.norm(light)), 0, 1)
        face = np.array([(cmap(norm(data[r])) if r in data else mpl.colors.to_rgba(na_color))
                         for r in (f"{structs[i]}_{hemi}" for i in lab[f[:, 0]][front])])
        face[:, :3] *= shade[:, None]
        seam = np.full(len(face), 0.2)   # hairline that seals the triangle seams
        if dim is not None:
            faded = np.array([f"{structs[i]}_{hemi}" not in sig
                              for i in lab[f[:, 0]][front]])
            face[faded, 3] = dim
            seam[faded] = 0.0            # a stroked seam blends twice once the
                                         # face is transparent, and stipples it

        # Structures occlude each other, so an outline behind one is hidden.
        # Two depth tests, not one: a structure must not cull its own rim. At a
        # rim the surface just inside it is several mm nearer within one cell,
        # so a single buffer with a tolerance loose enough to keep the rim lets
        # everything behind print through, and a tight one dashes the rim.
        res = 160
        cen, cdep = uv[f[front]].mean(1), dep[f[front]].mean(1)
        lo, span = cen.min(0), (cen.max(0) - cen.min(0)).max()
        cell = ((cen - lo) / span * (res - 1)).astype(int).clip(0, res - 1)
        who = lab[f[:, 0]][front]

        def zbuf(mask):
            b = np.full((res, res), -np.inf)
            np.maximum.at(b, (cell[mask, 1], cell[mask, 0]), cdep[mask])
            return b

        self_buf = {i: zbuf(who == i) for i in np.unique(who)}

        segs = []
        for i, st in enumerate(structs):
            if f"{st}_{hemi}" not in sig:
                continue
            keep = lab[f[:, 0]] == i
            e = _silhouette(f[keep], front[keep])
            if not len(e):
                continue
            q = (((uv[e].mean(1) - lo) / span * (res - 1)).astype(int).clip(0, res - 1))
            d = dep[e].mean(1)
            other = zbuf(who != i)[q[:, 1], q[:, 0]]
            mine = self_buf[i][q[:, 1], q[:, 0]]
            vis = (~np.isfinite(other) | (d >= other - 1.0)) & (d >= mine - 6.0)
            # Depth alone cannot separate the outline from the silhouette of
            # every interior fold: at the rim the surface just inside it is
            # nearer, so a tolerance tight enough to drop the folds eats the
            # outline too. They differ by connectivity instead -- the rim is one
            # long chain, a fold is a short one.
            if vis.any():
                q = e[vis]
                ids = np.unique(q)
                idx = np.searchsorted(ids, q)
                G = sparse.coo_matrix((np.ones(2 * len(idx)),
                                       (np.r_[idx[:, 0], idx[:, 1]],
                                        np.r_[idx[:, 1], idx[:, 0]])),
                                      shape=(len(ids),) * 2).tocsr()
                _, cc = connected_components(G, directed=False)
                u, cnt = np.unique(cc[idx[:, 0]], return_counts=True)
                vis[np.flatnonzero(vis)] = np.isin(cc[idx[:, 0]],
                                                   u[cnt >= max(8, 0.15 * cnt.max())])
            segs.append(uv[e][vis])
        # The cortex, behind everything: shaded grey, then faded toward the
        # background, so it reads as where the structures sit and no more.
        ctri, cface = np.zeros((0, 3, 2)), np.zeros((0, 4))
        if hemi in ctx:
            cv, cf, cn, _ = ctx[hemi]
            cfront = (cn @ fwd) > 0
            cff = cf[cfront]
            cshade = 0.45 + 0.55 * np.clip(cn[cfront] @ (light / np.linalg.norm(light)), 0, 1)
            cface = bg + cortex_alpha * (np.c_[np.tile(cshade[:, None] * 0.55, 3),
                                               np.ones(len(cff))] - bg)
            corder = np.argsort((cv @ fwd)[cff].mean(1))
            ctri, cface = (cv @ P.T)[cff][corder], cface[corder]
        panels.append((uv[f][front][order], face[order], seam[order],
                       np.concatenate(segs) if segs else np.zeros((0, 2, 2)), ctri, cface))

    off, fig, ax = _tile(sel, [np.concatenate([t, c]) for t, *_, c, _ in panels],
                         position, figsize, background, ax)
    ax.set(aspect=1)
    ax.axis("off")
    ax.set_title(title)

    for (tri, face, seam, seg, ctri, cface), d in zip(panels, off):
        if len(ctri):
            ax.add_collection(PolyCollection(ctri + d, facecolors=cface, edgecolors=cface,
                                             linewidths=0.2, zorder=0.5, rasterized=True))
        ax.add_collection(PolyCollection(tri + d, facecolors=face, edgecolors=face,
                                         linewidths=seam, zorder=1))
        if len(seg):
            ax.add_collection(LineCollection(seg + d, colors=sig_color, lw=sig_lw,
                                             capstyle="round", zorder=3))
    ax.autoscale_view()
    _colorbar(fig, ax, norm, cmap, colorbar, bool(values), ylabel)
    return fig, ax


@lru_cache(maxsize=None)
def _cortex(surf, mesh):
    """-> {hemi: (verts, faces, normals, sulc)} for an fsaverage-style folder:
    {mesh}_{hemi}.gii(.gz) and sulc_{hemi}.gii(.gz), which is nilearn's layout,
    or a FreeSurfer subject (surf/lh.inflated, surf/lh.sulc, ...). A bare name
    ("fsaverage6") looks in nilearn's cache, fetching it with nilearn if it is
    not there yet."""
    import nibabel as nib
    wd = surf if os.path.isdir(surf) else os.path.join(
        os.environ.get("NILEARN_DATA", os.path.expanduser("~/nilearn_data")), surf)
    if not os.path.isdir(wd):
        from nilearn import datasets       # downloads into the folder above
        datasets.fetch_surf_fsaverage(surf)

    def read(stem):
        for ext in (".gii.gz", ".gii"):
            if os.path.isfile(p := os.path.join(wd, stem + ext)):
                return [d.data for d in nib.load(p).darrays]
        raise FileNotFoundError(f"no {stem}.gii(.gz) in {wd}")

    fs = os.path.isdir(os.path.join(wd, "surf"))           # a FreeSurfer subject
    out = {}
    for h in ("left", "right"):
        if fs:
            stem = os.path.join(wd, "surf", h[0] + "h.")
            v, f = nib.freesurfer.read_geometry(stem + {"infl": "inflated"}.get(mesh, mesh))
            sulc = nib.freesurfer.read_morph_data(stem + "sulc")
        else:
            v, f = read(f"{mesh}_{h}")
            sulc = read(f"sulc_{h}")[0]
        v, f = v.astype(float), f.astype(int)
        n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        out[h] = (v, f, n, np.asarray(sulc, float))
    return out


def _per_hemi(x, mesh, what):
    """Vertex data -> {hemi: array}: a dict by hemisphere, or one array with
    left then right, as nilearn and FreeSurfer concatenate them."""
    if x is None or isinstance(x, dict):
        return {h: np.asarray(a) for h, a in (x or {}).items()}
    x, nl = np.asarray(x), len(mesh["left"][0])
    if len(x) != nl + len(mesh["right"][0]):
        raise ValueError(f"{what} has {len(x)} vertices; this surface has "
                         f"{nl} + {len(mesh['right'][0])}")
    return {"left": x[:nl], "right": x[nl:]}


def _parcels(parcellation, surface):
    """-> {hemi: label per vertex}. Takes labels in the form `data` takes, or an
    .annot path with "{hemi}" where lh/rh goes ("lh.aparc.annot" -> "{hemi}.aparc.annot").
    fsaverage meshes are nested icospheres -- fsaverage6's 40962 vertices are
    fsaverage's first 40962 -- so an annot made on a finer one is cut down to
    the mesh, no resampling."""
    if isinstance(parcellation, str):
        import nibabel as nib
        parcellation = {h: np.array([n.decode() for n in a[2]] + [""])[a[0]]   # -1 -> ""
                        for h in ("left", "right")
                        for a in [nib.freesurfer.read_annot(parcellation.format(hemi=h[0] + "h"))]}
    if isinstance(parcellation, dict):
        out = {}
        for h, lab in parcellation.items():
            n = len(surface[h][0])
            if len(lab) < n:
                raise ValueError(f"parcellation has {len(lab)} {h} vertices, the "
                                 f"surface {n}; it must be on this mesh or a finer one")
            out[h] = np.asarray(lab)[:n]
        return out
    return _per_hemi(parcellation, surface, "parcellation")


def _is_names(sig):
    """sig given as region names (list, or {region: bool}) rather than a mask."""
    if isinstance(sig, dict):
        return not set(sig) <= {"left", "right"}
    return isinstance(sig, (list, tuple, set)) and any(isinstance(k, str) for k in sig)


def _sig_regions(sig, parcels):
    """Region names -> {hemi: [vertex mask per region]}, names matched as in
    plot_brain ('lh_bankssts', 'bankssts_left', ...); no hemi means both."""
    if isinstance(sig, dict):
        sig = [k for k, v in sig.items() if v]
    want = [_canon(k).rsplit("|", 1) for k in sig]
    out, hit = {}, set()
    for h, lab in parcels.items():
        for name in np.unique(lab):
            stem = _canon(name).rsplit("|", 1)[0]
            for i, (s, kh) in enumerate(want):
                if name != "" and s == stem and kh in ("", h):
                    out.setdefault(h, []).append(lab == name)
                    hit.add(i)
    if missed := [k for i, k in enumerate(sig) if i not in hit]:
        warnings.warn(f"not in parcellation, ignored: {missed}")
    return out


def _unhidden(seg, tri, tri_dep, tol=1.5):
    """Segments (k, 2, 3: page x, y and depth) not hidden behind a nearer face:
    a depth buffer of the faces' centres, `tol` mm deep so a line is not hidden
    by the very sheet it lies on. -> (k', 2, 2)."""
    if not len(seg):
        return np.zeros((0, 2, 2))
    res = 500
    cen = tri.mean(1)
    lo, span = cen.min(0), (cen.max(0) - cen.min(0)).max()
    def cell(q):
        return ((q - lo) / span * (res - 1)).astype(int).clip(0, res - 1)
    buf = np.full((res, res), -np.inf)
    c = cell(cen)
    np.maximum.at(buf, (c[:, 1], c[:, 0]), tri_dep)
    mid = seg.mean(1)
    q = cell(mid[:, :2])
    return seg[mid[:, 2] >= buf[q[:, 1], q[:, 0]] - tol][..., :2]


def _seen(tri, label, res=1000):
    """The label of the face seen at each pixel of a panel: the faces (in
    painter's order, far to near) drawn off-screen with no antialiasing, each
    coloured by its label, so a pixel keeps the nearest face's. -1 where no
    face is. -> (image, lower-left corner, pixel size)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    lo, hi = tri.reshape(-1, 2).min(0), tri.reshape(-1, 2).max(0)
    px = (hi - lo).max() / res
    W, H = (np.ceil((hi - lo) / px)).astype(int) + 1
    fig = mpl.figure.Figure(figsize=(W / 100, H / 100), dpi=100, facecolor="k")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.set(xlim=(lo[0], lo[0] + W * px), ylim=(lo[1], lo[1] + H * px))
    code = np.asarray(label, np.int64) + 1                # 0, black, is "no face"
    rgb = np.c_[code >> 16 & 255, code >> 8 & 255, code & 255] / 255
    ax.add_collection(PolyCollection(tri, facecolors=rgb, edgecolors=rgb, linewidths=0.6,
                                     antialiased=False))
    FigureCanvasAgg(fig).draw()
    img = np.asarray(fig.canvas.buffer_rgba())[::-1, :, :3].astype(np.int64)
    return (img[..., 0] << 16 | img[..., 1] << 8 | img[..., 2]) - 1, lo, px


def _outline(seen, k, lo, px, sigma=1.5):
    """Segments around the pixels where label k is seen: the 0.5 contour of
    that mask, blurred a little so it does not stair-step. -> (n, 2, 2)."""
    from contourpy import contour_generator
    from scipy.ndimage import gaussian_filter
    r, c = np.nonzero(seen == k)
    if not len(r):
        return np.zeros((0, 2, 2))
    pad = int(4 * sigma) + 2                              # work on its bounding box
    r0, c0 = max(r.min() - pad, 0), max(c.min() - pad, 0)
    m = (seen[r0:r.max() + pad, c0:c.max() + pad] == k).astype(float)
    m = np.pad(gaussian_filter(m, sigma), 1)              # closed at the crop's edge
    lines = [l for l in contour_generator(z=m).lines(0.5) if len(l) > 1]
    if not lines:
        return np.zeros((0, 2, 2))
    seg = np.concatenate([np.stack([l[:-1], l[1:]], 1) for l in lines])
    return (seg - 1 + [c0, r0]) * px + lo


def _borders(f, lab, uv, smooth=4):
    """Segments along the borders between labels: through the midpoints of the
    edges a face's labels change across, meeting at its centre where a face
    touches three parcels. Then relaxed toward their neighbours, `smooth`
    times, so they do not stair-step along the triangles; junctions hold."""
    N = len(uv)
    a, b, c = lab[f].T
    edge = [np.sort(f[:, [i, j]], 1) for i, j in ((0, 1), (1, 2), (2, 0))]
    key = [e[:, 0] * N + e[:, 1] for e in edge]           # one point per mesh edge
    diff = np.stack([a != b, b != c, c != a], 1)
    two, three = diff.sum(1) == 2, diff.all(1)
    pairs = [np.stack([key[i][k], key[j][k]], 1) for i, j in ((0, 1), (1, 2), (0, 2))
             for k in [two & diff[:, i] & diff[:, j]]]
    cen = N * N + np.flatnonzero(three)                     # and one per 3-way face
    pairs += [np.stack([cen, key[i][three]], 1) for i in range(3)]
    pairs = np.concatenate(pairs)
    if not len(pairs):
        return np.zeros((0, 2, uv.shape[1]))
    ids, idx = np.unique(pairs, return_inverse=True)
    idx = idx.reshape(-1, 2)
    mid = ids < N * N
    pos = np.empty((len(ids), uv.shape[1]))
    pos[mid] = (uv[ids[mid] // N] + uv[ids[mid] % N]) / 2
    pos[~mid] = uv[f[ids[~mid] - N * N]].mean(1)
    A = sparse.coo_matrix((np.ones(2 * len(idx)), (np.r_[idx[:, 0], idx[:, 1]],
                                                  np.r_[idx[:, 1], idx[:, 0]])),
                          shape=(len(ids),) * 2).tocsr()
    deg = np.asarray(A.sum(1)).ravel()
    run = (deg == 2)[:, None]                               # not a junction or an end
    for _ in range(smooth):
        pos = np.where(run, 0.5 * pos + 0.5 * (A @ pos) / deg.clip(1)[:, None], pos)
    return pos[idx]


def plot_surface(data=None, sig=None, surf="fsaverage6", mesh="infl",
                 hemisphere=None, view=None, position="dispersed", threshold=None,
                 smooth=2, cmap="Spectral", vmin=None, vmax=None, na_color="0.85",
                 parcellation=None, edgecolor="w", lw=0.4, sulc=None, style="flat",
                 sig_color="k", sig_lw=1.5, dim=None, background="w",
                 figsize=None, title="", ylabel="", colorbar=True, ax=None):
    """Vertex-wise data on the cortical surface, laid out like the flat panels.

    data : one value per vertex -- an array with left then right (nilearn's
           order), or {"left": array, "right": array}. NaN is "no data".
    sig  : boolean per vertex, in the same form. Its border is drawn on top
           in `sig_color`, as `sig` regions are everywhere else in pyseg.
           With `parcellation=`, region names too (list, or {region: bool}),
           as in plot_brain: each region gets its own outline, so touching
           regions keep the border between them. A mask is outlined as one.
    surf : fsaverage name ("fsaverage5", "fsaverage6", ...) from nilearn's cache,
           a folder laid out the same way, or a FreeSurfer subject folder
           (surf/lh.inflated, surf/lh.sulc, ...). mesh : "infl", "pial", "white".
    style : "flat" (ggseg's look: two-tone sulci, soft light) or "3d" (smooth
            light with a highlight, so the folds read from the shading; made
            for mesh="pial" and view="oblique").
    view : "lateral", "medial", or "oblique" (from the side, a little in front
           and above); None for lateral and medial.
    sulc : 0 to 1, how much the sulci darken the data, so the folds show
           through it; 0 is flat colour, 1 the bare surface's own shading.
           Default 0.5 for style="flat", 0 for "3d" (the light shows them).
    threshold : values with |value| under it show the bare surface.
    smooth : rounds of smoothing on the `sig` and parcellation borders;
             0 follows the mesh exactly.
    dim : 0 to 1, how much of its colour a non-`sig` vertex keeps.
    parcellation : an atlas to outline over the map, in `edgecolor` / `lw`,
           under `sig`: "{hemi}.aparc.annot" (DK), "{hemi}.HCP-MMP1.annot"
           (Glasser), any annot on fsaverage or this mesh, or a label per vertex.
    Returns (fig, ax); matplotlib only, no 3-D toolkit.
    """
    if style not in ("flat", "3d"):
        raise ValueError(f"style must be 'flat' or '3d', not {style!r}")
    flat = style == "flat"
    surface = _cortex(surf, mesh)
    sulc_strength = (0.5 if flat else 0.0) if sulc is None else sulc
    data = _per_hemi(data, surface, "data")
    parcels = _parcels(parcellation, surface) if parcellation is not None else {}
    if _is_names(sig):
        if not parcels:
            raise ValueError("sig as region names needs parcellation=")
        sig = _sig_regions(sig, parcels)
    else:
        sig = {h: [m.astype(bool)] for h, m in _per_hemi(sig, surface, "sig").items()}
    sel = [p for p in _SCTX_PANELS + [("left", "oblique", 155), ("right", "oblique", 25)]
           if (view == p[1] if view else p[1] != "oblique") and hemisphere in (None, p[0])]
    if not sel:
        raise ValueError(f"no panel matches hemisphere={hemisphere!r} view={view!r}")

    cmap = cmap if isinstance(cmap, mpl.colors.Colormap) else mpl.colormaps[cmap]
    values = np.concatenate([np.ravel(a) for a in data.values()] or [[]]).astype(float)
    values = values[np.isfinite(values)]
    norm = _norm(values, vmin, vmax)
    na, bg = mpl.colors.to_rgba(na_color), mpl.colors.to_rgba(background)

    panels = []
    for hemi, side, azim in sel:
        v, f, n, sulc = surface[hemi]
        fwd, P = _camera(azim, 20 if side == "oblique" else 0)
        uv, dep = v @ P.T, v @ fwd
        front = (n @ fwd) > 0
        ff = f[front]

        # The bare surface is ggseg's grey, a shade darker down the sulci.
        face = np.tile(na, (len(ff), 1))
        if flat:
            face[sulc[ff].mean(1) > 0, :3] *= 0.8
        if hemi in data:
            val = data[hemi].astype(float)[ff].mean(1)
            show = np.isfinite(val) & (np.abs(val) >= (threshold or 0))
            face[show] = cmap(norm(val[show]))
            face[show & (sulc[ff].mean(1) > 0), :3] *= 1 - 0.2 * sulc_strength
        if dim is not None and hemi in sig:
            # Blended into the background rather than made transparent: a see-
            # through surface would show whatever is behind it.
            faded = np.any(sig[hemi], 0)[ff].sum(1) < 2
            face[faded] = dim * face[faded] + (1 - dim) * np.asarray(bg)
        light = fwd + 0.45 * P[1] - 0.25 * P[0]
        light /= np.linalg.norm(light)
        if flat:
            face[:, :3] *= (0.6 + 0.4 * np.clip(n[front] @ light, 0, 1))[:, None]
        else:
            # Smooth shading: each face lit with the mean of its corners'
            # normals (each the mean of the faces around it). Wrapped diffuse
            # (half-Lambert) from a light near the camera, so sulci soften
            # rather than go black, and a faint Blinn-Phong highlight.
            vn = np.zeros_like(v)
            np.add.at(vn, f.ravel(), np.repeat(n, 3, 0))
            fn = vn[ff].sum(1)
            fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
            soft = fwd + 0.5 * light
            soft /= np.linalg.norm(soft)
            half = (soft + fwd) / np.linalg.norm(soft + fwd)
            diffuse = ((fn @ soft + 1) / 2) ** 2
            spec = np.clip(fn @ half, 0, 1) ** 40
            face[:, :3] = np.clip(face[:, :3] * (0.55 + 0.45 * diffuse)[:, None]
                                  + 0.08 * spec[:, None], 0, 1)
        order = np.argsort(dep[ff].mean(1))                  # painter's algorithm
        uvd = np.c_[uv, dep]                                 # lines carry depth

        # The border of `sig` is its 0.5 contour: each face it crosses holds one
        # segment, between the two edges where the mask goes from in to out.
        # One contour per region, so touching regions are not merged. Lines on
        # faces hidden behind a nearer fold (pial) are dropped by _unhidden.
        seg = [np.zeros((0, 2, 3))]
        if smooth and sig.get(hemi):
            e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
            A = sparse.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]],
                                                        np.r_[e[:, 1], e[:, 0]])),
                                  shape=(len(v),) * 2).tocsr()
            A = sparse.diags(1 / np.asarray(A.sum(1)).ravel()) @ A
        for m in sig.get(hemi, []):
            if not m.any():
                continue
            m = m.astype(float)
            for _ in range(smooth):
                m = 0.5 * (m + A @ m)
            mf, inside = m[ff], m[ff] >= 0.5
            cut = inside.any(1) & ~inside.all(1)
            pts = []
            for a, b in ((0, 1), (1, 2), (2, 0)):
                t = ((0.5 - mf[:, a]) / np.where(mf[:, b] == mf[:, a], 1, mf[:, b] - mf[:, a]))
                p = uvd[ff[:, a]] + t[:, None] * (uvd[ff[:, b]] - uvd[ff[:, a]])
                pts.append(np.where((inside[:, a] != inside[:, b])[:, None], p, np.nan))
            pts = np.stack(pts, 1)[cut]                      # 2 of the 3 are set
            seg.append(np.array([q[np.isfinite(q[:, 0])] for q in pts]).reshape(-1, 2, 3))
        tri, tdep = uv[ff], dep[ff].mean(1)
        seg = _unhidden(np.concatenate(seg), tri, tdep)
        edges = (_unhidden(_borders(ff, parcels[hemi], uvd, 2 * smooth), tri, tdep)
                 if hemi in parcels else np.zeros((0, 2, 2)))
        if not flat:
            # On a folded surface a border mostly runs down the sulcal walls, so
            # tracing it on the mesh leaves only dashes. Outline what is seen
            # instead: which region each pixel shows, then each one's contour.
            masks = sig.get(hemi, [])
            if masks:
                which = np.full(len(ff), len(masks))
                for k, m in enumerate(masks):
                    which[m[ff].sum(1) >= 2] = k
                seen, lo, px = _seen(tri[order], which[order])
                seg = np.concatenate([np.zeros((0, 2, 2))] + [
                    _outline(seen, k, lo, px, 1 + 0.5 * smooth) for k in range(len(masks))])
            if hemi in parcels:
                _, lab = np.unique(parcels[hemi][ff[:, 0]], return_inverse=True)
                seen, lo, px = _seen(tri[order], lab[order])
                edges = np.concatenate([np.zeros((0, 2, 2))] + [
                    _outline(seen, k, lo, px, 1 + 0.5 * smooth) for k in np.unique(lab)])
        panels.append((uv[ff][order], face[order], seg, edges))

    off, fig, ax = _tile(sel, [t for t, *_ in panels], position, figsize, background, ax)
    ax.set(aspect=1)
    ax.axis("off")
    ax.set_title(title)
    for (tri, face, seg, edges), d in zip(panels, off):
        # Rasterised: tens of thousands of faces would make a PDF crawl. The
        # outline stays vector, so it is the sharp thing on the page.
        ax.add_collection(PolyCollection(tri + d, facecolors=face, edgecolors=face,
                                         linewidths=0.2, zorder=1, rasterized=True))
        if len(edges):
            ax.add_collection(LineCollection(edges + d, colors=edgecolor, lw=lw,
                                             capstyle="round", zorder=2))
        if len(seg):
            ax.add_collection(LineCollection(seg + d, colors=sig_color, lw=sig_lw,
                                             capstyle="round", zorder=3))
    ax.autoscale_view()
    _colorbar(fig, ax, norm, cmap, colorbar, len(values) > 0, ylabel)
    return fig, ax


def plot_dk(data=None, **kw):
    """Cortex, Desikan-Killiany."""
    return plot_brain(data, atlas="dk", **kw)


def plot_aseg(data=None, **kw):
    """Subcortical structures, FreeSurfer aseg."""
    return plot_brain(data, atlas="aseg", **kw)


def plot_tracts(data=None, **kw):
    """White matter tracts, JHU."""
    return plot_brain(data, atlas="jhu", **kw)


def plot_connectome(edges, atlas="dk", nodes=None, threshold=0.0, hemisphere=None,
                    view=None, position="dispersed", smooth=2, cmap="RdBu_r",
                    vmin=None, vmax=None, node_color="k", node_size=12,
                    lw=(0.4, 3.0), curve=0.2, na_color="0.9", background="w",
                    figsize=None, title="", ylabel="", colorbar=True, ax=None):
    """Draw a connectivity matrix as arcs between region centroids.

    edges : square pandas DataFrame indexed by region name, or a square array
            with `nodes` giving the region name of each row.
    threshold : edges with |weight| at or below this are not drawn.
    lw : (thinnest, thickest) line width, mapped from |weight|.
    Regions live in separate panels, so an edge between two views is a straight
    hop across the figure -- pass `hemisphere` or `view` to keep it in one.
    Returns (fig, ax).
    """
    import numpy as np
    w = np.asarray(getattr(edges, "values", edges), dtype=float)
    nodes = list(getattr(edges, "index", nodes) if nodes is None else nodes)
    if w.shape != (len(nodes), len(nodes)):
        raise ValueError(f"edges is {w.shape}, but there are {len(nodes)} nodes")
    nodes = _resolve(atlas, {}, nodes)[1]

    fig, ax = plot_brain(atlas=atlas, hemisphere=hemisphere, view=view,
                         position=position, smooth=smooth, na_color=na_color,
                         background=background, figsize=figsize, title=title,
                         colorbar=False, ax=ax)

    # A region can show up in two views; put its node in the bigger one.
    seen = {}
    for k, p in _lay_out(atlas, hemisphere, view, position, smooth)[0]:
        e = p.get_extents()
        if e.size.prod() > seen.get(k, (0, None))[0]:
            seen[k] = (e.size.prod(), np.array([e.x0 + e.width / 2, e.y0 + e.height / 2]))
    xy = {k: v[1] for k, v in seen.items()}

    i, j = np.triu_indices(len(nodes), k=1)
    hit = np.abs(w[i, j]) > threshold
    i, j, val = i[hit], j[hit], w[i, j][hit]
    cmap = cmap if isinstance(cmap, mpl.colors.Colormap) else mpl.colormaps[cmap]
    lim = max(abs(val).max(), 1e-12) if len(val) else 1.0
    norm = mpl.colors.Normalize(-lim if vmin is None else vmin,
                                lim if vmax is None else vmax)
    span = max(abs(val).max(), 1e-12) if len(val) else 1.0

    for a, b, v in zip(i, j, val):
        if nodes[a] not in xy or nodes[b] not in xy:
            continue
        ax.add_patch(FancyArrowPatch(xy[nodes[a]], xy[nodes[b]], arrowstyle="-",
                                     connectionstyle=f"arc3,rad={curve}",
                                     color=cmap(norm(v)), zorder=4,
                                     lw=lw[0] + (lw[1] - lw[0]) * abs(v) / span))
    if node_size:
        pts = np.array([xy[n] for n in nodes if n in xy])
        if len(pts):
            ax.scatter(*pts.T, s=node_size, color=node_color, zorder=5)
    _colorbar(fig, ax, norm, cmap, colorbar, len(val) > 0, ylabel)
    return fig, ax


def outline_meshes(plotter, meshes, color="black", lw=4, smooth=(15, 0.6)):
    """pyseg's significance outline on someone else's 3-D scene.

    Subcortical structures are separate closed meshes, so they have no shared
    boundary to trace -- what marks one out is its silhouette. Renderers that
    draw them well (yabplot, via pyvista) have no way to outline a structure, so
    this adds one to the scene they hand back:

    >>> pl = yabplot.plot_subcortical(data=counts, custom_atlas_path=d,
    ...                               display_type="object", views=views)
    >>> pyseg.outline_meshes(pl, [f"{d}/{r}.vtk" for r in significant])
    >>> pl.screenshot("fig.png")

    meshes : paths to mesh files, or pyvista meshes already loaded.
    smooth : (iterations, relaxation) to match how the renderer smoothed them --
             yabplot's default is (15, 0.6). None to leave them alone.
    Needs pyvista, which the renderer already brought in. Returns the plotter.
    """
    import pyvista as pv

    loaded = [m if hasattr(m, "points") else pv.read(str(m)) for m in meshes]
    if smooth:
        loaded = [m.smooth(n_iter=smooth[0], relaxation_factor=smooth[1])
                  for m in loaded]
    # Walk the renderers, not plotter.shape: a scene with a shared colourbar
    # reports a grid it does not really have, and row/column indexing then puts
    # every outline in the colourbar. A view holds the structure meshes; the
    # colourbar cell holds one actor.
    views = [i for i, r in enumerate(plotter.renderers) if len(r.actors) > 1]
    for i in views or range(len(plotter.renderers)):
        loc = plotter.renderers.index_to_loc(i)
        plotter.subplot(*(loc if isinstance(loc, (tuple, list, np.ndarray)) else (loc,)))
        for m in loaded:
            plotter.add_silhouette(m, color=color, line_width=lw)
    return plotter


def as_brain_df(atlas="dk"):
    """The atlas as tidy polygons, like ggseg's as.data.frame(): one row per
    vertex, columns region / hemi / side / panel / ring / x / y. Silhouette rows
    have region = None. Feed it to plotnine, or to anything else."""
    import pandas as pd
    out = []
    for p in _atlas(atlas)[0]:
        for name, path in list(p.paths.items()) + [(None, w) for w in p.wall]:
            for j, poly in enumerate(path.to_polygons()):
                out.append(pd.DataFrame({
                    "region": name, "hemi": _hemi(name) or p.hemi, "side": p.side,
                    "panel": p.name, "ring": f"{p.name}/{name}/{j}",
                    "x": poly[:, 0], "y": -poly[:, 1]}))   # ggplot y grows up
    return pd.concat(out, ignore_index=True)


def geom_brain(data=None, atlas="dk", sig=(), hemisphere=None, view=None,
               position="dispersed", edgecolor="w", lw=0.3, sig_color="k",
               sig_lw=0.9, dim=None):
    """The same plot as a plotnine object, so ggplot2's grammar does the rest:
    add your own scale_fill_*, theme_*, labs, or replace the facetting.

    >>> geom_brain(t_values, sig=fdr_hits) + scale_fill_gradient2() + labs(fill="t")
    """
    import pandas as pd
    from plotnine import (aes, coord_equal, facet_grid, facet_wrap, geom_polygon,
                          ggplot, scale_alpha_identity, theme_void)

    if isinstance(sig, dict):
        sig = [k for k, v in sig.items() if v]
    data, sig = _resolve(atlas, _as_dict(data, brain_regions(atlas)), sig)

    keep = [p.name for p in _select(_atlas(atlas)[0], hemisphere, view)]
    df = as_brain_df(atlas)
    df = df[df.panel.isin(keep)]
    if hemisphere:
        df = df[df.hemi.isin(["", hemisphere])]
    df["panel"] = pd.Categorical(df.panel, categories=keep, ordered=True)
    df["value"] = df.region.map(data)

    # The fix, as ggplot layers: outlines are a later layer, so they cannot be
    # painted over by a neighbour's fill.
    fill = aes(fill="value")
    if dim is not None:                 # fade everything that is not significant
        df["alpha"] = np.where(df.region.isin(sig), 1.0, dim)
        fill = aes(fill="value", alpha="alpha")
    p = (ggplot(df, aes("x", "y", group="ring"))
         + geom_polygon(fill, colour=edgecolor, size=lw)
         + coord_equal() + theme_void())
    if dim is not None:
        p += scale_alpha_identity()
    if len(hits := df[df.region.isin(sig)]):
        p += geom_polygon(hits, fill="none", colour=sig_color, size=sig_lw)
    return p + (facet_grid("hemi ~ side") if position == "stacked"
                else facet_wrap("~panel", nrow=1))
