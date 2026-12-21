<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo_dark.png">
    <img src="docs/logo.png" width="260" alt="pyseg">
  </picture>
</p>

<p align="center">
  <em>ggseg-style brain plots for Python, significance outlines on top.</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.9%2B-blue" alt="python">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="license">
  <img src="https://img.shields.io/badge/atlases-23-orange" alt="atlases">
  <img src="https://img.shields.io/badge/backend-matplotlib%20%7C%20plotnine-lightgrey" alt="backend">
</p>

## Install

```sh
pip install -e .              # add [ggplot] for the plotnine layer
```

## Quick start

```python
import numpy as np
import pyseg

t = {"superiorparietal_left": 3.1, "insula_left": 2.8, "precuneus_left": 1.2}   # region -> value
hits = ["superiorparietal_left", "insula_left"]                                 # outlined on top

fig, ax = pyseg.plot_brain(t, sig=hits)                          # cortex, any of 23 atlases
fig, ax = pyseg.plot_aseg({"hippocampus_left": 2.5}, sig=["hippocampus_left"])
fig, ax = pyseg.plot_subcortical({"hippocampus_left": 2.5}, sig=["hippocampus_left"], cortex=True)
fig, ax = pyseg.plot_tracts({"Corticospinal tract L": 3.0}, sig=["Corticospinal tract L"])
fig, ax = pyseg.plot_surface(np.random.randn(2 * 40962), style="3d")   # one value per fsaverage6 vertex

fig.savefig("fig.pdf")
```

![overview](examples/overview.png)

The guide covers the rest: [`docs/guide.md`](docs/guide.md).

## Credits

Atlas geometry from [ggseg](https://github.com/ggseg/ggseg) (MIT) and
[python-ggseg](https://github.com/ggseg/python-ggseg). Repository layout
inspired by [yabplot](https://github.com/teanijarv/yabplot).
