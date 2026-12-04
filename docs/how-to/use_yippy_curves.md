---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Use curves measured for a real coronagraph

The tutorials use made-up analytic curves so that every number can be traced, and their
times are not predictions. A real calculation
uses curves measured from a coronagraph design, and
[yippy](https://yippy.readthedocs.io/en/latest/) makes them. A yippy `Coronagraph` selects an
{class}`optixstuff.PerformanceCurves` record for an aperture rule, and that record goes to
{func}`jaxedith.rates` as `curves`.

The example uses the public EAC1 design, an actively corrected vortex coronagraph for a
7.2 m telescope, which yippy downloads on first use. The tutorials borrow that design's
telescope pupil and nothing else of it, so their numbers and the numbers from the real
curves differ.

```{code-cell} ipython3
:tags: [remove-cell]
import logging

import matplotlib

matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
logging.getLogger("yippy").setLevel(logging.ERROR)
```

```{code-cell} ipython3
import hwostyle
import matplotlib.pyplot as plt
import numpy as np
from optixstuff.apertures import Circular
from yippy import fetch_yip, open_yip

hwostyle.use("light")

rule = Circular(0.7)  # aperture radius in lambda/D
coronagraph = open_yip(fetch_yip("eac1_aavc_2d")).prepare(rules=(rule,))
curves = coronagraph.curves(rule)
```

`curves` is the record the tutorial built by hand: the throughput, the core area, the
leakage density and the sky transmission against separation in $\lambda/D$. Everything else
in the call is as in the tutorial. The hardware comes from your own
{class}`optixstuff.Observatory`, built with the same telescope pupil the curves were
measured for.

Let's draw two of them for a point-like star, next to the made-up curves of the tutorials.

```{code-cell} ipython3
from example_system import build

toy = build().curves
fig, (left, right) = plt.subplots(1, 2, figsize=(7.0, 2.6), layout="constrained")
for curve, label in ((toy, "tutorial curves"), (curves, "EAC1 design")):
    separation = np.asarray(curve.separation_lod)
    density = np.asarray(curve.leakage_density_lod2)
    density = density if density.ndim == 1 else density[0]  # first stellar diameter, a point
    left.plot(separation, np.asarray(curve.throughput), label=label)
    right.plot(separation, density, label=label)
left.set_ylabel(r"throughput $\tau$")
right.set_ylabel(r"leakage density $\rho$ (per $(\lambda/D)^2$)")
right.set_yscale("log")
right.set_ylim(1e-13, 1e-10)
for ax in (left, right):
    ax.set_xlabel(r"separation ($\lambda/D$)")
    ax.set_xlim(0, 20)
left.legend()
plt.show()
```

## What has to match

- The curves are measured for one telescope diameter and one stellar angular diameter, and
  {func}`jaxedith.rates` checks both: a telescope with another diameter, or a star beyond the
  tabulated diameters, raises.
- Build the quadrature with `field_lod=0`. The curves are read at the band-centre
  $\lambda/D$ for every node, so a wider field would add nodes and change nothing.
- The aperture rule of the curves is the aperture the exposure time is for. Change the rule
  and you change the planet's throughput and the noise together.

## Two kinds of product

A one-dimensional product is rotationally symmetric, so its curves hold at every position
angle. A two-dimensional product is not, and its curves are the leakage averaged over
position angle by default (the `aperture_ring_mean` rule; `leakage_rule="aperture_mean"` asks for the +x cut instead), not the leakage at a planet's own angle. For that, read the
images: [coronagraphoto](https://coronagraphoto.readthedocs.io/en/latest/) renders the
leakage at the planet's position and sums it in the same aperture. The two routes meet at
the same {class}`optixstuff.Rates` record, and optixstuff's page on
[how an exposure time is computed](https://optixstuff.readthedocs.io/en/latest/explanation/exposure_time.html)
shows how they join.

The analytic calculation needs a complete [observatory, scene and sources](../tutorials/count_rates.md)
beside the curves, and the [support page](../explanation/support_and_curves.md) says where the
curves can be read.
