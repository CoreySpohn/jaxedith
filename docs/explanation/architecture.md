---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# How the calculation is laid out

An exposure-time calculation has three jobs: say what light arrives in the planet's patch
of detector, say how noisy that light is, and solve for the time. jaxedith does only the
first, and hands the rest to optixstuff. This page follows the data through the stages
with the shapes of the example system, and says which library owns each stage.

```{code-cell} ipython3
:tags: [remove-cell]
import matplotlib

matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
```

## The path in one picture

```{mermaid}
flowchart TB
    scene["skyscapes.Scene<br/>star, planets, disk, local zodi"] --> sources["scene.sources<br/>node rows at one time"]
    curves["optixstuff.PerformanceCurves<br/>measured by yippy"] --> rates
    selected["selected instrument<br/>area, throughput, detector"] --> rates
    sources --> rates["jaxedith.rates<br/>one planet"]
    scene --> rates
    scene --> sceneRates["jaxedith.scene_rates<br/>every planet and time"]
    rates --> record["optixstuff.Rates<br/>photons/s/nm, n_pix, variance"]
    sceneRates --> record
    record --> detector["detector.electrons<br/>QE and survival, once"]
    detector --> calc["optixstuff.snr and exposure_time<br/>with PostProcessing"]
```

Reading the picture from the top, the scene supplies what is on the sky, the curves supply
what the coronagraph does to it, and the selected instrument supplies the collecting power
and the detector. `jaxedith.rates` multiplies them into a record of count rates. Everything
below the record belongs to optixstuff, and is the same whether the record came from
jaxedith or from the images of
[coronagraphoto](https://coronagraphoto.readthedocs.io/en/latest/explanation/exposure_time.html).

## One planet, with the shapes of the example

The shapes tell the story. The scene's read has an axis for bands $W$, nodes $Q$ and times
$T$. The rates record keeps $W$ and $Q$ for one planet, and gains planet and time axes
when `scene_rates` maps it over them.

```{code-cell} ipython3
import eyepiece as ep
import hwostyle
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optixstuff as ox
from example_system import build
from optixstuff.spectral import Resolution

import jaxedith

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")

system = build()
sources = system.sources
print(f"star rows        (W, Q, T):    {sources.star.shape}")
print(f"planet rows      (W, Q, K, T): {sources.planets.shape}")
rates = jaxedith.rates(
    sources,
    system.curves,
    system.scene,
    system.selected,
    system.quadrature,
    system.east,
    system.north,
    planet=sources.planets[:, :, 0, 0],
)
print(f"rates.planet     (W, Q):       {rates.planet.shape}")
print(f"rates.n_pix      (W,):         {rates.n_pix.shape}")
```

Here $W = 1$ band, $Q = 1$ node, $K = 1$ planet and $T = 1$ time. `rates` is a scalar read
of one planet: the star, the local zodi and the disk's host star are the node rows of
`sources`, and the planet's own row goes in as `planet=`. Every field is a number per
node in photons per second per nanometre, with the band's pixel count in `n_pix` and a
second record, `variance`, built from the squared weights of the aperture.

The one-call functions {func}`jaxedith.planet_exposure_time` and {func}`jaxedith.planet_snr`
are `rates` followed by the optixstuff function on `selected.detector`, with no arithmetic
of their own. They take a contrast hypothesis, where `rates` also accepts the planet's flux
density.

## Every planet and time at once

{func}`jaxedith.scene_rates` is a `jax.vmap` of `rates` over the planets and the times. It
reads `scene.sources` once, outside the map, and passes the planet rows as `planet=`.

```{code-cell} ipython3
time_d = jnp.array([0.0, 30.0, 60.0])
record = jaxedith.scene_rates(
    system.curves,
    system.scene,
    system.selected,
    system.quadrature,
    time_d,
    resolution=system.resolution,
)
print(f"record.planet  (W, Q, K, T): {record.planet.shape}")
print(f"record.n_pix   (W, K, T):    {record.n_pix.shape}")
```

Each field of the record is a curve over the time axis. Look at how the exozodi and the planet climb
with time while the star leakage and the local zodi stay nearly flat.

```{code-cell} ipython3
width_nm = float(system.quadrature.weights()[0, 0])
styles = ep.style.SourceStyles(["planet", "star leakage", "local zodi", "exozodi"])
fig, ax = plt.subplots(figsize=(4.6, 2.8), layout="constrained")
for name, key in (
    ("planet", "planet"),
    ("star leakage", "star_leakage"),
    ("local zodi", "local_zodi"),
    ("exozodi", "exozodi"),
):
    values = np.asarray(getattr(record, key))[0, 0, 0, :] * width_nm
    style = styles[name]
    ax.plot(np.asarray(time_d), values, color=style["color"], marker=style["marker"], ms=4, label=name)
ax.set_xlabel("time (days from the scene epoch)")
ax.set_ylabel("rate in the aperture (photons/s)")
ax.legend(fontsize="small")
plt.show()
```

This is the layout of `coronagraphoto.scene_aperture_rates`, so the analytic and the image
reads swap in the same downstream code. A planet whose `scene.valid` entry is False reads
zero, so its exposure time is invalid. A scene with a batch of systems is not read; map the
function over them. The [how-to](../how-to/read_every_planet.md) draws the result.

## What each library owns

The division follows the physics, so each question has one home.

- **skyscapes** owns the scene: the star and planet models, the disk, the local zodi and the
  spectra, and the exact integral of a table over a band.
- **yippy** measures the performance curves from a coronagraph design, and
  **optixstuff** holds the record type, the instrument and detector models, and the
  reduction.
- **jaxedith** owns the arithmetic between them: a collecting area, a throughput, a source
  and an aperture, per node.
- A survey simulator, such as EXOSIMS, owns the overheads of slewing and settling and the spacecraft roll between observations, which an exposure time does not include.

The reduction is the same one the image path uses, described in optixstuff's page on
[how an exposure time is computed](https://optixstuff.readthedocs.io/en/latest/explanation/exposure_time.html).
The scalar cross-code references live only in the source checkout's `tests/reference/`; they
do not supply any calculator rates, and the
[comparison references page](comparison_references.md) says what they are for.

## Where to go next

- Each term of the record, with its units: [the terms](conventions.md).
- Where the curves can be read: [support and curves](support_and_curves.md).
- How the scene's read is checked against the objects it is used with:
  [sources and checks](sources_and_checks.md).
