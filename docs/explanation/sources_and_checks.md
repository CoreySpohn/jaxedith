---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# What `sources` is and how it is checked

{func}`jaxedith.rates` takes a record called `sources` as its first argument, and takes the
`scene` and the `quadrature` again beside it. The repetition has a reason. `sources` is a
product, the scene's spectra reduced onto a set of wavelength nodes at one time, and a
product is only valid for the objects it was built from. This page says what the record
holds, how the call checks it, and what the checks look like when they fire.

```{code-cell} ipython3
:tags: [remove-cell]
import matplotlib

matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
```

```{code-cell} ipython3
import eyepiece as ep
import hwostyle
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from example_system import build
from optixstuff.spectral import Band, Quadrature, Resolution
from skyscapes import AYOZodi, Scene
from skyscapes.disk import AYOExozodi
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import BlackbodyStar, Planet

import jaxedith

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")

system = build()
sources = system.sources
print(f"read at times {sources.times_d} days from the scene epoch")
print(f"star rows {sources.star.shape}, planet rows {sources.planets.shape}")
```

## The record holds numbers at nodes and a time

A scene's spectra are tables, and a band quantity is their integral over the band.
`scene.sources(quadrature, resolution, time_d)` reduces each table to one number per node,
chosen so that a sum of the numbers weighted by a response is the exact integral, whatever
the table's roughness and exact in the response to the degree of the quadrature. The
[band-integrals page of skyscapes](https://skyscapes.readthedocs.io/en/latest/explanation/band_integrals.html)
explains the reduction. The result is a {class}`skyscapes.scene.Sources` with the star, the
planets and the local zodi at the nodes, and with the time it was read at.

To see what a node row is, let's read the star at one node in each of twenty narrow bands
and draw the rows as a spectrum, with the example's own band marked.

```{code-cell} ipython3
edges = np.linspace(400.0, 900.0, 21)
sweep = Quadrature.build([Band(lo, hi) for lo, hi in zip(edges[:-1], edges[1:])], order=1)
sweep_sources = system.scene.sources(
    sweep, Resolution.build(sweep, *system.scene.spectral_tables()), 0.0
)
node_nm = np.asarray(sweep.nodes_nm)[:, 0]
fig, ax = plt.subplots(figsize=(4.6, 2.6), layout="constrained")
ax.plot(node_nm, np.asarray(sweep_sources.star)[:, 0, 0] * 1e-6, "o-", ms=3.5, label="star, one node per band")
ax.plot(
    [float(system.quadrature.nodes_nm[0, 0])],
    [float(sources.star[0, 0, 0]) * 1e-6],
    "o",
    color=plt.rcParams["text.color"],
    label="the example band, 525 to 575 nm",
)
ax.set_xlabel("wavelength (nm)")
ax.set_ylabel("flux density\n" r"($10^6$ photons/s/m$^2$/nm)")
ax.legend(fontsize="small")
plt.show()
```

The read time is not an argument of `rates`. The record holds it as `sources.times_d`, and
`rates` reads the one time it holds, so the disk and the sky are read at the time the record
holds. The planet's position and flux density still come from the caller and are not
checked against that time: read them at the same one, with `scene.positions(time_d)`. A
record that holds several times is refused, with a message naming the shapes:

```{code-cell} ipython3
two_times = system.scene.sources(
    system.quadrature, system.resolution, jnp.array([0.0, 10.0])
)
try:
    jaxedith.rates(
        two_times,
        system.curves,
        system.scene,
        system.selected,
        system.quadrature,
        system.east,
        system.north,
        planet=sources.planets[:, :, 0, 0],
    )
except ValueError as error:
    print(f"ValueError: {error}")
```

Read one time with a scalar `time_d`. `scene_rates` reads every time itself.

## Two ways to pass the planet

`planet=` passes the node-effective photon flux density from `Sources.planets`, and
`contrast=` passes a planet-to-star hypothesis relative to `sources.star`. Exactly one is
required.

```{code-cell} ipython3
by_flux = jaxedith.rates(
    sources,
    system.curves,
    system.scene,
    system.selected,
    system.quadrature,
    system.east,
    system.north,
    planet=sources.planets[:, :, 0, 0],
)
contrast = sources.planets[0, 0, 0, 0] / sources.star[0, 0, 0]
by_contrast = jaxedith.rates(
    sources,
    system.curves,
    system.scene,
    system.selected,
    system.quadrature,
    system.east,
    system.north,
    contrast=contrast,
)
print(f"planet by flux     {float(by_flux.planet[0, 0]):.6e}")
print(f"planet by contrast {float(by_contrast.planet[0, 0]):.6e}")
```

The two agree because the contrast here is the scene's own.

## A record remembers what it was built from

`sources` names what it was built from without holding it. It carries a short fingerprint,
a stamp, of the scene's frame, local zodi and star, and of the quadrature's layout and node
values. `rates`
compares them with the live `scene` and `quadrature` through
`skyscapes.scene.check_sources`. If a different star, frame or local zodi is passed, or a
quadrature with another layout or other node values (even with the same node count), it
raises {class}`hwoutils.provenance.StampMismatchError`. We build a scene with another star
and read the old record against it.

```{code-cell} ipython3
other_star = Scene.from_classical(
    BlackbodyStar(teff_K=4500.0, radius_m=5e8),
    Planet(jnp.ones(1), LambertianPhysicalModel(Ag=jnp.array([0.3]))),
    star_mass_Msun=1.0,
    planet_mass_Msun=3e-6,
    dist_pc=10.0,
    a_AU=1.0,
    e=0.0167,
    i_rad=jnp.deg2rad(60.0),
    W_rad=0.0,
    w_rad=0.0,
    M0_rad=0.0,
    disk=AYOExozodi(level_zodis=3.0),
    local_zodi=AYOZodi(),
)
try:
    jaxedith.rates(
        sources,
        system.curves,
        other_star,
        system.selected,
        system.quadrature,
        system.east,
        system.north,
        planet=sources.planets[:, :, 0, 0],
    )
except Exception as error:
    print(f"{type(error).__name__}: {str(error).split(' (')[0]}")
```

The message names the owner that differs, here the star: the two scenes share every other
input. The disk, the planets and the field sources are read live and are not compared, so a fit
that varies them can reuse one record.

A record whose stamps cannot be verified, one built under `jax.jit` or stored before the
stamps existed, is read with one {class}`hwoutils.provenance.UnverifiedWarning`. Under a
trace the read is silent, so call `check_sources` on the host first. For a strict run,
promote the warning to an error with
`warnings.simplefilter("error", hwoutils.provenance.UnverifiedWarning)`.

## What you can do now

- Read the scene once, pass the same quadrature and scene back, and trust that a mismatched
  pair raises.
- Give the planet to `rates` by flux density or by contrast and know when they agree.
- Read at the time the record holds, and read the planet's position at the same time.
