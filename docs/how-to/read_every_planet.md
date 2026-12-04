---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Read every planet of a scene at every time

{func}`jaxedith.rates` answers for one planet at one time. A scene with several planets,
or a planet watched through an orbit, needs the same answer many times.
{func}`jaxedith.scene_rates` is a `jax.vmap` of `rates` over the planets and the times, and
it reads `scene.sources` once outside the map. This page uses it to follow two planets
through a year and reads an exposure time for each planet and time.

```{code-cell} ipython3
:tags: [remove-cell]
import warnings

import matplotlib

warnings.filterwarnings("ignore", message="IProgress")
matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
```

The scene has the Earth-like planet of the tutorials and a second planet, 1.5 times the
Earth's radius at 1.6 AU on an eccentric orbit. Both planets belong to one
{class}`skyscapes.scene.Planet` module, so each parameter is an array with one entry per
planet. The instrument and the curves are the tutorial's, rebuilt by `docs/example_system.py`.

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
from skyscapes import AYOZodi, Scene
from skyscapes.disk import AYOExozodi
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import BlackbodyStar, Planet

import jaxedith

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")

system = build()
scene = Scene.from_classical(
    BlackbodyStar(teff_K=5772.0, radius_m=6.957e8),
    Planet(jnp.array([1.0, 1.5]), LambertianPhysicalModel(Ag=jnp.array([0.3, 0.3]))),
    star_mass_Msun=1.0,
    planet_mass_Msun=jnp.array([3e-6, 1e-5]),
    dist_pc=10.0,
    a_AU=jnp.array([1.0, 1.6]),
    e=jnp.array([0.0167, 0.05]),
    i_rad=jnp.deg2rad(60.0),
    W_rad=0.0,
    w_rad=jnp.array([0.0, 1.0]),
    M0_rad=jnp.array([0.0, 2.0]),
    disk=AYOExozodi(level_zodis=3.0),
    local_zodi=AYOZodi(),
)
print(scene)
```

## Read the scene once

`scene_rates` takes the curves, the scene, the selected instrument, the quadrature, the
times in days and a {class}`optixstuff.Resolution` for the scene's spectral tables. It
takes the positions from the scene, so there are no coordinates to pass.

```{code-cell} ipython3
time_d = jnp.linspace(0.0, 360.0, 25)
resolution = Resolution.build(system.quadrature, *scene.spectral_tables())
record = jaxedith.scene_rates(
    system.curves,
    scene,
    system.selected,
    system.quadrature,
    time_d,
    resolution=resolution,
)
print(f"planet field (W, Q, K, T): {record.planet.shape}")
print(f"n_pix (W, K, T):           {record.n_pix.shape}")
print(f"supported (W, K, T):       {record.supported.shape}")
```

The layout is `(W, Q, K, T)` for bands, nodes, planets and times, with `n_pix` and the
support mask `(W, K, T)`. It is the layout that
[coronagraphoto.scene_aperture_rates](https://coronagraphoto.readthedocs.io/en/latest/explanation/exposure_time.html)
returns for the image path, so the two reads swap. A planet whose `scene.valid` entry is
False reads zero, and its exposure time is then invalid.

## Reduce all of it with one call

The record goes to {func}`optixstuff.exposure_time` unchanged and returns one time per band,
planet and time. The frame time is one number, or one per band, shared by every planet and
time, so we state it. We use 4.3 s, about what the tutorial's photon-counting rule gave for
the Earth-like planet; the [frame-time how-to](set_the_frame_time.md) covers the choice.

```{code-cell} ipython3
pp = ox.PostProcessing(1 / 30, 0.0, background_variance_factor=2.0)
frame_time_s = 4.3
result = ox.exposure_time(
    record, system.detector, 7.0, frame_time_s=frame_time_s, post_processing=pp
)
hours = np.asarray(result.time_s[0]) / 3600.0  # (K, T)
reachable = np.asarray(result.valid[0])
print(f"time shape (W, K, T): {result.time_s.shape}")
for k in range(2):
    ok = hours[k][reachable[k]]
    print(
        f"planet {k}: reachable at {reachable[k].sum()} of {len(time_d)} times, "
        f"from {ok.min():.2f} to {ok.max():.1f} hours"
    )
```

## The best time to look

Where the planet is, and how much of it is lit, changes through the year, so the time to
reach S/N 7 changes with it. We draw the separation and the exposure time on separate axes
that share the time axis.

```{code-cell} ipython3
east, north = scene.positions(time_d)
separation_lod = np.asarray(jnp.hypot(east, north)) / system.frame.lod_to_arcsec(550.0)
names = ["Earth-like", "second planet"]
styles = ep.style.SourceStyles(names)
fig, (top, bottom) = plt.subplots(
    2, 1, figsize=(6.0, 4.6), sharex=True, layout="constrained"
)
for k, name in enumerate(names):
    style = styles[name]
    top.plot(time_d, separation_lod[k], color=style["color"], label=name)
    bottom.plot(time_d, hours[k], color=style["color"], marker=style["marker"], ms=3.5)
    miss = ~reachable[k]
    # offset the markers of the two planets so that both can be counted
    bottom.plot(time_d[miss], np.full(miss.sum(), 1e3 * 1.6**k), "x", color=style["color"])
bottom.plot([], [], "x", color=ep.style.neutral(0.4), label="not reachable")
top.set_ylabel(r"separation ($\lambda/D$)")
top.legend(frameon=False, ncols=2, loc="upper center")
bottom.set_yscale("log")
bottom.set_ylim(0.3, 4e3)
bottom.legend(frameon=False, loc="upper left")
bottom.set_ylabel("time to S/N 7 (hours)")
bottom.set_xlabel("time from the scene epoch (days)")
plt.show()
```

The Earth-like planet comes closest to its star twice, near days 90 and 270, at its two
conjunctions. The scene's contrast says what the planet looks like at each.

```{code-cell} ipython3
contrast = np.asarray(scene.contrasts(550.0, time_d))[0]  # Earth-like planet
for day in (90.0, 270.0):
    i = int(np.argmin(np.abs(np.asarray(time_d) - day)))
    print(
        f"day {day:.0f}: separation {separation_lod[0, i]:.2f} lambda/D, "
        f"contrast {contrast[i]:.2e}, time {hours[0, i]:.2f} h, reachable {reachable[0, i]}"
    )
```

At the first conjunction the planet is behind its star and fully lit, and its contrast is
the highest of the year, yet the exposure there is not the shortest: the planet is close
enough to the star that the throughput of the curves has dropped and the exozodi, which
brightens toward the star, is stronger.

At the second conjunction the planet is in front of its star as a thin
crescent and its contrast is about a sixtieth of its value at the first. Its S/N ceiling, the limit
set by the speckle residual, falls below 7, and no exposure reaches the target. The shortest
exposures are in between, where the separation is wide enough for the throughput to recover
and the phase is still good.

The second planet is unreachable for about 150 days for the same reason. The curves
have a flat raw contrast of $10^{-10}$, so the ceiling is $30$ times the planet's contrast
divided by $10^{-10}$, and a planet fainter than $2.3\times10^{-11}$ cannot reach S/N 7 at
any length. That planet passes through its crescent phase between days 135 and 285, and its
contrast, which is below that threshold throughout, falls to $7\times10^{-12}$ at the faintest.

## What to do next

- Pick the planet and time with the shortest exposure from `result.time_s`, or the
  fraction of times that are reachable.
- Map a hypothesis over separation or contrast: [sweep with vmap](sweep_with_vmap.md).
- A scene with a batch of systems is not read by `scene_rates`; map the function over them.
