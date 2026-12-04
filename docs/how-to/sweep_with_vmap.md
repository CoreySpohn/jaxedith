---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Sweep an exposure time over separation or contrast

An exposure time is a function of where the planet is and how bright it is, and the
interesting questions are about the shape of that function: how far from the star can the
planet be seen, and how faint can it be. {func}`jaxedith.rates` is a pure function of its
position and flux arguments, so `jax.vmap` maps it over a grid and `jax.jit` compiles the
result. This page draws both sweeps for the system of the tutorials.

```{code-cell} ipython3
:tags: [remove-cell]
import warnings

import matplotlib

warnings.filterwarnings("ignore", message="IProgress")
matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
```

```{code-cell} ipython3
import eyepiece as ep
import hwostyle
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optixstuff as ox
from example_system import build

import jaxedith

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")

system = build()
pp = ox.PostProcessing(1 / 30, 0.0, background_variance_factor=2.0)
star_flux = system.sources.star[0, 0, 0]
planet_contrast = float(system.sources.planets[0, 0, 0, 0] / star_flux)
lod_arcsec = system.frame.lod_to_arcsec(550.0)
print(f"the planet's contrast at the read time: {planet_contrast:.3e}")
```

## Write the calculation for one position and one contrast

A function that takes the two quantities we vary, and returns the time, is all `vmap`
needs. The rates read the planet by `contrast=`, a hypothesis for the planet-to-star flux
ratio, and the frame time follows the photon-counting rule of
{func}`jaxedith.photon_counting_frame_time` at each point.

```{code-cell} ipython3
def exposure_hours(north_arcsec, contrast):
    rates = jaxedith.rates(
        system.sources,
        system.curves,
        system.scene,
        system.selected,
        system.quadrature,
        0.0 * north_arcsec,  # east offset
        north_arcsec,
        contrast=contrast,
    )
    frame_time_s = jaxedith.photon_counting_frame_time(rates, system.detector)
    result = ox.exposure_time(
        rates, system.detector, 7.0, frame_time_s=frame_time_s, post_processing=pp
    )
    return result.time_s[0] / 3600.0


print(f"at 0.0983 arcsec: {float(exposure_hours(jnp.array(0.0983), planet_contrast)):.2f} hours")
```

The one-position answer is the tutorial's. Only the planet's
position changes here: the star, the zodi and the sources of the scene are read once, at
the time of `system.sources`, and the disk is read at each position.

## Map it over separation

The planet's flux density is fixed by the contrast hypothesis, so this sweep asks how
long an Earth-like planet of this brightness would take if it were at each separation.

```{code-cell} ipython3
north = jnp.linspace(0.01, 0.4, 80)
over_separation = jax.jit(jax.vmap(lambda n: exposure_hours(n, planet_contrast)))
hours = np.asarray(over_separation(north))
separation_lod = np.asarray(north) / lod_arcsec
reachable = np.isfinite(hours)
print(f"finite out to {separation_lod[reachable].max():.1f} lambda/D")
print(f"data extent {float(system.curves.data_extent_lod):.1f} lambda/D, "
      f"aperture radius {float(system.curves.rule.radius_lod):.1f} lambda/D")
```

The curves support a read only where the whole aperture lies inside the measured array.
That is the data extent minus the aperture radius, and past it the answer is NaN
rather than an extrapolation. The
[support page](../explanation/support_and_curves.md) describes the rule.

## Map it over contrast

The other sweep fixes the position at the tutorial's 6.2 $\lambda/D$ and varies the planet's
contrast, from a dim planet to a bright one.

```{code-cell} ipython3
contrasts = jnp.logspace(-11.5, -9.0, 60)
over_contrast = jax.jit(jax.vmap(lambda c: exposure_hours(jnp.array(0.0983), c)))
hours_c = np.asarray(over_contrast(contrasts))
reachable_c = np.isfinite(hours_c)
faintest = float(contrasts[reachable_c].min())
print(f"faintest reachable contrast {faintest:.2e}")
```

```{code-cell} ipython3
fig, (left, right) = plt.subplots(1, 2, figsize=(7.0, 3.0), layout="constrained")
color = ep.style.SourceStyles(["planet"])["planet"]["color"]
left.plot(separation_lod, hours, color=color)
edge = float(system.curves.data_extent_lod - system.curves.rule.radius_lod)
grey = ep.style.neutral(0.4)
left.axvline(edge, color=grey, lw=1.0)
left.text(edge - 0.3, 3e2, "edge of the\nsupported array", ha="right", color=grey)
left.axvline(float(system.curves.iwa_lod), color=grey, lw=1.0, ls=":")
left.text(float(system.curves.iwa_lod) + 0.3, 3e2, "recorded\nIWA", color=grey)
left.set_xlim(0, 17)
left.set_xlabel(r"separation ($\lambda/D$)")
left.set_ylabel("time to S/N 7 (hours)")
left.set_yscale("log")
left.set_ylim(top=1e3)
right.plot(np.asarray(contrasts), hours_c, color=color)
right.axvline(faintest, color=grey, lw=1.0)
right.text(faintest * 1.15, 3e2, "faintest\nreachable", color=grey)
right.set_xscale("log")
ticks = [5e-12, 1e-11, 2e-11, 5e-11, 1e-10, 3e-10, 1e-9]
right.set_xlim(3e-12, 1.3e-9)
right.set_xticks(ticks, [f"{t:.0e}".replace("e-0", "e-") for t in ticks], fontsize=7)
right.minorticks_off()
right.set_yscale("log")
right.set_xlabel("planet-to-star contrast")
right.set_ylabel("time to S/N 7 (hours)")
plt.show()
```

In the left panel the time falls steeply as the planet moves out and the throughput
rises, then flattens as the throughput saturates and the backgrounds stop changing. The
solid line marks the edge of the supported array, beyond which the time is NaN. The dotted
line is the inner working angle recorded in the curves. It is a label and has no effect:
the curves return a finite time inside it, because the toy throughput is small there but
not zero. The inner working angle is the separation where the throughput reaches half its maximum, so a
real design's throughput keeps falling inside it, and the time there grows steeply for that reason. In the right panel the time falls steeply
as the planet brightens, and it grows without bound toward the line: below that contrast the
planet's S/N ceiling falls below 7, and no exposure reaches the target. Fainter planets are
not hard to see with this subtraction, they are impossible to see.

## What to do next

- Pass `planet=` with a photon flux density in place of `contrast=` to sweep the planet's
  brightness directly.
- Read the real scene at each time instead of a hypothesis: [every planet at every time](read_every_planet.md).
- Change the assumption of the subtraction that sets the ceiling: [post-processing](set_post_processing.md).
