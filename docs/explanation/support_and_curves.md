---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Where the curves can be read

Performance curves are tabulated against one radial separation, on a finite array, for one telescope
and one star. A planet outside what was measured has no trustworthy rate, and a calculator that
extrapolates would invent a number. This page says what jaxedith reads, what it refuses, and
how each refusal shows up in the result.

```{code-cell} ipython3
:tags: [remove-cell]
import warnings

import matplotlib

warnings.filterwarnings("ignore", message="IProgress")
matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
```

## One radial cut

A record is one radial profile of the coronagraph's response, tabulated against the separation $s$
in $\lambda/D$. Azimuthal structure is not carried. The curves of a rotationally symmetric design
hold at every position angle. For a two-dimensional product, `coro.curves(rule)` averages the leakage over
position angle by default (the `aperture_ring_mean` leakage rule), and a single cut along the $+x$ axis of the
coronagraph frame comes only from asking for `leakage_rule="aperture_mean"`, which is also the default for a
one-dimensional product. The [yippy how-to](../how-to/use_yippy_curves.md) says how the two kinds of product
differ.

The aperture is fixed in angle within a band. The curves are read at the band-centre
$\lambda/D$ for every node, so a quadrature built for jaxedith uses `field_lod=0`, also when
the selected view is passed as a model that reads a field of view: a field radius would add
nodes and change nothing.

## The support interval

The curves can be read where the aperture lies inside what was measured. The support is the
overlap of three ranges in $\lambda/D$:

- the span of the curve's samples;
- the separations where the whole aperture fits inside `data_extent_lod`, which is
  `data_extent_lod` minus the aperture radius;
- for a scene with a disk or a local zodi, the span of the band's sky-transmission profile.

A nonempty interval includes its endpoints, with a small allowance for floating-point
roundoff at each endpoint, so a planet that sits exactly on an endpoint is read in both
single and double precision.

Let's see the edge for the example system. We read the four terms at positions on a line
from the star out to beyond the measured array, with the planet's flux density fixed.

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
lod_arcsec = system.frame.lod_to_arcsec(550.0)
planet = system.sources.planets[:, :, 0, 0]


def read(north_arcsec):
    return jaxedith.rates(
        system.sources,
        system.curves,
        system.scene,
        system.selected,
        system.quadrature,
        0.0 * north_arcsec,
        north_arcsec,
        planet=planet,
    )


separation_lod = jnp.linspace(0.5, 17.0, 120)
rates = jax.jit(jax.vmap(read))(separation_lod * lod_arcsec)
supported = np.asarray(rates.supported[:, 0])
edge = float(system.curves.data_extent_lod - system.curves.rule.radius_lod)
print(f"data extent {float(system.curves.data_extent_lod):.1f} lambda/D, "
      f"aperture radius {float(system.curves.rule.radius_lod):.1f} lambda/D, "
      f"edge of support {edge:.1f} lambda/D")
print(f"last supported separation on the grid: {float(separation_lod[supported].max()):.2f}")
```

The curves' own samples reach 20 $\lambda/D$, but the array they were measured on reaches only
as far as `data_extent_lod`, so the edge is set by the second range. Now the four terms
across it.

```{code-cell} ipython3
width_nm = float(system.quadrature.weights()[0, 0])
names = ["planet", "star leakage", "local zodi", "exozodi"]
fields = ["planet", "star_leakage", "local_zodi", "exozodi"]
styles = ep.style.SourceStyles(names)
fig, ax = plt.subplots(figsize=(5.4, 3.2), layout="constrained")
ax.axvspan(edge, 17.0, color=ep.style.neutral(0.15), alpha=0.5, lw=0)
for name, field in zip(names, fields):
    values = np.asarray(getattr(rates, field)[:, 0, 0]) * width_nm
    ax.plot(
        np.asarray(separation_lod)[supported],
        values[supported],
        color=styles[name]["color"],
        label=name,
    )
ax.set_yscale("log")
ax.set_xlim(0.5, 17.0)
ax.set_xlabel(r"separation ($\lambda/D$)")
ax.set_ylabel("count rate (photons/s)")
ax.text(edge + 0.2, ax.get_ylim()[0] * 3.0, "no read", color=ep.style.neutral(0.4))
ax.legend(frameon=False, loc="upper center", ncols=2)
plt.show()
```

Inside the support the curves are read as they were measured. The shaded region is outside
it, and there the function does not read at all.

## What an unsupported read returns

Outside the support every rate and the pixel count are zero, `Rates.supported` is False, and
the exposure time and the signal-to-noise ratio built on the record are NaN rather than
zero or infinity. A NaN cannot be mistaken for a short exposure.

```{code-cell} ipython3
outside = read(jnp.array(16.0 * lod_arcsec))
pp = ox.PostProcessing(1 / 30, 0.0, background_variance_factor=2.0)
result = ox.exposure_time(outside, system.detector, 7.0, frame_time_s=3.0, post_processing=pp)
print(f"supported: {bool(outside.supported[0])}")
print(f"planet rate {float(outside.planet[0, 0]):.1f}, n_pix {float(outside.n_pix[0]):.1f}")
print(f"exposure time {float(result.time_s[0])}, valid {bool(result.valid[0])}")
```

## The star's size and the leakage rule

Two more facts about the curves decide the leakage.

The star has an angular diameter, and a coronagraph leaks more light from a bigger star. The
leakage density is read at the star's angular diameter in $\lambda/D$ at the observing band
centre, so the star's size sets the leakage. A record tabulated at several diameters
interpolates between them, and the accuracy there is limited by the spacing of that table,
which optixstuff's architecture page describes. A star beyond the last diameter raises, which
aborts a jitted call, so check the diameter on the host first. A record of one profile of
unknown diameter is read for any star without a check.

The leakage rule chosen when the curves are requested sets whether the density is the
aperture mean along $+x$ (`aperture_mean`) or the mean over the azimuthal ring
(`aperture_ring_mean`, the default for a two-dimensional product). They differ for a design that is
not symmetric.

The curves must be measured for the telescope's diameter and the star's angular diameter.
The telescope's diameter is checked against the frame of `selected.pupil`, and the star's
against the table of diameters when the record has one.

## What you can do now

- Say which three ranges bound the support and compute the edge for a given record.
- Recognize an unsupported read by its `supported` flag and its NaN time.
- Choose a leakage rule and a stellar diameter for a record with the consequences in mind.

The [sources and checks page](sources_and_checks.md) covers the other check of a read: that
the scene's sources match the objects they are used with.
