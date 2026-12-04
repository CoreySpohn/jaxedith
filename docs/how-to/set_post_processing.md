---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Choose the post-processing assumptions

The count rates say what arrives. How long the planet takes to stand out depends on
what happens to the image afterwards: whether a reference image is subtracted, and how
much of the starlight survives the subtraction. These choices are one
{class}`optixstuff.PostProcessing` record, and they move an exposure time more than most
hardware choices. This page sets the record for each community convention and shows what
each does to the system of the tutorials.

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
import matplotlib.pyplot as plt
import numpy as np
import optixstuff as ox
from example_system import build

import jaxedith

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")

system = build()
rates = jaxedith.rates(
    system.sources,
    system.curves,
    system.scene,
    system.selected,
    system.quadrature,
    system.east,
    system.north,
    planet=system.sources.planets[:, :, 0, 0],
)
frame_time_s = float(jaxedith.photon_counting_frame_time(rates, system.detector)[0])


def hours(post_processing):
    result = ox.exposure_time(
        rates,
        system.detector,
        7.0,
        frame_time_s=frame_time_s,
        post_processing=post_processing,
    )
    return float(result.time_s[0]) / 3600.0
```

## The three numbers

`PostProcessing(speckle_residual_fraction, exozodi_residual_fraction,
background_variance_factor)` takes, in order,

- the fraction of the star's leaked light that remains after subtraction, between 0 and 1;
- the fraction of the exozodi that remains after subtraction, between 0 and 1;
- the factor $m \ge 1$ that multiplies the variance of every source except the planet's
  own shot noise.

The third has no default and is keyword-only, because no subtraction at all is a different
assumption from a perfect subtraction. The [exposure-time tutorial](../tutorials/exposure_time.md) writes the general
signal-to-noise equation once, and these are the numbers $f_s$, $f_e$ and $m$ in it. The
[explanation page](../explanation/post_processing.md) says which code uses which values.

## AYO and pyEDITH

Altruistic Yield Optimization (AYO) and pyEDITH, the exposure-time calculator of the
Habitable Worlds Observatory, both subtract a reference image and so double the background variance, $m = 2$. The
speckle fraction is the inverse of the post-processing factor, `ppf`, the factor by which the subtraction reduces the starlight, and the exozodi
fraction is the inverse of its own factor, `ez_ppf`. With a `ppf` of 30 and a perfect
exozodi subtraction:

```{code-cell} ipython3
ayo = ox.PostProcessing(1 / 30, 0.0, background_variance_factor=2.0)
print(f"AYO and pyEDITH style: {hours(ayo):.2f} hours")
```

## EXOSIMS characterization

The EXOSIMS survey simulator's characterization mode subtracts nothing, so $m = 1$, and its speckle fraction is the
product of its `ppFact` and a stability factor. Keeping the same 1/30 for the comparison:

```{code-cell} ipython3
exosims = ox.PostProcessing(1 / 30, 0.0, background_variance_factor=1.0)
print(f"EXOSIMS characterization style: {hours(exosims):.2f} hours")
print(f"ratio to AYO: {hours(exosims) / hours(ayo):.2f}")
```

The time falls by less than the factor of two in the variance, because the planet's own shot
noise is counted once in both conventions and is a larger share of the variance at
$m = 1$, so it does not halve. The EXOSIMS detection mode leaves the planet's shot noise out of the variance, and
no setting of this record reproduces it.

## How much the speckle subtraction is worth

The speckle fraction sets the ceiling the signal-to-noise ratio cannot pass. A table of
fractions, from a poor subtraction to a good one, shows the time and the ceiling together.

```{code-cell} ipython3
ppf = np.array([1.0, 2.0, 3.0, 5.0, 10.0, 30.0, 100.0])
times = []
for factor in ppf:
    times.append(hours(ox.PostProcessing(1 / factor, 0.0, background_variance_factor=2.0)))
width_nm = float(system.quadrature.weights()[0, 0])
leak_e = 0.9 * float(rates.star_leakage[0, 0]) * width_nm
planet_e = 0.9 * float(rates.planet[0, 0]) * width_nm
for factor, t in zip(ppf, times):
    ceiling = planet_e / (leak_e / factor)
    print(f"ppf {factor:5.0f}: ceiling {ceiling:6.1f}, time {t:8.2f} h")
```

The ceiling is the planet's rate divided by the surviving leakage rate, so it grows in
proportion to `ppf`. The time is unreachable, NaN, for a ceiling at or below the target of
7.

The smallest factor that can reach S/N 7 is where the ceiling equals the target,
$\mathrm{ppf} = 7\,l / p$. The curve below is the same calculation on a dense grid, with the
unreachable factors shaded.

```{code-cell} ipython3
ppf_min = 7.0 * leak_e / planet_e
dense = np.logspace(0.0, 2.3, 120)
dense_hours = np.array(
    [hours(ox.PostProcessing(1 / f, 0.0, background_variance_factor=2.0)) for f in dense]
)
fig, ax = plt.subplots(figsize=(4.8, 3.0), layout="constrained")
ax.axvspan(dense[0], ppf_min, color=ep.style.neutral(0.15), alpha=0.5, lw=0)
ax.plot(dense, dense_hours, color=ep.style.SourceStyles(["planet"])["planet"]["color"])
ax.text(1.15, 30.0, "not\nreachable", color=ep.style.neutral(0.4), va="center")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("post-processing factor (1 / speckle fraction)")
ax.set_ylabel("time to S/N 7 (hours)")
ax.set_yticks([2, 5, 10, 20, 50], ["2", "5", "10", "20", "50"])
ax.yaxis.set_minor_formatter(plt.NullFormatter())
plt.show()
print(f"smallest reachable factor {ppf_min:.2f}")
```

The curve diverges at the edge of the shaded region: with so little subtraction the
residual starlight is brighter than the planet, and more time does not help. On the right
the curve flattens, since a better subtraction cannot beat the planet's own shot noise and
the other backgrounds.

## What to do next

- A real observation fixes `ppf` by the method, such as angular differential imaging or
  a model of the speckle field. Put the value that method delivers in the record.
- The scalar detection equation of EXOSIMS and pyEDITH's separate read time are kept as
  reference code, described on the [comparison references](../explanation/comparison_references.md) page.
