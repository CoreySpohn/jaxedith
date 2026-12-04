---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# What the post-processing record states

The count rates describe the light that reaches the aperture. The planet is found only after
the image is processed, and two assumptions about that processing change an exposure time
more than most hardware choices: whether a reference image is subtracted, and how much
starlight the subtraction leaves behind. {class}`optixstuff.PostProcessing` states both. This
page builds the two assumptions up from small cases, so that each of its three numbers has a
reason, and then tabulates the values the community codes use.

```{code-cell} ipython3
:tags: [remove-cell]
import matplotlib

matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
```

```{code-cell} ipython3
import eyepiece as ep
import hwostyle
import matplotlib.pyplot as plt
import numpy as np
import optixstuff as ox

hwostyle.use("light")
```

## Subtracting an image doubles the noise of the background

Suppose the aperture holds a background of 100 electrons on average in one frame, from
sources other than the planet. Electron counts are Poisson, so the count varies from frame
to frame with a variance of 100. Now take a second frame of the same sky and subtract it. The
mean background cancels, the planet, present only in the first frame, stays, and the noise
of the two independent frames adds.

```{code-cell} ipython3
rng = np.random.default_rng(1)
background, planet, n = 100.0, 10.0, 200_000
science = rng.poisson(background + planet, n)
reference = rng.poisson(background, n)
difference = science - reference
print(f"mean of the difference     {difference.mean():.2f}   (the planet: {planet:.0f})")
print(f"variance of the science    {science.var():.1f}")
print(f"variance of the difference {difference.var():.1f}")
print(f"planet shot noise {planet:.0f} + backgrounds counted twice {2 * background:.0f} = {planet + 2 * background:.0f}")
```

Let's look at the three distributions.

```{code-cell} ipython3
bins = np.arange(-60, 154, 4)
fig, ax = plt.subplots(figsize=(5.0, 2.6), layout="constrained")
looks = (
    ("science", science, ep.style.neutral(0.55), "-", 1.0),
    ("reference", reference, ep.style.neutral(0.8), "--", 1.0),
    ("difference", difference, plt.rcParams["text.color"], "-", 2.0),
)
for name, values, color, line, width in looks:
    ax.hist(values, bins=bins, histtype="step", density=True, color=color, ls=line, lw=width, label=name)
ax.set_xlabel("counts in one frame (electrons)")
ax.set_ylabel("probability density")
ax.legend()
plt.show()
```

The difference sits at the planet's 10 electrons and is wider than either frame.

The planet's variance appears once in the difference and the background's appears twice.
That is the whole meaning of the *background variance factor* $m$: it multiplies the
variance of every source except the planet's own shot noise. Two is the case where a
reference with the same background variance is subtracted, which is differential imaging
and the convention of AYO, pyEDITH and Stark et al. (2014). One means no reference
subtraction. The caller must state it, because no subtraction is a different assumption
from perfect subtraction.

## Subtraction leaves a residual that does not average down

A reference image is never a perfect copy. The star's speckles drift between the science
image and the reference, so a fraction $f_s$ of the star-leakage light survives in the
difference as structure, not noise. Because the structure repeats from frame to frame, it
adds up in proportion to time. After $t$ seconds the residual is $f_s\,l\,t$ electrons, with
$l$ the leakage rate in electrons per second, and its square enters the variance as a term
that grows as $t^2$. The exozodi has its own residual fraction $f_e$, for a disk model that
is subtracted imperfectly.

These two numbers are `speckle_residual_fraction` and `exozodi_residual_fraction`, each
between 0 and 1. AYO and pyEDITH write the speckle fraction as $1/\mathrm{ppf}$, the inverse
of a post-processing factor. The squared residuals do not average down with time, so their
sum sets the ceiling on the signal-to-noise ratio, which the
[exposure-time tutorial](../tutorials/exposure_time.md) draws.

The two growth laws are easy to picture. Measure time in units of $b/(f_s\,l)^2$, where $b$ is
the rate of the variance that grows with time. The noise then grows as $\sqrt{x}$ and the
residual as $x$, and the residual overtakes the noise at $x = 1$.

```{code-cell} ipython3
x = np.logspace(-2, 2, 100)
fig, ax = plt.subplots(figsize=(4.4, 2.6), layout="constrained")
ax.plot(x, np.sqrt(x), color=ep.style.neutral(0.7), label=r"noise, $\sqrt{b\,t}$")
ax.plot(x, x, color=ep.style.neutral(0.7), ls="--", label=r"residual, $f_s\,l\,t$")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel(r"time in units of $b/(f_s\,l)^2$")
ax.set_ylabel("scaled electrons")
ax.legend()
plt.show()
```

## The three numbers, by convention

| Convention | `speckle_residual_fraction` | `exozodi_residual_fraction` | `background_variance_factor` |
|---|---|---|---|
| AYO and pyEDITH | `1 / ppf` | `1 / ez_ppf` | 2 |
| EXOSIMS characterization | `ppFact * stability_fact` | 0 | 1 |
| EXOSIMS detection | not expressible: the planet's own shot noise is left out of the variance | | |

Here is the record for the first two rows, with a `ppf` of 30.

```{code-cell} ipython3
ayo = ox.PostProcessing(1 / 30, 0.0, background_variance_factor=2.0)
exosims = ox.PostProcessing(1 / 30, 0.0, background_variance_factor=1.0)
for name, record in (("AYO and pyEDITH", ayo), ("EXOSIMS characterization", exosims)):
    print(
        f"{name:26s} speckle {float(record.speckle_residual_fraction):.4f}, "
        f"exozodi {float(record.exozodi_residual_fraction):.1f}, "
        f"factor {float(record.background_variance_factor):.0f}"
    )
```

The scalar detection equation of EXOSIMS, and pyEDITH's separate read time and
photon-counting time when read noise is nonzero, are kept as reference code in
`tests/reference/` of the source checkout, described on the
[comparison references page](comparison_references.md).

## What you can do now

- Say why a subtracted background counts twice and the planet counts once.
- Say why a residual speckle sets a ceiling no exposure time passes.
- Fill the record for AYO, pyEDITH or EXOSIMS characterization.

The [how-to on post-processing](../how-to/set_post_processing.md) applies these to the example
system and draws what the speckle fraction does to the time.
