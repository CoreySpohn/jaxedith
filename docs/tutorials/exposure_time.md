---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# From a count-rate ledger to an exposure time

A ledger of photons per second says what arrives, not how long to wait. Waiting helps
because the planet's photons accumulate in proportion to time while the noise grows only
as its square root, but the noise has several parts and one of them does not shrink. In
this tutorial we take the ledger of the [previous tutorial](count_rates.md) through the
detector, write the signal-to-noise ratio as a function of time, and solve it for the time
at which an Earth twin at 10 pc reaches a signal-to-noise ratio of 7. Then we hand the
same inputs to the library.

```{code-cell} ipython3
:tags: [remove-cell]
import warnings

import matplotlib

warnings.filterwarnings("ignore", message="IProgress")
matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
```

The system is the one built in the previous tutorial: an Earth twin at 10 pc, the EAC1
telescope, a 525 to 575 nm band and made-up curves. The module that rebuilds it with the
same cells is `docs/example_system.py`, so this page starts from the objects it made.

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
print(system.detector)
```

## Photons become electrons

The ledger counts photons at the aperture, and the detector counts electrons. A photon
becomes an electron with a probability of 0.9, the quantum efficiency of this detector,
and the library applies that yield once, in {meth}`optixstuff.Detector.electrons`.
Let's do the same by hand: each term of the ledger, in photons per second, is multiplied
by 0.9.

```{code-cell} ipython3
width_nm = float(system.quadrature.weights()[0, 0])
terms = ["planet", "star_leakage", "local_zodi", "exozodi"]
photons = {name: float(getattr(rates, name)[0, 0]) * width_nm for name in terms}
by_hand = {name: 0.9 * value for name, value in photons.items()}
electrons = system.detector.electrons(rates)
for name in terms:
    print(
        f"{name:13s} by hand {by_hand[name]:.6f}   "
        f"detector.electrons {float(getattr(electrons, name)[0]):.6f} e/s"
    )
```

Let's compare the two ledgers, photons arriving and electrons counted.

```{code-cell} ipython3
styles = ep.style.SourceStyles(
    ["planet", "star leakage", "local zodi", "exozodi", "detector", "residual"]
)
labels = ["planet", "star leakage", "local zodi", "exozodi"]
fig, ax = plt.subplots(figsize=(5.0, 2.4), layout="constrained")
y = np.arange(len(terms))[::-1]
colors = [styles[n]["color"] for n in labels]
ax.barh(y + 0.2, [photons[n] for n in terms], height=0.38, color="none", edgecolor=colors, label="photons")
ax.barh(y - 0.2, [by_hand[n] for n in terms], height=0.38, color=colors, label="electrons")
ax.set_yticks(y, labels)
ax.set_xlabel("rate in the aperture (photons/s or electrons/s)")
ax.legend(loc="upper right")
plt.show()
```

From here on, $p$ is the planet's electron rate and $l$, $z$ and $e$ are those of the star
leakage, the local zodi and the exozodi. The thermal term is zero.

```{code-cell} ipython3
p, leak, zodi, exo = (by_hand[name] for name in terms)
n_pix = float(rates.n_pix[0])
print(f"p = {p:.4f} e/s from {n_pix:.2f} pixels")
```

## Each source adds counting noise

Electrons arrive at random. If a source delivers $x$ electrons per second, the number
counted in $t$ seconds has a mean of $x t$ and, for a Poisson process, a variance equal to
its mean, $x t$. Independent noise sources add their variances. The planet's shot noise is
therefore $p t$, and the leakage, zodi and exozodi each add their own rate times $t$.

The detector adds two more terms that depend on how many pixels are read. Dark current
puts $d = 3\times10^{-5}$ electrons per second in every pixel. Clock-induced charge
puts $c = 10^{-3}$ electrons in every pixel every frame, and a frame lasts
$t_\mathrm{frame}$ seconds, so it adds $c / t_\mathrm{frame}$ per second per pixel. The
read noise of this detector is zero. The frame time is the one number we have not yet
chosen.

## The frame time of a photon-counting camera

A photon-counting camera reads often enough that a pixel rarely holds more than one
electron. The AYO and pyEDITH convention sets the frame time so that a pixel holds
$1/6.73$ electrons per frame, on average, from every source of light:

$$
t_\mathrm{frame} = \frac{1}{6.73\, r},
\qquad
r = \frac{p + l + z + e}{N_\mathrm{pix}} .
$$

Here $r$ is the electron rate per pixel of the aperture, and $N_\mathrm{pix}$ is the pixel
count we printed above. The library carries this as
{func}`jaxedith.photon_counting_frame_time`.

```{code-cell} ipython3
r_pixel = (p + leak + zodi + exo) / n_pix
frame_time_hand = 1.0 / (6.73 * r_pixel)
frame_time_s = float(jaxedith.photon_counting_frame_time(rates, system.detector)[0])
print(f"frame time by hand {frame_time_hand:.4f} s, library {frame_time_s:.4f} s")
```

The frame time falls as the electron rate per pixel rises, so a brighter aperture is read faster.
Here is the rule as a curve, with our aperture marked.

```{code-cell} ipython3
rate_grid = np.logspace(-3, 1, 100)  # electrons per second per pixel
fig, ax = plt.subplots(figsize=(4.6, 2.6), layout="constrained")
ax.plot(rate_grid, 1.0 / (6.73 * rate_grid), color=ep.style.neutral(0.5))
ax.plot([r_pixel], [frame_time_hand], "o", color=plt.rcParams["text.color"], label="our aperture")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("electron rate per pixel (e/s)")
ax.set_ylabel("frame time (s)")
ax.legend()
plt.show()
```

A few seconds per frame, because the aperture has a modest electron rate. The how-to on
[choosing the frame time](../how-to/set_the_frame_time.md) covers other choices.

## Subtracting a reference leaves a residual and doubles the noise

The planet is found by subtracting a reference image of the star, so the final image
carries the noise of two images. The AYO and pyEDITH convention counts that as a
*background variance factor* $m = 2$ on every background, the exozodi included, and on
the detector's noise, and not on the planet's own shot noise, because the planet appears
in the science image only.

The subtraction also removes only part of the starlight: a fraction $f_s = 1/30$ of the
speckle leakage survives as a structured residual, whose size grows with time as
$f_s\,l\,t$, in proportion to the signal instead of its square root. We assume the exozodi
is modelled well enough to subtract completely, $f_e = 0$. These three numbers are one
{class}`optixstuff.PostProcessing` record, and the
[post-processing page](../explanation/post_processing.md) says where each comes from.

```{code-cell} ipython3
pp = ox.PostProcessing(1 / 30, 0.0, background_variance_factor=2.0)
print(f"speckle residual fraction  {float(pp.speckle_residual_fraction):.4f}")
print(f"exozodi residual fraction   {float(pp.exozodi_residual_fraction):.1f}")
print(f"background variance factor  {float(pp.background_variance_factor):.1f}")
```

## The signal-to-noise equation

We now have every term, and here is the general equation that the rest of these pages
refer back to. A detector with read noise $\mathrm{RN}$ electrons per pixel per frame
pays a variance $\mathrm{RN}^2$ per pixel per frame, which is $\mathrm{RN}^2/t_\mathrm{frame}$
per second, so it joins the dark current and the clock-induced charge. After $t$ live
seconds the signal is $p\,t$ electrons and the variance is

$$
\sigma^2 = \underbrace{F_2\,p\,t}_{\text{planet}}
+ m\,\underbrace{\Big(F_2\big(l + z + e + N_\mathrm{pix}(d + c/t_\mathrm{frame})\big) + N_\mathrm{pix}\,\mathrm{RN}^2/t_\mathrm{frame}\Big)\,t}_{\text{backgrounds and detector}}
+ \underbrace{\big[(f_s\,l)^2 + (f_e\,e)^2\big]\,t^2}_{\text{residuals}} .
$$

Here $f_s$ and $f_e$ are the fractions of the speckle leakage and of the exozodi that
survive the subtraction, and $F_2$ is the detector's excess noise factor squared: a gain
stage multiplies the variance of every electron it amplifies by $F_2$, while read noise
enters after the gain and escapes it. The capital $F_2$ is not the residual $f_2$ below. Collect the terms that grow linearly with time into a rate $b$ and
the ones that grow with the square into $f_2$, and the signal-to-noise ratio is

$$
\mathrm{S/N}(t) = \frac{p\,t}{\sqrt{b\,t + f_2\,t^2}},
\qquad
b = F_2\,p + m\Big(F_2\big(l + z + e + N_\mathrm{pix}(d + c/t_\mathrm{frame})\big) + N_\mathrm{pix}\,\mathrm{RN}^2/t_\mathrm{frame}\Big),
\qquad
f_2 = (f_s\,l)^2 + (f_e\,e)^2 .
$$

This is the same $b$ and $f_2$ as in the
[optixstuff page on exposure times](https://optixstuff.readthedocs.io/en/latest/explanation/exposure_time.html),
where $b$ is the whole per-second variance, the planet's own shot noise included. The optixstuff page writes the read noise $\mathrm{RN}$ as
$\sigma_\mathrm{r}$. In our system $F_2 = 1$, the read noise is zero and we set $f_e = 0$,
so the extra terms drop out and $f_2 = (f_s\,l)^2$. Every how-to page that changes $f_e$ or
$\mathrm{RN}$ changes exactly these terms.

Here is an instance, after one hour.

```{code-cell} ipython3
m, dark, cic = 2.0, 3e-5, 1e-3
b = p + m * (leak + zodi + exo + n_pix * (dark + cic / frame_time_s))
f2 = (leak / 30.0) ** 2


def snr_by_hand(t_s):
    return p * t_s / np.sqrt(b * t_s + f2 * t_s**2)


print(f"b = {b:.4f} e/s, f2 = {f2:.3e} e^2/s^2")
print(f"S/N after 3600 s: {snr_by_hand(3600.0):.3f}")
print(f"planet shot noise alone would give {np.sqrt(p * 3600.0):.2f}")
```

If the planet's own shot noise were the only noise, the ratio after an hour would be about two and a half
times higher. The backgrounds, counted twice, are what hold it back. Let's add the terms of the
variance for that hour one at a time, the newest term solid and the earlier ones faded.

```{code-cell} ipython3
hour_s = 3600.0
detector_var = m * n_pix * (dark + cic / frame_time_s) * hour_s
steps_var = [
    ("planet", p * hour_s),
    ("star leakage", m * leak * hour_s),
    ("local zodi", m * zodi * hour_s),
    ("exozodi", m * exo * hour_s),
    ("detector", detector_var),
    ("residual", f2 * hour_s**2),
]
fig, ax = plt.subplots(figsize=(5.0, 2.8), layout="constrained")
for row in range(len(steps_var)):
    left = 0.0
    for k, (name, value) in enumerate(steps_var[: row + 1]):
        ax.barh(
            [row],
            [value],
            left=left,
            color=styles[name]["color"],
            alpha=1.0 if k == row else 0.35,
        )
        left += value
ax.set_yticks(range(len(steps_var)), [f"+ {name}" if i else name for i, (name, _) in enumerate(steps_var)])
ax.invert_yaxis()
ax.set_xlabel(r"variance after one hour (e$^2$)")
plt.show()
```

Let's draw each term of the variance against time. The shot-noise terms are straight lines, and the
residual climbs as the square of time. The planet, star leakage and local zodi lines nearly coincide
because their rates are within about 15 percent of one another.

```{code-cell} ipython3
grid_s = np.logspace(2, 6.5, 100)
detector_rate = m * n_pix * (dark + cic / frame_time_s)
lines = {
    "planet": p * grid_s,
    "star leakage": m * leak * grid_s,
    "local zodi": m * zodi * grid_s,
    "exozodi": m * exo * grid_s,
    "detector": detector_rate * grid_s,
    "residual": f2 * grid_s**2,
}
fig, ax = plt.subplots(figsize=(5.0, 3.0), layout="constrained")
for name, values in lines.items():
    style = "--" if name == "planet" else "-"
    ax.plot(
        grid_s / 3600.0,
        values,
        style,
        color=styles[name]["color"],
        label=name,
        zorder=3 if name == "planet" else 2,
    )
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("exposure time (hours)")
ax.set_ylabel(r"variance (e$^2$)")
fig.legend(loc="outside right center", fontsize="small")
plt.show()
```

## Solving for the time

At long times the $t^2$ term dominates the noise, and the ratio stops improving. Setting
$\mathrm{S/N} = \mathrm{S/N}_\mathrm{target}$ and solving the quadratic for $t$ gives

$$
t = \frac{\mathrm{S/N}_\mathrm{target}^2\, b}{p^2 - \mathrm{S/N}_\mathrm{target}^2 f_2} .
$$

The denominator is positive only when $p > \mathrm{S/N}_\mathrm{target}\sqrt{f_2}$. When it
is not, no exposure is long enough. The ratio saturates at $p / \sqrt{f_2}$.

```{code-cell} ipython3
target = 7.0
denominator = p**2 - target**2 * f2
time_hand = target**2 * b / denominator
ceiling = p / np.sqrt(f2)
print(f"exposure time {time_hand:.1f} s = {time_hand / 3600.0:.2f} hours")
print(f"S/N ceiling {ceiling:.1f}; the target is {target / ceiling:.0%} of it")
print(f"check: S/N at that time = {snr_by_hand(time_hand):.4f}")
```

Estimate before trusting it. Without the residual the time would be
$\mathrm{S/N}_\mathrm{target}^2\, b / p^2$, and the residual divides it by
$1 - (\mathrm{S/N}_\mathrm{target}\sqrt{f_2}/p)^2$, which is close to one when the target
sits far below the ceiling.

```{code-cell} ipython3
no_residual = target**2 * b / p**2
print(f"no-residual time {no_residual:.1f} s")
print(f"residual lengthens it by {time_hand / no_residual - 1:.1%}")
```

Let's draw the ratio with and without the residual and mark the time each one needs.

```{code-cell} ipython3
plain = p * grid_s / np.sqrt(b * grid_s)
fig, ax = plt.subplots(figsize=(5.0, 3.0), layout="constrained")
ax.plot(grid_s / 3600.0, plain, color=ep.style.neutral(0.5), label="no residual")
ax.plot(grid_s / 3600.0, snr_by_hand(grid_s), label="with the residual")
ax.axhline(target, color=ep.style.neutral(0.4), lw=1.0)
ax.plot([no_residual / 3600.0], [target], "o", color=ep.style.neutral(0.5))
ax.plot([time_hand / 3600.0], [target], "o", color=plt.rcParams["text.color"])
ax.annotate(
    f"{no_residual / 3600.0:.2f} h without",
    (no_residual / 3600.0, target),
    xytext=(0.5, 0.28),
    textcoords="axes fraction",
    arrowprops={"arrowstyle": "-", "color": ep.style.neutral(0.5)},
)
ax.annotate(
    f"{time_hand / 3600.0:.2f} h with",
    (time_hand / 3600.0, target),
    xytext=(0.5, 0.12),
    textcoords="axes fraction",
    arrowprops={"arrowstyle": "-", "color": ep.style.neutral(0.5)},
)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("exposure time (hours)")
ax.set_ylabel("signal-to-noise ratio")
ax.legend(loc="upper left")
plt.show()
```

The residual costs very little here. A worse subtraction would move the ceiling toward the
target, and the time would climb steeply.

The time is for made-up curves on a made-up planet-and-sky system, not for a mission
design, and it is not a yield claim. What carries over to a real calculation is the
arithmetic: the same ledger and the same equation, with measured curves
([the yippy how-to](../how-to/use_yippy_curves.md)) in place of ours.

## The library gives the same time

{func}`optixstuff.exposure_time` takes the rates, the detector, the target, the frame time
and the post-processing record, and returns an {class}`optixstuff.ExposureTime` with the
time in seconds and a flag that says whether the target is reachable at all.
{func}`optixstuff.snr` is its inverse.

```{code-cell} ipython3
result = ox.exposure_time(
    rates,
    system.detector,
    target,
    frame_time_s=frame_time_s,
    post_processing=pp,
)
print(f"library {float(result.time_s[0]):.1f} s, by hand {time_hand:.1f} s")
print(f"reachable: {bool(result.valid[0])}")
snr_back = ox.snr(
    rates, system.detector, result.time_s, frame_time_s=frame_time_s, post_processing=pp
)
print(f"S/N at that time: {float(snr_back[0]):.4f}")
```

The [coronagraphoto tutorial](https://coronagraphoto.readthedocs.io/en/latest/tutorials/count_rates_and_exposure_time.html) solves the same
equation for a real coronagraph and finds a shorter time. The main reason is this page's exozodi, which is
the largest background here and absent there. The toy leakage curve, larger than the real design's, comes next.
The other differences are smaller: the planet is at day 0 here, at a larger separation than the day 40.6 used
there; the frame time is a photon-counting choice here and a fixed 100 s there; and image pixels
weighted by squared aperture fractions give a smaller variance than the ideal aperture used here.

The calculation so far has one planet, a contrast read from the scene and a fixed set of
steps, so jaxedith offers it as one call. {func}`jaxedith.planet_exposure_time` takes
the inputs of {func}`jaxedith.rates` plus a planet-to-star contrast, composes `rates` with
`optixstuff.exposure_time` on the selected detector, and adds no arithmetic of its own.

```{code-cell} ipython3
contrast = float(system.sources.planets[0, 0, 0, 0] / system.sources.star[0, 0, 0])
one_call = jaxedith.planet_exposure_time(
    system.sources,
    system.curves,
    system.scene,
    system.selected,
    system.quadrature,
    system.east,
    system.north,
    contrast,
    target_snr=target,
    frame_time_s=frame_time_s,
    post_processing=pp,
)
print(f"one call {float(one_call.time_s[0]):.1f} s")
```

It answers for the contrast we pass, which here is the scene's contrast at this time, so
the two routes agree. Pass any other contrast and the answer is for that planet.

## Where the variance comes from

The noise is a sum, so we can ask how large each part is at the time we found.

```{code-cell} ipython3
t = time_hand
parts = {
    "planet": p * t,
    "star leakage": m * leak * t,
    "local zodi": m * zodi * t,
    "exozodi": m * exo * t,
    "detector": m * n_pix * (dark + cic / frame_time_s) * t,
    "residual": f2 * t**2,
}
names = list(parts)
total = sum(parts.values())
fig, ax = plt.subplots(figsize=(5.0, 2.6), layout="constrained")
ax.barh(names[::-1], [100 * parts[n] / total for n in names[::-1]], color=[styles[n]["color"] for n in names[::-1]])
ax.set_xlabel(r"share of the variance at $\mathrm{S/N} = 7$ (percent)")
plt.show()
print(f"total variance {total:.1f} e^2 = signal^2 / 49: {(p * t) ** 2 / 49:.1f}")
```

The exozodi and the backgrounds as a group carry most of the variance, and the planet's own
shot noise is about a sixth of it. Detector noise and the residual are negligible for this
instrument, which is why the first thing to improve is the sky, not the detector.

## How the ratio grows, and where it stops

We can build the curve we solved in three steps: the planet's shot noise alone, the
backgrounds added, and the residual added. The ratio grows as $\sqrt{t}$ while the
shot-noise terms rule, then bends toward the ceiling as the residual takes over.

```{code-cell} ipython3
times_s = np.logspace(2, 6.5, 200)
steps = [
    ("planet shot noise only", np.sqrt(p * times_s)),
    ("plus backgrounds", p * times_s / np.sqrt(b * times_s)),
    ("plus residual", snr_by_hand(times_s)),
]
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6), sharey=True, layout="constrained")
for i, (ax, (title, values)) in enumerate(zip(axes, steps)):
    for _, earlier in steps[:i]:
        ax.plot(times_s / 3600.0, earlier, color=ep.style.neutral(0.75), lw=1.0)
    ax.plot(times_s / 3600.0, values)
    ax.axhline(target, color=ep.style.neutral(0.4), lw=1.0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("exposure time (hours)")
    ax.set_title(title)
    ax.text(times_s[2] / 3600.0, target * 1.1, "target", va="bottom", color=ep.style.neutral(0.4))
axes[0].set_ylabel("signal-to-noise ratio")
ax = axes[2]
ax.axhline(ceiling, color=ep.style.neutral(0.4), ls="--", lw=1.0)
ax.plot([time_hand / 3600.0], [target], "o", color=plt.rcParams["text.color"])
ax.text(times_s[2] / 3600.0, ceiling * 0.9, "ceiling", va="top", color=ep.style.neutral(0.4))
plt.show()
```

The dot in the last panel is the answer. It sits on the rising part of the curve, well before the ceiling.

## How many frames

Charge and read noise accrue per frame, so an exposure is a whole number of frames. The
time we solved for is continuous, and {func}`optixstuff.frames_for_time` rounds it up.

```{code-cell} ipython3
plan = ox.frames_for_time(result.time_s, frame_time_s)
print(f"{float(plan.n_frames[0]):.0f} frames of {frame_time_s:.3f} s")
print(f"live time {float(plan.n_frames[0]) * frame_time_s:.1f} s")
```

## What you can do now

- Turn a count-rate ledger into electrons, a variance and a signal-to-noise ratio, and
  solve for the time.
- Say which assumption each of the three numbers of a post-processing record states.
- Reproduce {func}`optixstuff.exposure_time` and {func}`jaxedith.planet_exposure_time`
  by hand.

The how-to guides take the same system further: [every planet and time at once](../how-to/read_every_planet.md),
[a sweep with `jax.vmap`](../how-to/sweep_with_vmap.md) and
[other post-processing conventions](../how-to/set_post_processing.md). The
[conventions page](../explanation/conventions.md) lists every term of the ledger.
