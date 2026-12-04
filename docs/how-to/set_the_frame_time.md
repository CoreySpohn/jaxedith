---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Set the frame time

A detector reads out in frames, and two of its noise sources are paid once per frame:
clock-induced charge and read noise. An exposure time therefore depends on the frame time
as well as on the rates, and {func}`optixstuff.exposure_time` requires it as an explicit
argument. This page shows the two ways to supply it, the photon-counting rule and a fixed time, and how much the choice matters for
the system of the tutorials, with and without read noise.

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
pp = ox.PostProcessing(1 / 30, 0.0, background_variance_factor=2.0)


def hours(detector, frame_time_s):
    result = ox.exposure_time(
        rates, detector, 7.0, frame_time_s=frame_time_s, post_processing=pp
    )
    return float(result.time_s[0]) / 3600.0
```

## The photon-counting rule

A photon-counting camera is read so that a pixel holds $1/6.73$ electrons per frame on
average. {func}`jaxedith.photon_counting_frame_time` returns that cadence in seconds, one
value per band, from the electron rate per pixel of all sources in the aperture. It reads
one aperture, so call it on a single planet's `rates`.

```{code-cell} ipython3
photon_counting = float(jaxedith.photon_counting_frame_time(rates, system.detector)[0])
print(f"photon-counting frame time {photon_counting:.3f} s")
print(f"exposure time {hours(system.detector, photon_counting):.3f} hours")
```

The rule tracks the light: a brighter aperture is read faster. The tutorial reproduces the
formula [by hand](../tutorials/exposure_time.md).

## A fixed frame time

A detector with a set readout cadence takes its frame time from the hardware. A short
cadence keeps frames from saturating, and a long one amortizes the per-frame charge.

```{code-cell} ipython3
for fixed in (1.0, 10.0, 100.0, 1000.0):
    print(f"frame time {fixed:7.1f} s: {hours(system.detector, fixed):.3f} hours")
```

For this detector the frame time hardly matters, because the clock-induced charge of one
thousandth of an electron per pixel per frame adds little next to the sky.

## What read noise does

Read noise changes that. A detector with 3 electrons of read noise pays a variance of 9
per pixel per frame, the $\mathrm{RN}^2/t_\mathrm{frame}$ term of the
[signal-to-noise equation](../tutorials/exposure_time.md), so many short frames are costly. We rebuild the detector with the
same QE and dark current and the extra noise.

```{code-cell} ipython3
noisy = ox.Detector(
    pixel_scale_arcsec=0.01,
    shape=(1, 1),
    qe=0.9,
    dark_current_e_per_pixel_s=3e-5,
    clock_induced_charge_e_per_pixel_frame=1e-3,
    read_noise_e_rms=3.0,
)
print(noisy)
frame_times = np.logspace(-0.5, 3.0, 60)
quiet_hours = [hours(system.detector, f) for f in frame_times]
noisy_hours = [hours(noisy, f) for f in frame_times]
print(f"read noise 3, photon-counting frame time: {hours(noisy, photon_counting):.0f} hours")
print(f"read noise 3, frame time {frame_times[-1]:.0f} s: {noisy_hours[-1]:.2f} hours")
```

```{code-cell} ipython3
styles = ep.style.SourceStyles(["no read noise", "3 e- read noise"])
fig, ax = plt.subplots(figsize=(4.8, 3.0), layout="constrained")
ax.plot(frame_times, quiet_hours, color=styles["no read noise"]["color"], label="no read noise")
ax.plot(frame_times, noisy_hours, "--", color=styles["3 e- read noise"]["color"], label=r"3 e$^-$ read noise")
ax.axvline(photon_counting, color=ep.style.neutral(0.4), lw=1.0)
ax.text(photon_counting * 1.15, 2.4, "photon-counting\nrule", va="bottom", color=ep.style.neutral(0.4))
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("frame time (s)")
ax.set_ylabel("time to S/N 7 (hours)")
ax.legend(frameon=False, loc="upper right")
plt.show()
```

With read noise, the time falls steeply as frames lengthen and approaches the noiseless
curve only at frames of about a thousand seconds or longer: even there it is about a
third longer. The photon-counting rule picks a short frame, so it
only makes sense for a detector whose read noise is effectively zero. Without read noise the
curve is nearly flat.

## Round to whole frames

Charge accrues in whole frames, so an observation lasts a whole number of them.
{func}`optixstuff.frames_for_time` rounds the continuous time up and returns a frame plan.

```{code-cell} ipython3
result = ox.exposure_time(
    rates, system.detector, 7.0, frame_time_s=photon_counting, post_processing=pp
)
plan = ox.frames_for_time(result.time_s, photon_counting)
print(f"continuous {float(result.time_s[0]):.2f} s")
print(f"{float(plan.n_frames[0]):.0f} frames, live time {float(plan.n_frames[0]) * photon_counting:.2f} s")
```
