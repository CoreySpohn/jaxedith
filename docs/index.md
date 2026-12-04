# jaxedith

How long must a telescope stare at an Earth twin before the planet stands out? jaxedith
answers with the analytic exposure-time calculators of Altruistic Yield Optimization (AYO)
and pyEDITH, the exposure-time calculator of the Habitable Worlds Observatory, written in JAX so
that a calculation maps over thousands of targets, wavelengths or hypotheses with
`jax.vmap`. It turns performance curves, a scene and a selected instrument into the
count rates of a planet and of everything around it, as an `optixstuff.Rates` record, and
`optixstuff.exposure_time` reduces the record to a time. The scene comes from
[skyscapes](https://skyscapes.readthedocs.io/en/latest/), and the curves from a
coronagraph design measured by [yippy](https://yippy.readthedocs.io/en/latest/).

The question in one number, for the system the tutorials share (it includes an exozodi of 3 zodis, a toy
leakage curve and a single-pixel detector): an Earth twin at 10 pc, seen through a 7.2 m telescope in a
50 nm band, delivers about 0.04 photons per second, against backgrounds that are
a few times brighter. The [first tutorial](tutorials/count_rates.md) computes that
ledger by hand and with {func}`jaxedith.rates`, and the
[second](tutorials/exposure_time.md) solves it for the time to a signal-to-noise ratio of 7
and matches {func}`jaxedith.planet_exposure_time`.

The package has five functions:

- {func}`jaxedith.rates` reads the count rates of one planet.
- {func}`jaxedith.scene_rates` reads every planet of a scene at every time.
- {func}`jaxedith.photon_counting_frame_time` gives the frame time of a photon-counting
  camera.
- {func}`jaxedith.planet_exposure_time` and {func}`jaxedith.planet_snr` are the one-call
  answers for one planet.

## Where to go next

- New here: [count rates, one term at a time](tutorials/count_rates.md), then
  [from a ledger to an exposure time](tutorials/exposure_time.md).
- Doing a task: the how-to guides cover [every planet of a scene](how-to/read_every_planet.md),
  [sweeps with `vmap`](how-to/sweep_with_vmap.md),
  [post-processing](how-to/set_post_processing.md), [the frame time](how-to/set_the_frame_time.md),
  [thermal emission](how-to/add_thermal_emission.md) and
  [curves from yippy](how-to/use_yippy_curves.md).
- Understanding the design: start with [how the calculation is laid out](explanation/architecture.md).
- Looking something up: the [API reference](autoapi/index).

The reduction from rates to time is optixstuff's, described in its page on
[how an exposure time is computed](https://optixstuff.readthedocs.io/en/latest/explanation/exposure_time.html).
The image-based counterpart, which renders the scene on the detector instead of reading
curves, is [coronagraphoto](https://coronagraphoto.readthedocs.io/en/latest/).

```{toctree}
:maxdepth: 1
:caption: Start
:hidden:

installation
```

```{toctree}
:maxdepth: 1
:caption: Tutorials
:hidden:

tutorials/count_rates
tutorials/exposure_time
```

```{toctree}
:maxdepth: 1
:caption: How-to
:hidden:

how-to/read_every_planet
how-to/sweep_with_vmap
how-to/set_post_processing
how-to/set_the_frame_time
how-to/add_thermal_emission
how-to/use_yippy_curves
```

```{toctree}
:maxdepth: 1
:caption: Explanation
:hidden:

explanation/architecture
explanation/conventions
explanation/support_and_curves
explanation/sources_and_checks
explanation/post_processing
explanation/comparison_references
```

```{toctree}
:maxdepth: 2
:caption: API Reference
:hidden:

autoapi/index
```
