# Moving from 4.0 to 5.0

jaxedith 5.0 has three breaking changes: the analytic functions read hardware through
a selected instrument view, not an `Instrument`, the stellar-companion rate is
named `field_sources`, and the time of a read comes from `sources`, not an argument.

## Hardware is read through a selected instrument

`rates`, `scene_rates`, `planet_exposure_time` and `planet_snr` take
`observatory.select(name)`, an optixstuff `SelectedInstrument`, in the parameter
named `selected`. The hardware is one `optixstuff.Observatory` that holds a shared
`Telescope` and named `Instrument` configurations. `SimplePrimary` is renamed
`SimplePupil`. A view that is not a `SelectedInstrument` is refused.

```python notest
# 4.0
rates(curves, scene, instrument, quadrature, e, n, contrast=c, time_d=t, sources=s)

# 5.0
observatory = ox.Observatory(
    ox.Telescope(ox.SimplePupil(circumscribed_diameter_m=6.0, collecting_area_m2=28.0)),
    (ox.Instrument("imager", coronagraph=coronagraph, detector=detector),),
)
rates(
    curves,
    scene,
    observatory.select("imager"),
    quadrature,
    e,
    n,
    contrast=c,
    sources=s,
)
```

What to change:

- Build an `ox.Observatory` where you built an `ox.Instrument`, and pass
  `observatory.select(name)`. From an exposure event the name is
  `exposure.instrument`.
- Rename `SimplePrimary` to `SimplePupil`. The other optixstuff renames are listed in
  the optixstuff migration guide.
- jaxedith 5 requires `optixstuff>=8.0.0`, `skyscapes>=7.0.0` and
  `hwoutils>=4.0.0`.

## The `stellar_companions` rate is `field_sources`

The `Rates` that `rates` and `scene_rates` return come from optixstuff 8, where
`Rates.stellar_companions` is renamed `Rates.field_sources`, because the component carries
every unbound source in the field. The analytic curves do not model those sources, so the
component is zero, as the stellar-companion rate was. A scene whose field sources or field
galaxies carry light is refused with `NotImplementedError`; read such a scene with
`coronagraphoto.photon_rates` or `expected`.

```text
# 4.0
companions = rates.stellar_companions
```

```python
import jax.numpy as jnp
import optixstuff as ox
from optixstuff.spectral import Band

# A record of the kind jaxedith.rates returns.
rates = ox.Rates((Band(500.0, 600.0),), "photon", planet=jnp.ones(1))
field = rates.field_sources  # zero in the analytic rates
```

## The time of a read comes from `sources`

`skyscapes.Sources` now holds the times it was read at, `Sources.time_d`, days from the
scene epoch. `rates`, `planet_snr` and `planet_exposure_time` no longer take `time_d`:
they read the one time of `sources`. The argument only restated the time the
record was built at, and a time that disagreed with the record gave a wrong disk read
without an error; the disk and the sky are now read at the time the record holds.
Positions (`east_arcsec`, `north_arcsec`) and `planet=` still come from the caller and
are not checked against that time, so read them at the same one (`scene.positions(time_d)`).
`scene_rates` still takes `time_d` (shape `(T,)`), because it reads the sources
itself. A `sources` that holds more than one time is refused.

```python notest
# 4.0
sources = scene.sources(quadrature, resolution, t)
rates(curves, scene, selected, quadrature, e, n, contrast=c, time_d=t, sources=sources)

# 5.0
sources = scene.sources(quadrature, resolution, t)
rates(curves, scene, selected, quadrature, e, n, contrast=c, sources=sources)
```

What to change: delete the `time_d=` keyword from every call of the three functions.
The time is the one given to `scene.sources`. Requires `skyscapes` with `Sources.time_d`.
