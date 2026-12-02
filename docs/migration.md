# Moving from 4.0 to 5.0

jaxedith 5.0 has four breaking changes: the analytic functions read hardware through
a selected instrument view, not an `Instrument`, the stellar-companion rate is
named `field_sources`, the time of a read comes from `sources`, not an argument, and
`sources` is the first argument and is checked against the scene and quadrature.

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
    s,
    curves,
    scene,
    observatory.select("imager"),
    quadrature,
    e,
    n,
    contrast=c,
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

`skyscapes.scene.Sources` now holds the times it was read at, `Sources.times_d`, days from the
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
rates(sources, curves, scene, selected, quadrature, e, n, contrast=c)
```

What to change: delete the `time_d=` keyword from every call of the three functions.
The time is the one given to `scene.sources`. Requires `skyscapes` with `Sources.times_d`.

## `sources` comes first and is checked

`rates`, `planet_snr` and `planet_exposure_time` take `sources` as their first positional
argument and no longer accept it as a keyword after the others. A product is read first,
beside the live owner it was built from, and the pair is checked with
`skyscapes.scene.check_sources`: the star, the frame and the local zodi of `scene` must be
those the record froze, and `quadrature` must be the rule that built it. A mismatch raises
`hwoutils.provenance.StampMismatchError`; facts that cannot be verified (a record built
under `jax.jit`, or one stored before the stamps existed) emit one
`hwoutils.provenance.UnverifiedWarning` on concrete inputs. `scene_rates` builds its own
pair and is unchanged.

The stamps are bitwise digests of what the record was built from, so a record narrowed
to another precision after it was built (or built from an owner that was then changed)
no longer matches its owners: the check refuses the pair and says to rebuild. Narrow the
scene and the band rule first and call `scene.sources` on them in the lane you read in.
A batched `Scene` is digested whole: check a batched record against the batched scene,
not a slice. A band rule made by hand (`Quadrature.monochromatic`) has no layout, which
the record stamps as a known absence, so it reads without a warning.

```python notest
# 5.0, before
rates(curves, scene, selected, quadrature, e, n, contrast=c, sources=sources)

# 5.0, after
rates(sources, curves, scene, selected, quadrature, e, n, contrast=c)
```

What to change: move the `sources` argument to the front of every call of the three
functions. Rebuild any record that raises with `scene.sources` for the scene and
quadrature you read it with, and build records on the host (outside `jax.jit`) so that
they carry the scene digests.
