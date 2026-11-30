# Moving from 4.x

jaxedith 5.0 has one breaking change: the analytic functions read hardware through
a selected instrument view, not an `Instrument`.

`rates`, `scene_rates`, `planet_exposure_time` and `planet_snr` take
`observatory.select(name)`, an optixstuff `SelectedInstrument`, in the parameter
named `selected`. The hardware is one `optixstuff.Observatory` that holds a shared
`Telescope` and named `Instrument` configurations. `SimplePrimary` is renamed
`SimplePupil`. A view that is not a `SelectedInstrument` is refused.

```python notest
# 4.x
rates(curves, scene, instrument, quadrature, e, n, contrast=c, time_d=t, sources=s)

# 5.x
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
    time_d=t,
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
