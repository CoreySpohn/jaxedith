# Conventions

## The terms

Per spectral node, in photons/s/nm. `A` is the collecting area, `T` the system
throughput, `F` the star's photon flux density, `P` the planet's photon flux density, `s` the separation in
lambda/D at the band centre, and `Omega = core_area(s) (lambda_c / D)**2` the
aperture solid angle.

| `Rates` field | Formula | Convention |
|---|---|---|
| `planet` | `A T P throughput(s)` or `A T F contrast throughput(s)` | AYO `CR_p`, pyEDITH `calculate_CRp` |
| `star_leakage` | `A T F leakage_density(s) core_area(s)` | AYO `CR_bs`; the leakage rule chosen when the curves are requested sets whether the density is the aperture mean or the azimuthal ring mean; the density is read at the star's angular diameter in lambda/D at the observing band centre, so the star's size sets the leakage; between the record's tabulated diameters the read is limited by the spacing of that table (see the optixstuff architecture page), and a star beyond the last diameter raises, which aborts a jitted call |
| `local_zodi` | `A T L_zodi sky(s) Omega` | AYO `CR_bz`: a uniform surface brightness times sky transmission times aperture solid angle |
| `exozodi` | `A T L_disk sky(s) Omega` | AYO `CR_bez`: the disk radiance at the aperture centre times sky transmission times aperture solid angle |
| `thermal` | `A_geo e B Omega` | pyEDITH `calculate_CRbth`: `B` the Planck photon radiance at the temperature of the selected configuration's `warm_emission`, `e` its effective emissivity (warm emissivity times cold transmission), `A_geo` the collecting area without `T` or the flux scale; zero when the instrument has no `warm_emission`, the default |
| `field_sources` | zero | the analytic curves do not model unbound point sources or resolved galaxies in the field, so a scene with any lit field slot raises `NotImplementedError`; a scene without them (or with padded slots only) reads zero |
| `n_pix` | `Omega / pixel_scale**2`, per band | AYO and pyEDITH `det_npix` |
| `variance` | the same record from the squared-weight moments | The curves describe the ideal aperture, so the variance equals the mean. On detector pixels the squared-weight sum is smaller by about 0.4 / (aperture radius in pixels); the scalar S/N is lower than the aperture route's by half that or less. Use `coronagraphoto.aperture_rates` when the pixel scale matters. |

Sky transmission for `local_zodi` and `exozodi` travels with the curves as
`PerformanceCurves.uniform_sky`. Each band reads its own profile. A scene
with a disk or a local zodi requires a profile on every band's record.

`F`, `P` and `L_zodi` are the node-effective rows of `scene.sources`, and `L_disk` is read
against the node-effective star: a tabulated spectrum is integrated exactly over each
band whatever its roughness, and the rule is exact in the response to the degree of the
quadrature. `rates` itself reads no spectrum. The curves are read at the band-centre
lambda/D for every node, so build the quadrature with `field_lod=0`, also when the
selected view is passed as a break model; a field radius would add nodes and change nothing.
A record is one radial cut, measured along the +x axis of the coronagraph frame;
azimuthal structure is not carried.

The scene's `flux_scale` leaves act through the sources, so `F`, `L_zodi` and `L_disk`
above already include them: the star scale multiplies `star_leakage` and
reflected planet light, the zodi scale `local_zodi` and the disk scale `exozodi`.
A planet's scale is carried by `Sources.planets`; thermal emission remains
independent of the stellar scale. The
instrument's own `flux_scale` multiplies every sky term through `A`.

The aperture is fixed in angle within a band. Analytic support is the overlap
of the curve sample span and the separations where the aperture fits inside
`data_extent_lod`. A scene with a disk or local zodi also requires coverage
from the band's sky transmission profile. A nonempty interval includes its
endpoints, with a roundoff allowance of two float32 machine epsilons at each
endpoint's scale for the radial norm and the angular conversion. Both precision
lanes use the same float32 grid in arcseconds. Outside support, rates and pixel
counts are zero, `Rates.supported` is false, and exposure time and S/N are NaN.
The curves must be measured for the telescope's diameter and the star's angular
diameter.

`photon_counting_frame_time(rates, detector)` returns `1 / (6.73 r)` seconds per
band, with `r` the electron rate of all sources per aperture pixel, the
cadence at which a photon-counting EMCCD sees 1/6.73 electrons per pixel per
frame. Given a selected instrument instead of a detector, the electrons pass
its `detector_frame`. A status word the `unverified` policy does not admit
(`"reject"` by default; see `optixstuff.status_ok`) gives NaN, as it does in
the exposure time and S/N.

The hardware operand is the selected view of one configuration,
`observatory.select("imager")`, where `observatory` is an `ox.Observatory` with a shared
`ox.Telescope` and named `ox.Instrument` configurations. Elements on the telescope
multiply into the throughput of every configuration and therefore into `A` and `T`, and
not into the thermal rate, which is the warm telescope's own emission. Curves supplied
separately carry no pupil identity, so they are checked against the frame diameter of
`selected.pupil` only.

Read a scene's planets by passing `planet=` with its node-effective photon flux
density in photons/s/m^2/nm from `Sources.planets`.
Alternatively, `contrast=` states a planet-to-star hypothesis relative to
`sources.star` at the read time; exactly one of the two keywords is required.

The read time is not an argument: `Sources` records the times it was read at in
`sources.times_d` (days from the scene epoch), and `rates` reads the one time it
holds from there, so the disk and the sky are read at the time the record holds.
Positions and `planet=` still come from the caller and are not checked against
that time: read them at the same one (`scene.positions(time_d)`). A record
that holds several times, or rows for a different quadrature, is refused with a
message naming the shapes. Read one time with `scene.sources(quadrature,
resolution, time_d)` for a scalar `time_d`; `scene_rates` reads every time itself.

```python notest
sources = scene.sources(quadrature, resolution, time_d)
by_flux = jaxedith.rates(
    sources,
    curves,
    scene,
    selected,
    quadrature,
    east_arcsec,
    north_arcsec,
    planet=sources.planets[:, :, 0, 0],
)
by_contrast = jaxedith.rates(
    sources,
    curves,
    scene,
    selected,
    quadrature,
    east_arcsec,
    north_arcsec,
    contrast=1e-10,
)
```

`sources` is the first argument because it is a product, read beside the live `scene`
and `quadrature` it was built from. `rates` checks the pair with
`skyscapes.scene.check_sources`: a scene with another star, frame or local zodi, or a
quadrature with another layout or node values (even with the same node count), raises
`hwoutils.provenance.StampMismatchError`. The disk, the planets and the field sources are
read live and are not compared. A record whose facts cannot be verified (built under
`jax.jit`, or stored before the stamps existed) is read with one
`hwoutils.provenance.UnverifiedWarning`; under a trace the read is silent, so call
`check_sources` on the host first. For a strict run use
`warnings.simplefilter("error", hwoutils.provenance.UnverifiedWarning)`.

## One-call entry points for one planet

`jaxedith.planet_exposure_time(..., target_snr=, frame_time_s=, post_processing=)` and
`jaxedith.planet_snr(..., time_s=, frame_time_s=, post_processing=)` take the arguments
of `rates` (`sources` first, with a positional `contrast` hypothesis) and compose it with `optixstuff.exposure_time` and `optixstuff.snr`
on `selected.detector`. The frame time is explicit; use
`photon_counting_frame_time` for the photon-counting cadence.

For a flat-spectrum star at 10 pc observed with a 6 m telescope, the precision
comparison uses contrasts of `1e-6` and `3e-10` at 0.05 arcsec separation.
The 500–600 and 600–700 nm bands have target S/N of 5 and 7 and frame times
of 100 and 60 s, respectively, with zero residual fractions and a background
variance factor of one.
In float32, the largest differences relative to each band's float64 value
were `4.51e-7` for exposure time, `1.30e-9` for the planet count rate,
`2.97e-7` for stellar leakage and `3.93e-7` for the total background
(leakage plus local and exozodiacal light here), so use float64 when you
need finer agreement.

These radial calculations take a sky and hardware without an exposure. They
predict optical rates for zero electronic pedestal. A signed exposure pedestal
cannot be inferred from the scene, the instrument or the wavelength nodes.
For a calibrated image with a pedestal, use a detector model with an explicit
electronic offset.

## Every planet of a scene

`jaxedith.scene_rates(curves, scene, selected, quadrature, time_d, *, resolution)`
reads each planet at each time with the terms of `rates`, taking positions from the scene
and the node rows and planet photon flux densities from one `scene.sources` call made outside the map over
planets and times. Its `Rates` has fields of shape `(W, Q, K, T)` and
`n_pix` of shape `(W, K, T)`, the layout of `coronagraphoto.scene_aperture_rates`,
and goes to `optixstuff.snr` or `optixstuff.exposure_time` through a `jax.vmap` over
the trailing planet and time axes, because a `Rates` is one trial with a scalar status word.

## Post-processing settings

`optixstuff.PostProcessing(speckle_residual_fraction, exozodi_residual_fraction,
background_variance_factor)` carries the assumption of the subtraction. The
factor multiplies the variance of every source except the planet's own shot
noise. It is required and keyword-only: two when a reference image is
subtracted (differential imaging), one when it is not.

| Convention | `speckle_residual_fraction` | `exozodi_residual_fraction` | `background_variance_factor` |
|---|---|---|---|
| AYO and pyEDITH | `1 / ppf` | `1 / ez_ppf` | 2 |
| EXOSIMS characterization | `ppFact * stability_fact` | 0 | 1 |
| EXOSIMS detection | not expressible: the planet's own shot noise is left out of the variance | | |

The scalar detection equation of EXOSIMS and pyEDITH's separate read time and
photon-counting time (when read noise is nonzero) are kept as reference code in
`tests/reference/`.
