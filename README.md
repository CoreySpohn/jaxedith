# jaxedith

`jaxedith` answers for a coronagraph that is known only by its published numbers:
curves of throughput, core area, starlight and sky transmission against separation,
as papers and yield codes state them. The telescope, the detector, the sky and the
exposure are those from which [coronagraphoto](https://github.com/CoreySpohn/coronagraphoto)
makes images, and the answer is coronagraphoto's `Counts`, which gives the signal, the
variance, the signal to noise ratio and the time of a visit. This package forms no noise
sum of its own.

## Usage

<!-- usage-start -->

```python
import jax
import jax.numpy as jnp
from chargedup import DetectorHardware
from chargedup.integration import IntegratingDetector
from coronagraphoto.aperture_counts import Subtraction
from coronagraphoto.exposure import Exposure, prepare
from coronagraphoto.observatory import Instrument, Observatory, Telescope
from hwoutils.constants import arcsec2rad
from optixstuff import FramePlan, Pointing
from optixstuff.light import BandRule
from optixstuff.spectral import Band, Transmission
from skyscapes.light import sources
from skyscapes.physical_model import GridPhysicalModel
from skyscapes.scene import FlatStar, Planet, PrecomputedZodi, Scene

import jaxedith

jax.config.update("jax_enable_x64", True)

# 1. The coronagraph, as a table of a paper states it.
design = jaxedith.PublishedCoronagraph(
    separation_lod=[2.0, 4.0, 12.0],
    core_throughput=[0.15, 0.3, 0.35],
    core_area_lod2=1.6,
    core_contrast=[3e-10, 1e-10, 1e-10],
    sky_transmission=0.6,
    diameter_m=6.5,  # the diameter of the publisher's lambda/D
    basis="Table 3 of a design paper",
)

# 2. Telescope, detector, instrument and exposure, as for an image.
chip = IntegratingDetector(
    DetectorHardware(
        pixel_scale_arcsec=0.008,
        shape=(8, 8),
        qe=0.8,
        dark_current_e_per_pixel_s=3e-5,
        clock_induced_charge_e_per_pixel_frame=1e-3,
        read_noise_e_rms=0.1,
        excess_noise_factor_sq=1.0,
    ),
    2,
)
band = Band(500.0, 600.0)
observatory = Observatory(
    Telescope(area_m2=30.0),  # open area of the 6.5 m mirror in m^2, an example value
    {"chip": chip},
    {
        "imager": Instrument(
            design,
            "chip",
            BandRule.from_band(band, order=2),
            Transmission([500.0, 600.0], [0.4, 0.4]),
        )
    },
)
times = jnp.array([0.0, 4000.0])
scene = Scene.from_classical(
    FlatStar(1e8, 5e-4),
    Planet(
        jnp.ones(1),
        GridPhysicalModel(
            jnp.array([400.0, 700.0]),
            jnp.array([0.0, 180.0]),
            jnp.full((1, 2, 2), 1e-10),
            held="linear",
        ),
    ),
    star_mass_Msun=1.0,
    planet_mass_Msun=3e-6,
    dist_pc=10.0,
    a_AU=jnp.array([1.0]),
    e=0.0,
    i_rad=1.0,
    W_rad=0.0,
    w_rad=0.0,
    M0_rad=0.0,
    dust_free=True,
    local_zodi=PrecomputedZodi(
        [400.0, 700.0], jnp.full(2, 0.3 / arcsec2rad**2), held="linear"
    ),
)
exposure = Exposure(
    "one",
    target="star",
    instrument="imager",
    start_s=0.0,
    pointing=Pointing(0.0),
    plan=FramePlan(times[1] / 40, 40),
)
ready = prepare({"star": scene}, observatory, exposure)

# 3. The counts at the planet's place, and the time of a visit.
# Entry 0 of `seen` is the star, entry 1 the planet.
seen = sources(ready.scene, ready.passband, ready.start_s, ready.stop_s)
subtraction = Subtraction(
    star_contrast=1e-12,
    disk_residual=0.0,
    rolls=2,
    reference_share=0.0,
    basis="a floor of 1e-12 in the core",
)
here = jaxedith.counts(ready, seen.offset_arcsec[1], subtraction)
time_s = here.visit_time_s(seen.flux[1], snr=7.0)
assert here.status == 0 and jnp.isfinite(time_s)
assert jnp.isclose(here.snr(seen.flux[1], time_s), 7.0)
```

`time_s` is the whole visit, both rolls together. The detector takes whole frames, so round the time
of each roll up to a whole number of frames. The time is infinite where no visit reaches the ratio,
and NaN where something in the sum is unknown. `here.reason(seen.flux[1], 7.0)` then says why, as a
status word.

<!-- usage-end -->

### Time against the mirror's diameter

`Telescope(diameter_m=...)` magnifies the design, which stays the same table in
lambda/D, to another mirror. The `area_m2` beside it is that of the mirror as the design
is drawn (here 6.5 m). Prepare once, then map over diameters:

```python continuation
import equinox as eqx
import jax

mirror = Telescope(area_m2=30.0, diameter_m=6.5)
drawn = prepare(
    {"star": scene}, eqx.tree_at(lambda o: o.telescope, observatory, mirror), exposure
)


def time_at(diameter_m):
    sized = eqx.tree_at(lambda r: r.telescope.diameter_m, drawn, diameter_m)
    here = jaxedith.counts(sized, seen.offset_arcsec[1], subtraction)
    return here.visit_time_s(seen.flux[1], snr=7.0)


diameters_m = jnp.array([2.0, 6.0, 6.5, 8.0])
times_s = jax.vmap(time_at)(diameters_m)
# At 2 m the planet is inside the inner working angle: NaN, not a time.
assert jnp.isnan(times_s[0]) and jnp.all(jnp.diff(times_s[1:]) < 0)
```

`counts` is pure, so `jax.vmap` maps it over places and prepared exposures, and
`jax.grad` differentiates the time in the published numbers. The conventions, and how
AYO, pyEDITH and EXOSIMS map onto them, are on the
[conventions page](https://github.com/CoreySpohn/jaxedith/blob/main/docs/explanation/conventions.md).

## Installation

```bash
pip install jaxedith
```

jaxedith needs Python 3.12 or later. The example above also imports `chargedup`, which
jaxedith does not list as a dependency: `pip install chargedup`.
