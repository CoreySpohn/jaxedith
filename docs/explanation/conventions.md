---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# The terms of the ledger

A number in an {class}`optixstuff.Rates` record is only useful if its meaning is exact: which
source, which units, and which convention of the community codes it follows. This page
lists every field {func}`jaxedith.rates` fills, with its formula and the AYO and pyEDITH
routine it matches, and then reads each one for the example system so the symbols meet
numbers. The [first tutorial](../tutorials/count_rates.md) builds the same terms one at a
time.

## The symbols

Each symbol has one meaning and one unit on every page of these docs.

| Symbol | Meaning | Unit |
|---|---|---|
| $A$ | collecting area of the selected instrument | m$^2$ |
| $T$ | system throughput of every element on the way, without the coronagraph and the detector yield | 1 |
| $F$ | the star's photon flux density at a node | photons s$^{-1}$ m$^{-2}$ nm$^{-1}$ |
| $P$ | the planet's photon flux density at a node | photons s$^{-1}$ m$^{-2}$ nm$^{-1}$ |
| $L_\mathrm{zodi}$, $L_\mathrm{disk}$ | local-zodi and disk photon radiance at a node | photons s$^{-1}$ m$^{-2}$ nm$^{-1}$ sr$^{-1}$ |
| $s$ | planet separation | $\lambda/D$ at the band centre |
| $\tau(s)$ | planet throughput of the coronagraph and aperture | 1 |
| $A_c(s)$ | core area of the aperture | $(\lambda/D)^2$ |
| $\rho(s)$ | leakage density, the star's light per unit core area | $(\lambda/D)^{-2}$ |
| $\Omega$ | aperture solid angle, $A_c(s)\,(\lambda_c/D)^2$ | sr |
| $\mathrm{sky}(s)$ | transmission of an extended source | 1 |

## The terms

Each field of `Rates` is a number per spectral node, in photons per second per nanometre,
for one planet.

| `Rates` field | Formula | Convention |
|---|---|---|
| `planet` | $A\,T\,P\,\tau(s)$, or $A\,T\,F\,\mathrm{contrast}\,\tau(s)$ | AYO `CR_p`, pyEDITH `calculate_CRp` |
| `star_leakage` | $A\,T\,F\,\rho(s)\,A_c(s)$ | AYO `CR_bs`; the leakage rule chosen when the curves are requested sets whether $\rho$ is the aperture mean or the azimuthal ring mean, and $\rho$ is read at the star's angular diameter ([support and curves](support_and_curves.md)) |
| `local_zodi` | $A\,T\,L_\mathrm{zodi}\,\mathrm{sky}(s)\,\Omega$ | AYO `CR_bz`: a uniform surface brightness times sky transmission times aperture solid angle |
| `exozodi` | $A\,T\,L_\mathrm{disk}\,\mathrm{sky}(s)\,\Omega$ | AYO `CR_bez`: the disk radiance at the aperture centre times sky transmission times aperture solid angle |
| `thermal` | $A_\mathrm{geo}\,e\,B\,\Omega$ | pyEDITH `calculate_CRbth`: $B$ the Planck photon radiance at the temperature of the selected configuration's `warm_emission`, $e$ its effective emissivity, $A_\mathrm{geo}$ the collecting area without $T$ or the flux scale; zero without `warm_emission`, the default ([how-to](../how-to/add_thermal_emission.md)) |
| `field_sources` | zero | the analytic curves do not model unbound point sources or resolved galaxies in the field, so a scene with any lit field slot raises `NotImplementedError`; a scene without them (or with padded slots only) reads zero |
| `n_pix` | $\Omega / \mathrm{pixel\_scale}^2$, per band | AYO and pyEDITH `det_npix` |
| `variance` | the same record from the squared-weight moments | The curves describe the ideal aperture, so the variance equals the mean. When the same aperture is drawn on detector pixels, pixels are weighted by the fraction of each that lies inside the aperture, and the sum of the squared weights, which sets the variance, comes out smaller than the sum of the weights by about 0.4 divided by the aperture radius in pixels. The scalar S/N from the image route is then lower than the aperture route's by half that fraction or less. Use [`coronagraphoto.aperture_rates`](https://coronagraphoto.readthedocs.io/en/latest/autoapi/coronagraphoto/index.html#coronagraphoto.aperture_rates) when the pixel scale matters. |

The disk's host star is the node-effective star of `sources`, so $L_\mathrm{disk}$ is read
against the same $F$ that the leakage uses.

## Every term for the example system

Here is the table evaluated for the Sun-like star and Earth-like planet of the tutorials,
read at the one time the planet is 6.2 $\lambda/D$ from its star. The fields are per
nanometre, so we multiply by the 50 nm band.

```{code-cell} ipython3
:tags: [remove-cell]
import matplotlib

matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
```

```{code-cell} ipython3
import eyepiece as ep
import hwostyle
import jax
import matplotlib.pyplot as plt
from example_system import build

import jaxedith

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")

system = build()
width_nm = float(system.quadrature.weights()[0, 0])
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
for name in ("planet", "star_leakage", "local_zodi", "exozodi", "thermal"):
    print(f"{name:13s} {float(getattr(rates, name)[0, 0]) * width_nm:.4f} photons/s")
print(f"{'n_pix':13s} {float(rates.n_pix[0]):.3f} pixels")
print(f"{'field_sources':13s} {float(rates.field_sources):.1f}")
print(f"{'variance':13s} equals the mean: "
      f"{float(rates.variance.planet[0, 0]) == float(rates.planet[0, 0])}")
```

Let's draw the five terms.

```{code-cell} ipython3
terms = ["planet", "star_leakage", "local_zodi", "exozodi", "thermal"]
names = [t.replace("_", " ") for t in terms]
styles = ep.style.SourceStyles(
    ["planet", "star leakage", "local zodi", "exozodi", "detector", "residual", "thermal"]
)
fig, ax = plt.subplots(figsize=(5.0, 2.4), layout="constrained")
ax.barh(
    names[::-1],
    [float(getattr(rates, t)[0, 0]) * width_nm for t in terms[::-1]],
    color=[styles[n]["color"] for n in names[::-1]],
)
ax.text(0.0, "thermal", "  zero", va="center")
ax.set_xlabel("rate in the aperture (photons/s)")
plt.show()
```

The exozodi is the largest and the planet is not the smallest. The variance record is
identical to the mean because the example's curves are ideal.

## Sky transmission

Sky transmission for `local_zodi` and `exozodi` travels with the curves as
`PerformanceCurves.uniform_sky`. Each band reads its own profile. A scene with a disk or a
local zodi requires a profile on every band's record.

## The flux scales

A `flux_scale` is a multiplier on the brightness of one kind of source. A scene can
carry one for its star, its local zodi, its disk and its planets, and an instrument can carry
one for the sky; each defaults to one and exists so that a fit can vary a source's brightness
without rebuilding the scene. The scene's `flux_scale` leaves act through the sources, so $F$, $L_\mathrm{zodi}$ and
$L_\mathrm{disk}$ above already include them: the star scale multiplies `star_leakage` and
reflected planet light, the zodi scale `local_zodi` and the disk scale `exozodi`. A planet's
scale is carried by `Sources.planets`, and thermal emission remains independent of the
stellar scale. The instrument's own `flux_scale` multiplies every sky term through $A$.

## The hardware operand

The hardware is the selected view of one configuration, `observatory.select("imager")`,
where `observatory` is an `ox.Observatory` with a shared `ox.Telescope` and named
`ox.Instrument` configurations. Elements on the telescope multiply into the throughput of
every configuration and therefore into $A$ and $T$, and not into the thermal rate, which is
the warm telescope's own emission. Curves supplied separately carry no pupil identity, so
they are checked against the frame diameter of `selected.pupil` only.

## The planet's flux, by flux density or by contrast

`planet=` takes the planet's node-effective photon flux density in photons per second per
square metre per nanometre, from `Sources.planets`. `contrast=` states a planet-to-star
hypothesis relative to `sources.star` at the read time. Exactly one of the two is required,
and the two agree when the contrast is the scene's own, as the
[exposure-time tutorial](../tutorials/exposure_time.md) shows.

## The frame time

`photon_counting_frame_time(rates, detector)` returns $1 / (6.73\,r)$ seconds per band,
with $r$ the electron rate of all sources per aperture pixel: the cadence at which a
photon-counting EMCCD sees 1/6.73 electrons per pixel per frame. The constant is the
value that the AYO and pyEDITH codes adopt for a photon-counting EMCCD, and jaxedith
takes it from them without rederiving it. Other choices are in the
[frame-time how-to](../how-to/set_the_frame_time.md).
