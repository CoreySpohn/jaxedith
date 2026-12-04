---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Count rates, one term at a time

How long must a telescope stare at an Earth twin before the planet stands out from the
light around it? Every answer starts from the same ledger: photons per second from the
planet, and photons per second from everything that is not the planet but lands on the
same patch of detector. {func}`jaxedith.rates` writes that ledger in one call. Before we
trust the call, let's write the ledger ourselves, one line at a time, for a Sun-like
star 10 pc away with an Earth-like planet at 1 AU, and then watch the library reproduce
every line. The [next tutorial](exposure_time.md) turns the ledger into a time.

```{code-cell} ipython3
:tags: [remove-cell]
import matplotlib

matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
```

```{code-cell} ipython3
import eyepiece as ep
import hwostyle
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optixstuff as ox
from hwoutils.constants import arcsec2rad
from optixstuff.apertures import Circular
from optixstuff.grids import Frame
from optixstuff.spectral import Band, Quadrature, Resolution
from skyscapes import AYOZodi, Scene
from skyscapes.disk import AYOExozodi
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import BlackbodyStar, Planet

import jaxedith

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")
```

## The scene holds the light

A {class}`skyscapes.Scene` is everything on the sky around one star. The planet is
Earth-sized with a Lambert albedo of 0.3, on an orbit with eccentricity 0.0167 seen at an
inclination of 60 degrees. The scene also carries the dust that adds light to the
planet's patch of sky, the exozodiacal disk of the target system (three times the
density of the solar system's) and the zodiacal light of our own system
({class}`skyscapes.AYOZodi`). Orbit conventions live in
[orbix](https://orbix.readthedocs.io/en/latest/explanation/conventions.html), and the
scene is built up piece by piece in the
[skyscapes tutorial](https://skyscapes.readthedocs.io/en/latest/tutorials/first_scene.html).

```{code-cell} ipython3
star = BlackbodyStar(teff_K=5772.0, radius_m=6.957e8)
earth = Planet(jnp.ones(1), LambertianPhysicalModel(Ag=jnp.array([0.3])))
scene = Scene.from_classical(
    star,
    earth,
    star_mass_Msun=1.0,
    planet_mass_Msun=3e-6,
    dist_pc=10.0,
    a_AU=1.0,
    e=0.0167,
    i_rad=jnp.deg2rad(60.0),
    W_rad=0.0,
    w_rad=0.0,
    M0_rad=0.0,
    disk=AYOExozodi(level_zodis=3.0),
    local_zodi=AYOZodi(),
)
time_d = 0.0  # days from the scene epoch
east_arcsec, north_arcsec = scene.positions(time_d)[:, 0]
separation_arcsec = float(jnp.hypot(east_arcsec, north_arcsec))
print(f"east {float(east_arcsec):.4f} arcsec, north {float(north_arcsec):.4f} arcsec")
print(f"separation {separation_arcsec:.4f} arcsec")
```

The planet sits straight north of its star. We read it at this one moment, which is
perihelion on the scene's clock.

## The telescope and instrument set the collecting power

The hardware is one shared telescope with named instrument configurations behind it. Our
telescope has a 6 m circumscribed aperture and a collecting area of 28 m$^2$. Our one
instrument, `imager`, has optics that pass 0.4 of the light and a detector that turns a
photon into an electron with a probability of 0.9.

```{code-cell} ipython3
detector = ox.Detector(
    pixel_scale_arcsec=0.01,
    shape=(1, 1),
    qe=0.9,
    dark_current_e_per_pixel_s=3e-5,
    clock_induced_charge_e_per_pixel_frame=1e-3,
)
observatory = ox.Observatory(
    ox.Telescope(ox.SimplePupil(circumscribed_diameter_m=6.0, collecting_area_m2=28.0)),
    (
        ox.Instrument(
            "imager",
            attenuating_elements=(ox.ConstantThroughput(0.4),),
            detector=detector,
        ),
    ),
)
selected = observatory.select("imager")
print(detector)
```

The pieces of the call are

- `ox.Telescope(...)`: the aperture shared by every configuration.
- `ox.Instrument("imager", ...)`: one configuration, with the elements that attenuate
  its light and its detector.
- `observatory.select("imager")`: the view of one configuration that every jaxedith
  function takes, and holds only for the call.

Light that reaches the detector from a source of photon flux density $F$ is
$A\,T\,F$ per second per nanometre, with $A = 28$ m$^2$ the collecting area and $T = 0.4$
the throughput of everything on the way. The library keeps the product.

```{code-cell} ipython3
nodes_nm = jnp.array([[550.0]])
gain_m2 = float(selected.effective_area_m2(nodes_nm)[0, 0])
print(f"A * T = {gain_m2:.2f} m^2 = {28.0 * 0.4:.2f} m^2")
```

## One band and one wavelength node

The band is 500 to 600 nm. A rate per nanometre is a function of wavelength, and the
band rate is its integral over the band. A {class}`optixstuff.Quadrature` turns that
integral into a weighted sum over a few wavelength nodes. One node is enough here: it
sits at 550 nm and carries a weight of 100 nm, so the band rate is the rate per nanometre
at 550 nm times 100 nm.

```{code-cell} ipython3
band = Band(500.0, 600.0)
quadrature = Quadrature.build([band], order=1)
width_nm = float(quadrature.weights()[0, 0])
print(f"node {float(quadrature.nodes_nm[0, 0]):.0f} nm, weight {width_nm:.0f} nm")
```

The scene's spectra are tables, and a table can be rough. The scene integrates each one
over the band exactly, and hands back one number per node that already includes that
integral. The
[band integrals page](https://skyscapes.readthedocs.io/en/latest/explanation/band_integrals.html)
of skyscapes shows how. We ask for the read once.

```{code-cell} ipython3
resolution = Resolution.build(quadrature, *scene.spectral_tables())
sources = scene.sources(quadrature, resolution, time_d)
star_flux = float(sources.star[0, 0, 0])
planet_flux = float(sources.planets[0, 0, 0, 0])
zodi_radiance = float(sources.local_zodi[0, 0, 0])
print(f"star flux density        {star_flux:.3e} photons/s/m^2/nm")
print(f"planet flux density      {planet_flux:.3e} photons/s/m^2/nm")
print(f"local zodi radiance      {zodi_radiance:.3e} photons/s/m^2/nm/sr")
print(f"planet / star            {planet_flux / star_flux:.3e}")
print(f"scene.contrasts at 550nm {float(scene.contrasts(550.0, time_d)[0, 0]):.3e}")
```

Both flux densities are per square metre. The planet is fainter than its star by the
contrast, a few parts in $10^{10}$, and the ratio of the two flux densities is the scene's
own contrast at this time, as the last two lines show.

## The coronagraph, as three curves

A coronagraph removes most of the star and some of the planet. All that jaxedith needs
to know about it is carried by a {class}`optixstuff.PerformanceCurves` record, a
handful of numbers tabulated against the planet's separation in units of $\lambda/D$,
the diffraction scale of the telescope.

- The throughput $\tau(s)$ is the fraction of the planet's light that lands in the
  measuring aperture at separation $s$.
- The core area $A_c$, in $(\lambda/D)^2$, is the area of that aperture.
- The leakage density $\rho(s)$ is the fraction of the star's light per $(\lambda/D)^2$
  that lands in the aperture, at the same separation.
- The sky transmission is the fraction of an extended source, such as zodiacal light, that
  survives.

Measuring these takes a real coronagraph design, and the
[how-to on yippy curves](../how-to/use_yippy_curves.md) shows how. For a tutorial a simple
analytic stand-in keeps every number traceable: a throughput that rises from zero to 0.3,
a circular aperture of radius 0.7 $\lambda/D$, a raw contrast of $10^{-10}$ everywhere
and half the sky transmitted.

```{code-cell} ipython3
frame = Frame(550.0, 6.0, "circumscribed")  # lambda/D is defined at 550 nm, D = 6 m
separation_lod = np.linspace(0.0, 20.0, 81)
throughput = 0.3 * (1.0 - np.exp(-((separation_lod / 2.5) ** 2)))
core_area = np.full_like(separation_lod, np.pi * 0.7**2)
raw_contrast = np.full_like(separation_lod, 1e-10)
density = raw_contrast * throughput / core_area  # leakage per (lambda/D)^2
sky = ox.SampledProfile(
    separation_lod,
    np.full_like(separation_lod, 0.5),
    quantity="uniform_sky_response",
    frame=frame,
    interpolation="linear",
)
curves = ox.PerformanceCurves(
    separation_lod,
    frame,
    Circular(0.7),
    throughput,
    core_area,
    density * core_area,
    density,
    raw_contrast,
    1.5,  # inner working angle in lambda/D
    15.0,  # half-width of the array the curves were measured on
    throughput_variance=throughput,
    core_area_variance_lod2=core_area,
    leakage_fraction_variance=density * core_area,
    leakage_density_variance_lod2=density,
    uniform_sky=sky,
)
lod_arcsec = frame.lod_to_arcsec(550.0)
separation = separation_arcsec / lod_arcsec
print(f"lambda/D at 550 nm: {lod_arcsec:.4f} arcsec")
print(f"planet separation: {separation:.2f} lambda/D")
```

Everything in `curves` that is not a curve is bookkeeping: the variance fields repeat the
means, because these are ideal curves, and `data_extent_lod` says how far the measurement
reaches. Let's look at the curves with the planet's separation marked.

```{code-cell} ipython3
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5), layout="constrained")
panels = [
    (throughput, r"throughput $\tau$"),
    (density * 1e11, "leakage density $\\rho$\n" r"($10^{-11}$ per $(\lambda/D)^2$)"),
    (np.full_like(separation_lod, 0.5), "sky transmission"),
]
for ax, (values, label) in zip(axes, panels):
    ax.plot(separation_lod, values)
    ax.axvline(separation, color=ep.style.neutral(0.4), lw=1.0)
    ax.set_xlabel(r"separation ($\lambda/D$)")
    ax.set_title(label)
    ax.set_xlim(0, 15)
    ax.set_ylim(bottom=0)
axes[0].text(separation + 0.3, 0.02, "planet", color=ep.style.neutral(0.4))
plt.show()
```

The grey line is the planet. At that separation the throughput has nearly reached its
plateau, which is why we put an Earth twin there. We read all three at that separation.

```{code-cell} ipython3
tau = float(curves.evaluate("throughput", separation))
core = float(curves.evaluate("core_area_lod2", separation))
rho = float(curves.evaluate("leakage_density_lod2", separation))
sky_at_s = 0.5
print(f"throughput          {tau:.4f}")
print(f"core area           {core:.4f} (lambda/D)^2")
print(f"leakage density     {rho:.3e} per (lambda/D)^2")
```

## The planet's own rate

Every term in the ledger has the same shape: the collecting power $A T$, a source, a
fraction of the source that lands in the aperture, and the band width $\Delta\lambda$.
For the planet the source is its photon flux density $P$ and the fraction is the
throughput:

$$
R_\mathrm{planet} = A\,T\,P\,\tau(s)\,\Delta\lambda .
$$

A quick estimate first. The planet's flux density is the star's times the contrast, a bit
below $2\times10^{-10}$, and the throughput is a little under 0.3.

```{code-cell} ipython3
estimate = 11.2 * (star_flux * 1.8e-10) * 0.3 * 100.0
planet_rate = gain_m2 * planet_flux * tau * width_nm
print(f"estimate  {estimate:.3f} photons/s")
print(f"planet    {planet_rate:.4f} photons/s")
print(f"one planet photon every {1 / planet_rate:.0f} s")
```

The estimate and the product agree to a few percent, the difference being the rounding of
the contrast and the throughput. Every other line of the ledger competes with this one.

## Star leakage

The coronagraph suppresses the star but does not remove it. The star's flux density $F$
times the collecting power gives the light entering the telescope, and the leakage
density times the core area is the fraction that lands in the aperture:

$$
R_\mathrm{leak} = A\,T\,F\,\rho(s)\,A_c\,\Delta\lambda .
$$

```{code-cell} ipython3
leak_rate = gain_m2 * star_flux * rho * core * width_nm
print(f"star leakage {leak_rate:.4f} photons/s")
print(f"leakage / planet = {leak_rate / planet_rate:.3f}")
```

The leakage is a little over half the planet's rate. The curves have a raw contrast of
$10^{-10}$, the star's light per unit of planet-equivalent flux, against a planet contrast
near $2\times10^{-10}$, so the leaked starlight is a fraction of the planet before any
throughput is applied. A real coronagraph's leakage changes with separation and with the
star's angular size, which the [curves page](../explanation/support_and_curves.md)
covers.

## Zodiacal light and exozodi

Dust scatters sunlight everywhere, so the aperture collects sky as well as the planet.
Extended sources are described by radiance, photons per second per square metre per
nanometre per steradian, and they count in proportion to the solid angle of the aperture:

$$
\Omega = A_c\,(\lambda/D)^2 ,
\qquad
R_\mathrm{zodi} = A\,T\,L_\mathrm{zodi}\,\mathrm{sky}(s)\,\Omega\,\Delta\lambda ,
$$

with $(\lambda/D)$ here in radians. The local zodi $L_\mathrm{zodi}$ is the node row we
read from the scene. The exozodi has the same form, with the disk's radiance at the
aperture's centre, $L_\mathrm{disk}$, which the scene gives for a position on the sky.
Sky transmission multiplies both, because the coronagraph passes only part of an extended
source.

```{code-cell} ipython3
omega_sr = core * (lod_arcsec * arcsec2rad) ** 2
disk_radiance = float(
    scene.photon_radiance_at(
        quadrature.nodes_nm, time_d, east_arcsec, north_arcsec, star=sources.node_star()
    )[0, 0]
)
zodi_rate = gain_m2 * zodi_radiance * sky_at_s * omega_sr * width_nm
exozodi_rate = gain_m2 * disk_radiance * sky_at_s * omega_sr * width_nm
print(f"aperture solid angle {omega_sr:.3e} sr")
print(f"local zodi {zodi_rate:.4f} photons/s")
print(f"exozodi    {exozodi_rate:.4f} photons/s")
```

The exozodi is the largest term, more than twice the planet. Three zodis of dust around a
Sun-like star outshine an Earth twin inside the planet's own aperture, which is why
exposure times for habitable planets are long and why the analysis subtracts a reference
image.

The telescope's own warm emission is the fifth term. Without a `warm_emission` on the
instrument it is zero. The [how-to on thermal emission](../how-to/add_thermal_emission.md)
turns it on.

## How many pixels the aperture covers

Dark current, clock-induced charge and read noise are paid per pixel, so the aperture's
pixel count is part of the ledger. It is the aperture's area on the sky divided by a
pixel's:

```{code-cell} ipython3
n_pix = core * lod_arcsec**2 / detector.pixel_scale_arcsec**2
print(f"n_pix = {n_pix:.2f}")
```

## The library writes the same ledger

{func}`jaxedith.rates` takes the scene's read, the curves, the selected instrument, the
quadrature and the planet's position, and returns an {class}`optixstuff.Rates` record. We
pass `planet=` with the planet's flux density from the scene. Fields are photons per
second per nanometre, one number per node, so we multiply by the band width to compare.

```{code-cell} ipython3
rates = jaxedith.rates(
    sources,
    curves,
    scene,
    selected,
    quadrature,
    east_arcsec,
    north_arcsec,
    planet=sources.planets[:, :, 0, 0],
)
by_hand = {
    "planet": planet_rate,
    "star_leakage": leak_rate,
    "local_zodi": zodi_rate,
    "exozodi": exozodi_rate,
    "thermal": 0.0,
}
for name, hand in by_hand.items():
    library = float(getattr(rates, name)[0, 0]) * width_nm
    print(f"{name:13s} by hand {hand:.6f}   library {library:.6f}")
print(f"n_pix {float(rates.n_pix[0]):.4f}   supported: {bool(rates.supported[0])}")
```

The two columns agree. The library holds no hidden step: it reads each curve at the
planet's separation, multiplies each source by the collecting power and the aperture, and
keeps one number per node. Here is the whole ledger at once.

```{code-cell} ipython3
styles = ep.style.SourceStyles(["planet", "star leakage", "local zodi", "exozodi"])
names = ["star leakage", "local zodi", "planet", "exozodi"]
values = [leak_rate, zodi_rate, planet_rate, exozodi_rate]
fig, ax = plt.subplots(figsize=(5.0, 2.2), layout="constrained")
ax.barh(names, values, color=[styles[n]["color"] for n in names])
ax.set_xlabel("count rate in the aperture (photons/s)")
plt.show()
```

The planet is neither the faintest term nor the brightest: the leakage and the local zodi
are of its size, and the exozodi sits above all three. The planet only stands out after
its own shot noise is compared with the noise of the rest.

## What you can do now

- Name the five terms of a count-rate ledger and the four inputs that make each one.
- Read a scene, a selected instrument and a set of performance curves into
  {func}`jaxedith.rates`, and check any term by hand.
- Estimate which term will dominate before calling the library.

The [next tutorial](exposure_time.md) takes this ledger through the detector's noise and
solves for the time at which the planet reaches a signal-to-noise ratio of 7.
