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
light around it? Every answer starts from the same ledger of count rates: photons per second from the
planet, and photons per second from everything that is not the planet but lands on the
same patch of detector. {func}`jaxedith.rates` writes that ledger in one call. Before we
trust the call, let's write the ledger ourselves, one line at a time, for a Sun-like
star 10 pc away with an Earth-like planet at 1 AU, and then watch the library reproduce
every line. The [next tutorial](exposure_time.md) turns the ledger into a time. The
numbers are for a made-up but traceable system, not for a mission design, and we say where
each assumption enters.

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
from yippy import fetch_yip, open_yip

import jaxedith

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")
```

```{code-cell} ipython3
:tags: [remove-cell]
import logging

logging.getLogger("yippy").setLevel(logging.ERROR)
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
perihelion on the scene's clock. Let's draw the orbit as it appears on the sky, with
the moment we read marked.

```{code-cell} ipython3
orbit_d = jnp.linspace(0.0, 365.25, 120)
orbit_east, orbit_north = np.asarray(scene.positions(orbit_d))[:, 0]
fig, ax = plt.subplots(figsize=(3.4, 3.0), layout="constrained")
ax.plot(orbit_east, orbit_north, color=ep.style.neutral(0.6), lw=1.0)
ax.plot([0.0], [0.0], "*", color=ep.style.neutral(0.2), ms=10, label="star")
ax.plot([float(east_arcsec)], [float(north_arcsec)], "o", label="planet at day 0")
ax.set_xlim(0.14, -0.14)  # east is left
ax.set_ylim(-0.12, 0.12)
ax.set_aspect("equal")
ax.set_xlabel("East offset (arcsec)")
ax.set_ylabel("North offset (arcsec)")
fig.legend(loc="outside lower center", ncols=2)
plt.show()
```

The orbit is a flattened ellipse because we look at it tilted by 60 degrees, and the planet is at
the top of it, on the end of the long axis where its clock starts.

## The telescope and instrument set the collecting power

The hardware is one shared telescope with named instrument configurations behind it. Our
telescope is the one the public EAC1 coronagraph design, a 7.2 m class segmented aperture,
was computed for, so that the library's examples share one telescope. Its pupil carries
two sizes: the circumscribed diameter, the diameter of the smallest circle around the
aperture, and the collecting area, the open area that actually gathers light. The
collecting area is smaller than the circle's, because the segmented outline does not fill
the circle and the segments have gaps between them. Our one instrument, `imager`, has optics that pass 0.4 of the light and a
detector that turns a photon into an electron with a probability of 0.9, the quantum
efficiency (QE).

```{code-cell} ipython3
pupil = open_yip(fetch_yip("eac1_aavc_2d")).prepare().pupil
print(pupil)
detector = ox.Detector(
    pixel_scale_arcsec=0.01,
    shape=(1, 1),
    qe=0.9,
    dark_current_e_per_pixel_s=3e-5,
    clock_induced_charge_e_per_pixel_frame=1e-3,
)
observatory = ox.Observatory(
    ox.Telescope(pupil),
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

The printed detector lists its noise sources: `dark` is the dark current in electrons per
pixel per second, `CIC` the clock-induced charge in electrons per pixel per frame, and `RN`
the read noise in electrons per pixel per frame, zero for the photon-counting detector we
model. `survival` is the fraction of a photon-counting frame's real events that the
thresholding keeps, and `F2` is the excess-noise factor that the counting removes; we
come back to both when the frame time matters. This `F2` belongs to the detector and is not the
residual fraction $f_2$ of the speckle subtraction that appears in the exposure-time equation.

The pieces of the call are

- `ox.Telescope(...)`: the aperture shared by every configuration.
- `ox.Instrument("imager", ...)`: one configuration, with the elements that attenuate
  its light and its detector.
- `observatory.select("imager")`: the view of one configuration that every jaxedith
  function takes, and holds only for the call.

Light that reaches the detector from a source of photon flux density $F$ is
$A\,T\,F$ per second per nanometre, with $A$ the collecting area and $T = 0.4$ the
throughput of everything on the way. The library keeps the product.

```{code-cell} ipython3
nodes_nm = jnp.array([[550.0]])
gain_m2 = float(selected.effective_area_m2(nodes_nm)[0, 0])
area_m2 = float(pupil.collecting_area_m2)
print(f"A * T = {gain_m2:.2f} m^2 = {area_m2:.2f} * 0.4 = {area_m2 * 0.4:.2f} m^2")
```

Here is the chain from the circle around the aperture to the collecting power, one area per step.

```{code-cell} ipython3
circle_m2 = np.pi * (pupil.circumscribed_diameter_m / 2.0) ** 2
chain = {
    "circle around the aperture": circle_m2,
    "collecting area $A$": area_m2,
    "collecting power $A\\,T$": gain_m2,
}
fig, ax = plt.subplots(figsize=(5.0, 1.9), layout="constrained")
ax.barh(list(chain)[::-1], list(chain.values())[::-1], color=ep.style.neutral(0.6))
ax.set_xlabel(r"area (m$^2$)")
plt.show()
```

## One band and one wavelength node

The band is 525 to 575 nm, 50 nm wide at 550 nm. A rate per nanometre is a function of wavelength, and the
band rate is its integral over the band. A {class}`optixstuff.Quadrature` turns that
integral into a weighted sum over a few wavelength nodes. One node is enough here: it
sits at 550 nm and carries a weight of 50 nm, so the band rate is the rate per nanometre
at 550 nm times 50 nm.

```{code-cell} ipython3
band = Band(525.0, 575.0)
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

The band rate is the rate per nanometre times the weight, so it is an area: the strip below
the star's spectrum between 525 and 575 nm. Let's draw the strip the one node stands for, on
the star's spectrum read at twenty narrow bands.

```{code-cell} ipython3
edges_nm = np.linspace(450.0, 650.0, 21)
fine = Quadrature.build(
    [Band(lo, hi) for lo, hi in zip(edges_nm[:-1], edges_nm[1:])], order=1
)
fine_sources = scene.sources(fine, Resolution.build(fine, *scene.spectral_tables()), time_d)
fig, ax = plt.subplots(figsize=(4.6, 2.6), layout="constrained")
ax.plot(
    np.asarray(fine.nodes_nm)[:, 0],
    np.asarray(fine_sources.star)[:, 0, 0] * 1e-6,
    color=ep.style.neutral(0.5),
)
ax.bar(
    [550.0], [star_flux * 1e-6], width=width_nm, alpha=0.4, color=ep.style.SourceStyles(["planet", "star"])["star"]["color"]
)
ax.set_ylim(bottom=0)
ax.set_xlabel("wavelength (nm)")
ax.set_ylabel("star flux density\n" r"($10^6$ photons/s/m$^2$/nm)")
plt.show()
```

Let's put the two flux densities side by side on a logarithmic axis, in photons per second per square
metre per nanometre. The bars differ by about ten orders of magnitude.

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(4.4, 1.6), layout="constrained")
ax.barh(
    ["planet", "star"],
    [planet_flux, star_flux],
    color=[ep.style.SourceStyles(["planet", "star"])[n]["color"] for n in ("planet", "star")],
)
ax.set_xscale("log")
ax.set_xlabel(r"photon flux density (photons/s/m$^2$/nm)")
plt.show()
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
  that lands in the aperture, at the same separation. Multiplied by the core area it is
  the leakage fraction, the part of the star that lands in the aperture.
- The raw contrast is the star's light per unit area in the aperture before the planet's
  throughput is applied, so $\rho = (\mathrm{raw\ contrast})\,\tau / A_c$.
- The sky transmission is the fraction of an extended source, such as zodiacal light, that
  survives.

Measuring these takes a real coronagraph design, and the
[how-to on yippy curves](../how-to/use_yippy_curves.md) shows how to read them from one.
For a tutorial we use analytic stand-in curves, so that every number stays traceable: a
throughput that rises from zero to 0.3, a circular aperture of radius 0.7 $\lambda/D$, a
raw contrast of $10^{-10}$ everywhere and half the sky transmitted. These curves are made
up to be traceable. They are not the EAC1 design's curves and not a mission design, and
the times in these tutorials are not a prediction of what a mission will do.

```{code-cell} ipython3
# lambda/D is defined at 550 nm and the circumscribed diameter of the pupil
frame = Frame(550.0, pupil.circumscribed_diameter_m, "circumscribed")
separation_lod = np.linspace(0.0, 20.0, 81)
throughput = 0.3 * (1.0 - np.exp(-((separation_lod / 2.5) ** 2)))
core_area = np.full_like(separation_lod, np.pi * 0.7**2)
raw_contrast = np.full_like(separation_lod, 1e-10)
# the inner working angle: where the throughput first reaches half its maximum
iwa_lod = float(np.interp(throughput.max() / 2, throughput, separation_lod))
density = raw_contrast * throughput / core_area  # leakage per (lambda/D)^2
sky = ox.SampledProfile(
    separation_lod,
    np.full_like(separation_lod, 0.5),
    quantity="uniform_sky_response",
    frame=frame,
    interpolation="linear",
)
curves = ox.PerformanceCurves(
    separation_lod,  # the separations the curves are tabulated at
    frame,  # defines lambda/D
    Circular(0.7),  # the measuring aperture: a circle of radius 0.7 lambda/D
    throughput,  # tau(s)
    core_area,  # A_c(s)
    density * core_area,  # leakage fraction: the star's light that lands in the aperture
    density,  # leakage density rho(s)
    raw_contrast,  # star's light per unit throughput, before tau is applied
    iwa_lod,  # inner working angle in lambda/D, recorded only (see below)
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
reaches. The inner working angle follows yippy's definition: the first separation where the throughput
reaches half of its maximum, which for these toy curves is where the code above finds it. It is recorded in the
record and is a label only: jaxedith does not refuse or cut a read inside it. The curves decide what happens
there, since the throughput falls toward the star and the exposure time grows accordingly. Let's look at the curves with the planet's separation marked.

```{code-cell} ipython3
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5), layout="constrained")
panels = [
    (throughput, r"throughput $\tau$"),
    (density * 1e11, "leakage density $\\rho$\n" r"($10^{-11}$ per $(\lambda/D)^2$)"),
    (np.full_like(separation_lod, 0.5), "sky transmission (constant)"),
]
for ax, (values, label) in zip(axes, panels):
    ax.plot(separation_lod, values)
    ax.axvline(separation, color=ep.style.neutral(0.4), lw=1.0)
    ax.set_xlabel(r"separation ($\lambda/D$)")
    ax.set_title(label)
    ax.set_xlim(0, 15)
    ax.set_ylim(bottom=0)
axes[2].set_ylim(0, 1)
axes[0].text(separation + 0.3, 0.02, "planet", color=ep.style.neutral(0.4))
plt.show()
```

The grey line is the planet. The leakage density follows the throughput because the raw
contrast is flat. At the planet's separation the throughput has nearly reached its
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
estimate = gain_m2 * (star_flux * 1.8e-10) * 0.3 * width_nm
planet_rate = gain_m2 * planet_flux * tau * width_nm
print(f"estimate  {estimate:.3f} photons/s")
print(f"planet    {planet_rate:.4f} photons/s")
print(f"one planet photon every {1 / planet_rate:.0f} s")
```

The estimate and the product agree to a few percent, the difference being the rounding of
the contrast and the throughput. Every other line of the ledger competes with this one.
We will draw the ledger as it fills, one line at a time, and start with the planet alone.

```{code-cell} ipython3
terms = ["planet", "star leakage", "local zodi", "exozodi"]
styles = ep.style.SourceStyles(["planet", "star leakage", "local zodi", "exozodi"])


def draw_ledger(filled, new=None, hand=None, xmax=0.1):
    """Bars for the terms in `filled` (a dict of rates); the rest stay empty.

    The term named `new` is drawn solid and the older ones faded. `hand` draws
    hollow bars over the filled ones for comparison.
    """
    fig, ax = plt.subplots(figsize=(5.0, 2.0), layout="constrained")
    rows = terms[::-1]
    ax.barh(
        rows,
        [filled.get(n, 0.0) for n in rows],
        color=[styles[n]["color"] for n in rows],
        alpha=1.0 if new is None else 0.35,
    )
    if new is not None:
        ax.barh(
            [new],
            [filled[new]],
            color=styles[new]["color"],
        )
    if hand is not None:
        ax.barh(
            rows,
            [hand[n] for n in rows],
            color="none",
            edgecolor=plt.rcParams["text.color"],
            linewidth=1.2,
            height=0.5,
        )
    ax.set_xlim(0, xmax)
    ax.set_xlabel("count rate in the aperture (photons/s)")
    plt.show()


draw_ledger({"planet": planet_rate}, new="planet")
```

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

Here is the ledger with the leakage added.

```{code-cell} ipython3
draw_ledger({"planet": planet_rate, "star leakage": leak_rate}, new="star leakage")
```

The leakage is a little over half the planet's rate. The raw contrast of $10^{-10}$ says
that the leaked starlight is $10^{-10}$ of the star per unit of throughput, against a
planet contrast of about $1.8\times10^{-10}$, so the leakage is about
$10^{-10}/1.8\times10^{-10} = 0.56$ of the planet's rate. A real coronagraph's leakage changes with separation and with the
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

Let's add both to the ledger; the exozodi is the one just computed and the local zodi is faded
with the older terms.

```{code-cell} ipython3
draw_ledger(
    {
        "planet": planet_rate,
        "star leakage": leak_rate,
        "local zodi": zodi_rate,
        "exozodi": exozodi_rate,
    },
    new="exozodi",
)
```

The exozodi is the largest term, about one and a half times the planet. Three zodis of dust around a
Sun-like star outshine an Earth twin inside the planet's own aperture, which is why
exposure times for habitable planets are long. The tutorials count the exozodi's photon
noise as noise with the same weight as every other background; the Altruistic Yield
Optimization (AYO) calculation that jaxedith follows does the same, and doubles the variance
of every background term to account for subtracting an estimate of it.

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

Here is the aperture, a circle of radius 0.7 $\lambda/D$, laid over the detector's pixels.

```{code-cell} ipython3
pixel = detector.pixel_scale_arcsec
radius_arcsec = 0.7 * lod_arcsec
edges = np.arange(-3, 4) * pixel
fig, ax = plt.subplots(figsize=(3.0, 3.0), layout="constrained")
for edge in edges:
    ax.axvline(edge, color=ep.style.neutral(0.7), lw=0.6)
    ax.axhline(edge, color=ep.style.neutral(0.7), lw=0.6)
angle = np.linspace(0.0, 2.0 * np.pi, 200)
ax.plot(radius_arcsec * np.cos(angle), radius_arcsec * np.sin(angle), lw=1.5)
ax.set_xlim(edges[-1], edges[0])  # east is left
ax.set_ylim(edges[0], edges[-1])
ax.set_aspect("equal")
ax.set_xlabel("East offset from the aperture centre (arcsec)")
ax.set_ylabel("North offset (arcsec)")
plt.show()
```

The aperture covers a few pixels, and its area divided by a pixel's, the count we just
printed, is how many pixels' worth of dark current and clock-induced charge it pays.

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
library_rates = {
    name: float(getattr(rates, key)[0, 0]) * width_nm
    for name, key in zip(terms, ("planet", "star_leakage", "local_zodi", "exozodi"))
}
draw_ledger(
    library_rates,
    hand={
        "planet": planet_rate,
        "star leakage": leak_rate,
        "local zodi": zodi_rate,
        "exozodi": exozodi_rate,
    },
)
```

The filled bars are the library's rates and the outlines are our hand calculations. They coincide.

The planet only stands out after its own shot noise is compared with the noise of the
rest, which is the next tutorial.

## What you can do now

- Name the five terms of a count-rate ledger and the inputs that make each one.
- Read a scene, a selected instrument and a set of performance curves into
  {func}`jaxedith.rates`, and check any term by hand.
- Estimate which term will dominate before calling the library.

The [next tutorial](exposure_time.md) takes this ledger through the detector's noise and
solves for the time at which the planet reaches a signal-to-noise ratio of 7.
