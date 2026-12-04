---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Add the telescope's thermal emission

Infrared observations see the warm telescope itself. Its mirrors radiate as a blackbody,
and that light reaches the detector as a fifth term in the count-rate ledger. The
instrument of the tutorials has no warm emission, so its `thermal` term is zero. This page
gives the instrument a {class}`optixstuff.WarmEmission` and checks the term by hand.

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
from example_system import build
from hwoutils.constants import arcsec2rad, c, h, k_B

import jaxedith

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")
```

## Describe the warm surfaces

The record has two numbers. The temperature is that of the warm telescope, and the effective
emissivity is the emissivity of the warm surfaces times the transmission of the cold optics
behind them, one number for the lumped description the analytic calculators use. We take a
telescope at 270 K with an effective emissivity of 0.1, and pass the record to the
instrument.

```{code-cell} ipython3
warm = ox.WarmEmission(temperature_K=270.0, effective_emissivity=0.1)
system = build(warm_emission=warm)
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
print(f"thermal rate {float(rates.thermal[0, 0]):.4e} photons/s/nm")
```

## Check the term by hand

The warm telescope radiates a Planck photon radiance $B$, photons per second per square
metre per nanometre per steradian, which the instrument carries as
`thermal_photon_rate_per_sr`. The term is that radiance times the effective emissivity
$e$, the telescope's collecting area $A_\mathrm{geo}$, which is the area without any
throughput, and the aperture's solid angle $\Omega$:

$$
R_\mathrm{thermal} = A_\mathrm{geo}\, e\, B(\lambda, T)\, \Omega ,
\qquad
B = \frac{2c}{\lambda^4}\,\frac{1}{e^{hc/\lambda k_B T} - 1} .
$$

Both $\lambda$ and the aperture's solid angle depend on wavelength: the aperture is a fixed
number of $\lambda/D$, so its angular size, and with it $\Omega$, grows as $\lambda^2$. At
550 nm the term is a vanishing number, because 270 K light is far from visible. Let's check the
formula at longer wavelengths as well, where the term matters, with the aperture rescaled
to each wavelength.

```{code-cell} ipython3
def planck_photon_radiance(wavelength_nm, temperature_K):
    """Photons per second per m^2 per nm per sr."""
    wavelength_m = wavelength_nm * 1e-9
    exponent = h * c / (wavelength_m * k_B * temperature_K)
    return 2.0 * c / wavelength_m**4 / jnp.expm1(exponent) * 1e-9


area_m2 = float(system.selected.pupil.collecting_area_m2)
core = float(system.curves.evaluate("core_area_lod2", 6.2))
width_nm = float(system.quadrature.weights()[0, 0])
for wavelength in (550.0, 2000.0, 5000.0):
    solid_angle = core * (system.frame.lod_to_arcsec(wavelength) * arcsec2rad) ** 2
    band_nodes = jnp.array([wavelength])
    library = float(system.selected.thermal_photon_rate_per_sr(band_nodes)[0]) * solid_angle
    by_hand = area_m2 * 0.1 * float(planck_photon_radiance(wavelength, 270.0)) * solid_angle
    print(
        f"{wavelength:6.0f} nm: by hand {by_hand:.4e}, library {library:.4e} photons/s/nm, "
        f"{library * width_nm:.3e} photons/s in {width_nm:.0f} nm"
    )
visible = {
    name: float(getattr(rates, name)[0, 0]) * width_nm
    for name in ("planet", "star_leakage", "local_zodi", "exozodi")
}
print({name: round(value, 4) for name, value in visible.items()}, "photons/s, visible")
```

Let's draw the thermal term across the near and thermal infrared, against the four terms the
visible ledger holds.

```{code-cell} ipython3
styles = ep.style.SourceStyles(
    ["planet", "star leakage", "local zodi", "exozodi", "detector", "residual", "thermal"]
)
scan_nm = np.linspace(500.0, 5000.0, 60)
scan = np.array(
    [
        float(system.selected.thermal_photon_rate_per_sr(jnp.array([w]))[0])
        * core
        * (system.frame.lod_to_arcsec(w) * arcsec2rad) ** 2
        * width_nm
        for w in scan_nm
    ]
)
fig, ax = plt.subplots(figsize=(5.0, 3.0), layout="constrained")
ax.plot(scan_nm / 1000.0, scan, color=plt.rcParams["text.color"], label="thermal")
for name, value in visible.items():
    label = name.replace("_", " ")
    ax.axhline(value, color=styles[label]["color"], ls="--", lw=1.0, label=label)
ax.set_yscale("log")
ax.set_ylim(1e-8, 1e8)
ax.set_xlabel("wavelength (micron)")
ax.set_ylabel("rate in the aperture (photons/s)")
fig.legend(loc="outside right center", fontsize="small")
plt.show()
```

The two columns agree at every wavelength, and the term rises by many orders of magnitude
between the visible and the thermal infrared. The last line shows the visible ledger of this
system, a few hundredths of a photon per second per term, and the thermal term at 550 nm is
some twenty-eight orders of magnitude below it, so a visible-light calculation can leave
`warm_emission` unset. At 2 microns, in a band of the same width, the warm telescope
delivers about 2 photons per second into the aperture, and at 5 microns millions, which is
why an infrared calculation cannot.

## Warm emission sits on the instrument

Elements on the telescope multiply the throughput of every configuration, and therefore
$A$ and $T$ of every source, but not the thermal rate: the warm telescope's own emission
does not pass through its own mirrors. The record therefore belongs to
`Instrument(..., warm_emission=...)`, not to the attenuating elements.
