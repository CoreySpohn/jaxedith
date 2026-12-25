"""One scalar exposure-time case as plain numbers, and the objects that realize it.

The community calculators (AYO, pyEDITH, EXOSIMS) take a handful of numbers:
fluxes per cm^2, a coronagraph that is constant over separation, a detector.
:class:`ScalarCase` holds those numbers in the calculators' own units and
builds the published design, observatory and sky that make ``jaxedith.counts``
read exactly them, so a comparison tests the arithmetic and the unit
conversions, not a coronagraph model.
"""

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from chargedup import IntegratingDetector as Hardware
from chargedup.integration import IntegratingDetector
from coronagraphoto.aperture_counts import BACKGROUND, Subtraction
from coronagraphoto.exposure import Exposure, prepare
from coronagraphoto.observatory import Instrument, Observatory, Telescope
from hwoutils.constants import d2s
from hwoutils.conversions import arcsec_to_rad, lambda_d_to_arcsec
from hwoutils.epoch import Epoch
from optixstuff import FramePlan, Pointing
from optixstuff.light import BandRule
from optixstuff.spectral import Band, Transmission
from skyscapes.disk import AbstractDisk
from skyscapes.physical_model import GridPhysicalModel
from skyscapes.scene import FlatStar, Planet, PrecomputedZodi, Scene

import jaxedith

DATA = Path(__file__).resolve().parents[1] / "data"
CM2_PER_M2 = 1e4
DARK = BACKGROUND.index("dark")
# The planet is read in photons; the disk and zodi radiances are per steradian.
SR_PER_ARCSEC2 = float(arcsec_to_rad(1.0)) ** 2


def read_csv(name):
    """Read a fixture under ``tests/data``, skipping its ``#`` header lines."""
    with open(DATA / name, newline="") as handle:
        return list(csv.DictReader(line for line in handle if not line.startswith("#")))


class ConstantDisk(AbstractDisk):
    """A disk of one photon radiance, ph/s/m^2/nm/sr, that rises east and in time."""

    radiance: float
    flux_scale: float = 1.0
    east_slope_per_arcsec: float = 0.0
    rise_per_s: float = 0.0

    def _photon_radiance_at(
        self,
        wavelength_nm,
        time_d,
        east_arcsec,
        north_arcsec,
        *,
        star,
        dist_pc,
        inclination_deg,
        position_angle_deg,
    ):
        """Return the radiance at the places, wavelength axes first."""
        wave = jnp.asarray(wavelength_nm)
        sky = jnp.broadcast_shapes(jnp.shape(east_arcsec), jnp.shape(north_arcsec))
        slope = self.east_slope_per_arcsec * east_arcsec
        here = self.radiance * (1 + slope + self.rise_per_s * d2s * time_d)
        return jnp.broadcast_to(here, wave.shape + sky)


@dataclass(frozen=True)
class ScalarCase:
    """The inputs of a scalar calculator, in its units.

    ``star_flux`` is per cm^2 per nm per second at the telescope, ``zodi_sb``
    and ``exozodi_sb`` the surface brightness at the aperture in the same units
    per arcsec^2, ``contrast`` the planet over the star, ``core_throughput``,
    ``core_area_lod2`` (lambda/D squared), ``leakage_density_lod2``
    (lambda/D to the minus two) and ``sky_transmission`` the constant
    coronagraph, and ``n_pix`` the detector pixels in the aperture.
    """

    wavelength_nm: float
    bandwidth_nm: float
    diameter_m: float
    area_cm2: float
    total_throughput: (
        float  # optics times QE and the other yields, as the codes print it
    )
    qe: float  # the detector's share of it
    star_flux: float
    contrast: float
    core_throughput: float
    core_area_lod2: float
    leakage_density_lod2: float
    sky_transmission: float
    zodi_sb: float
    exozodi_sb: float
    dark: float
    cic: float
    read_noise: float
    n_pix: float
    separation_arcsec: float

    @property
    def lod_arcsec(self):
        """Lambda over D in arcsec at the band centre."""
        return float(lambda_d_to_arcsec(1.0, self.wavelength_nm, self.diameter_m))

    @property
    def optics(self):
        """Optical throughput that, with the detector's QE, gives the total."""
        return self.total_throughput / self.qe

    def band(self):
        """The one band, centred on the wavelength."""
        half = self.bandwidth_nm / 2
        return Band(self.wavelength_nm - half, self.wavelength_nm + half)

    def design(self):
        """The constant coronagraph as its published numbers."""
        return jaxedith.PublishedCoronagraph(
            separation_lod=[0.0, 40.0],
            core_throughput=self.core_throughput,
            core_area_lod2=self.core_area_lod2,
            intensity_lod2=self.leakage_density_lod2,
            sky_transmission=self.sky_transmission,
            diameter_m=self.diameter_m,
            basis="inputs of a community calculator",
        )

    def scene(self, *, disk_slope=0.0, disk_rise_per_s=0.0):
        """A flat star, a uniform local zodi and a constant disk."""
        grid = GridPhysicalModel(
            jnp.array([100.0, 3000.0]),
            jnp.array([0.0, 180.0]),
            jnp.full((1, 2, 2), 1e-10),
            held="linear",
        )
        per_m2_sr = CM2_PER_M2 / SR_PER_ARCSEC2
        return Scene.from_classical(
            FlatStar(self.star_flux * CM2_PER_M2, 0.0),
            Planet(jnp.ones(1), grid),
            star_mass_Msun=1.0,
            planet_mass_Msun=3e-6,
            dist_pc=10.0,
            epoch=Epoch(2451545.0),
            a_AU=jnp.array([1.0]),
            e=0.0,
            W_rad=0.0,
            i_rad=0.0,
            w_rad=0.0,
            M0_rad=0.0,
            disk=ConstantDisk(
                self.exozodi_sb * per_m2_sr,
                east_slope_per_arcsec=disk_slope,
                rise_per_s=disk_rise_per_s,
            ),
            local_zodi=PrecomputedZodi(
                np.array([100.0, 3000.0]),
                np.full(2, self.zodi_sb * per_m2_sr),
                held="linear",
            ),
        )

    def detector(self, *, read_noise=None):
        """The detector whose pixel count in the aperture is ``n_pix``."""
        pixel = self.lod_arcsec * math.sqrt(self.core_area_lod2 / self.n_pix)
        hardware = Hardware(
            pixel_scale_arcsec=pixel,
            shape=(8, 8),
            qe=self.qe,
            dark_current_e_per_pixel_s=self.dark,
            clock_induced_charge_e_per_pixel_frame=self.cic,
            read_noise_e_rms=self.read_noise if read_noise is None else read_noise,
            excess_noise_factor_sq=1.0,
        )
        return IntegratingDetector(hardware, 2)

    def ready(
        self,
        frame_time_s,
        *,
        diameter_m=None,
        warm=(None, None),
        disk_slope=0.0,
        disk_rise_per_s=0.0,
        **keywords,
    ):
        """One frame of ``frame_time_s`` through the design.

        ``warm`` is a warm surface ahead of the coronagraph and one behind it.
        """
        ahead, behind = ({} if one is None else {"mirror": one} for one in warm)
        band = self.band()
        ends = [band.low_nm, band.high_nm]
        instrument = Instrument(
            self.design(),
            "detector",
            BandRule.from_band(band, order=1),
            Transmission(ends, [self.optics, self.optics]),
            warm_surfaces=behind,
        )
        observatory = Observatory(
            Telescope(
                self.area_cm2 / CM2_PER_M2,
                diameter_m=diameter_m,
                warm_surfaces=ahead,
            ),
            {"detector": self.detector(**keywords)},
            {"imager": instrument},
        )
        exposure = Exposure(
            "one",
            target="star",
            instrument="imager",
            start_s=0.0,
            pointing=Pointing(0.0),
            plan=FramePlan(frame_time_s, 1),
        )
        scene = self.scene(disk_slope=disk_slope, disk_rise_per_s=disk_rise_per_s)
        return prepare({"star": scene}, observatory, exposure)

    def counts(
        self,
        frame_time_s,
        *,
        speckle=0.0,
        exozodi=0.0,
        factor=2.0,
        companions=0.0,
        **keywords,
    ):
        """The counts of one frame, and the planet's flux at the one node.

        ``factor`` 2 is two rolls of the star and 1 is no reference.
        ``companions`` is stray starlight in the aperture, electrons/s.
        """
        ready = self.ready(frame_time_s, **keywords)
        subtraction = Subtraction(
            star_residual=speckle,
            disk_residual=exozodi,
            rolls=int(factor),
            reference_share=0.0,
            basis="the community calculator",
        )
        here = jaxedith.counts(
            ready, jnp.array([self.separation_arcsec, 0.0]), subtraction
        )
        stray = companions * frame_time_s
        here = eqx.tree_at(
            lambda c: (c.background, c.reference),
            here,
            (
                here.background.at[:, 1].add(stray),
                here.reference.at[0].add(stray),
            ),
        )
        return here, jnp.array([self.contrast * self.star_flux * CM2_PER_M2])

    def terms(self):
        """Planet, leakage, zodi and exozodi electron rates as floats."""
        here, flux = self.counts(1.0)
        mean = here.background[0] / here.live_time_s
        return {
            "planet": float(here.response[0] @ flux / here.live_time_s),
            "star_leakage": float(mean[0]),
            "local_zodi": float(mean[3]),
            "exozodi": float(mean[2]),
        }

    def detector_rate(self, frame_time_s, **keywords):
        """The variance of dark charge and reads per live second, electrons/s.

        Over the aperture's pixels for frames of ``frame_time_s``, the quantity
        the scalar codes print as the detector term.
        """
        here, _ = self.counts(frame_time_s, **keywords)
        return float(here.background[1, DARK] + here.read[1]) / frame_time_s

    def exposure_time(self, snr, frame_time_s, **keywords):
        """Continuous live time at ``snr``, with the post-processing arguments."""
        here, flux = self.counts(frame_time_s, **keywords)
        return float(here.visit_time_s(flux, snr))


def from_workbook_cells(cells, *, separation_lod=None):
    """Build a case from one workbook column's cells, keyed by label.

    Fluxes are the printed ones; the sky transmission is the printed value
    per (lambda/D)^2 of a 0.25 lambda/D pixel times that pixel's area, which
    is the transmission the printed zodi and exozodi rates imply.
    """
    qe = cells["QE"] * cells["dQE"]
    wavelength = cells["lambda"]
    diameter = cells["D"]
    lod = float(lambda_d_to_arcsec(1.0, wavelength, diameter))
    separation = cells["sp"] if separation_lod is None else separation_lod
    return ScalarCase(
        wavelength_nm=wavelength,
        bandwidth_nm=cells["bandwidth"],
        diameter_m=diameter,
        area_cm2=cells["A"],
        total_throughput=cells["T_optical"] * qe,
        qe=qe,
        star_flux=cells["F_star"],
        contrast=cells["F_p"] / cells["F_star"],
        core_throughput=cells["T_core"],
        core_area_lod2=cells["omega_core"],
        leakage_density_lod2=cells["I_star"],
        sky_transmission=cells["skytrans"] * 0.25**2,
        zodi_sb=cells["F_zodi"],
        exozodi_sb=cells["F_exozodi"],
        dark=cells["det_DC"],
        cic=cells["det_CIC"],
        read_noise=cells["det_RN"],
        n_pix=cells["det_npix"],
        separation_arcsec=separation * lod,
    )


def workbook_columns():
    """Return {(star, wavelength_nm, code): {label: (value, digits)}} from the fixture.

    ``digits`` is the significant digits the cell prints, 0 for a formula cell
    stored at full precision.
    """
    columns = {}
    for row in read_csv("ayo_workbook.csv"):
        key = (row["star"], int(row["wavelength_nm"]), row["code"])
        columns.setdefault(key, {})[row["label"]] = (
            float(row["value"]),
            int(row["digits"]),
        )
    return columns


def half_ulp(value, digits):
    """Relative half unit in the last printed digit of a cell; 1e-15 if a formula."""
    if digits == 0 or value == 0:
        return 1e-15
    exponent = math.floor(math.log10(abs(value)))
    return 0.5 * 10.0 ** (exponent - digits + 1) / abs(value)
