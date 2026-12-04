"""The example system of the how-to pages, built exactly as in the first tutorial."""

import logging
from functools import lru_cache
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import optixstuff as ox
from optixstuff.apertures import Circular
from optixstuff.grids import Frame
from optixstuff.spectral import Band, Quadrature, Resolution
from skyscapes import AYOZodi, Scene
from skyscapes.disk import AYOExozodi
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import BlackbodyStar, Planet
from yippy import fetch_yip, open_yip

BAND = Band(525.0, 575.0)
CORE_RADIUS_LOD = 0.7
TIME_D = 0.0  # days from the scene epoch; the planet is at 6.2 lambda/D here


@lru_cache(maxsize=1)
def eac1_pupil():
    """The telescope pupil the public EAC1 yield input package was computed for."""
    logging.getLogger("yippy").setLevel(logging.ERROR)
    return open_yip(fetch_yip("eac1_aavc_2d")).prepare().pupil


def toy_curves(frame, *, sky=0.5):
    """Analytic performance curves: a smooth throughput, a flat raw contrast."""
    separation = np.linspace(0.0, 20.0, 81)  # lambda/D
    throughput = 0.3 * (1.0 - np.exp(-((separation / 2.5) ** 2)))
    core_area = np.full_like(separation, np.pi * CORE_RADIUS_LOD**2)
    raw_contrast = np.full_like(separation, 1e-10)
    # the inner working angle is where the throughput first reaches half its maximum
    iwa_lod = float(np.interp(throughput.max() / 2, throughput, separation))
    density = raw_contrast * throughput / core_area
    sky_profile = ox.SampledProfile(
        separation,
        np.full_like(separation, sky),
        quantity="uniform_sky_response",
        frame=frame,
        interpolation="linear",
    )
    return ox.PerformanceCurves(
        separation,
        frame,
        Circular(CORE_RADIUS_LOD),
        throughput,
        core_area,
        density * core_area,
        density,
        raw_contrast,
        iwa_lod,
        15.0,
        throughput_variance=throughput,
        core_area_variance_lod2=core_area,
        leakage_fraction_variance=density * core_area,
        leakage_density_variance_lod2=density,
        uniform_sky=sky_profile,
    )


def build(**instrument_kwargs):
    """Return the scene, curves, selected instrument and one read of the sources."""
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
    pupil = eac1_pupil()
    frame = Frame(550.0, pupil.circumscribed_diameter_m, "circumscribed")
    curves = toy_curves(frame)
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
                **instrument_kwargs,
            ),
        ),
    )
    selected = observatory.select("imager")
    quadrature = Quadrature.build([BAND], order=1)
    resolution = Resolution.build(quadrature, *scene.spectral_tables())
    sources = scene.sources(quadrature, resolution, TIME_D)
    east, north = scene.positions(TIME_D)[:, 0]
    return SimpleNamespace(
        scene=scene,
        frame=frame,
        curves=curves,
        detector=detector,
        selected=selected,
        quadrature=quadrature,
        resolution=resolution,
        sources=sources,
        east=east,
        north=north,
    )
