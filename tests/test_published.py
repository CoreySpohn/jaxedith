"""Published numbers against calculations by hand and against an image."""

import math

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from chargedup import IntegratingDetector as Hardware
from chargedup.integration import IntegratingDetector
from coronagraphoto.aperture_counts import (
    Subtraction,
    collect_background,
    reduce_to_apertures,
)
from coronagraphoto.exposure import Exposure, prepare
from coronagraphoto.observatory import Instrument, Observatory, Telescope
from hwoutils.constants import arcsec2rad
from hwoutils.status import OUT_OF_CALIBRATION_DOMAIN, is_unknown
from optixstuff import FramePlan, Pointing
from optixstuff.aperture_table import IdealCircle
from optixstuff.grids import Frame, PixelGrid
from optixstuff.light import BandRule
from optixstuff.spectral import Band, Transmission
from optixstuff.toy_optics import ToyCoronagraph
from optixstuff.warm_surface import WarmSurface
from reference.scalar_case import ScalarCase
from skyscapes.scene import FlatStar, PrecomputedZodi, Scene

import jaxedith
from jaxedith import published

BAND = Band(500.0, 550.0)
FRAME = Frame(525.0, 6.5, "circumscribed")
LOD = float(FRAME.lod_to_arcsec(525.0))
PIXEL = LOD / 2
NOISY = Subtraction(
    star_residual=1e-3, disk_residual=0.0, rolls=2, reference_share=0.0, basis="test"
)


def case(**changes):
    """Round numbers: a 6.5 m telescope at 500 nm."""
    numbers = dict(
        wavelength_nm=500.0,
        bandwidth_nm=100.0,
        diameter_m=6.5,
        area_cm2=3.0e5,
        total_throughput=0.2,
        qe=0.8,
        star_flux=100.0,
        contrast=1e-10,
        core_throughput=0.3,
        core_area_lod2=2.0,
        leakage_density_lod2=1e-10,
        sky_transmission=0.6,
        zodi_sb=1e-5,
        exozodi_sb=3e-5,
        dark=3e-5,
        cic=1e-3,
        read_noise=0.0,
        n_pix=8.0,
        separation_arcsec=0.1,
    )
    return ScalarCase(**{**numbers, **changes})


@vv.case("published-counts", "code-verification", basis="exact-algebra")
@pytest.mark.parametrize("contrast", [1e-8, 2e-11], ids=["bright", "faint"])
def test_time_of_a_planet_by_hand(contrast):
    """Fails if a rate times an area, a pixel count or the noise sum is wrong.

    Everything is written out from the numbers: two rolls double the background,
    and the floor is a thousandth of the starlight.
    """
    one, frame_s, share = case(contrast=contrast), 50.0, 1e-3
    seen = 3.0e5 * 0.2 * 100.0 * 100.0  # electrons/s from the star, nothing lost
    omega_arcsec2 = 2.0 * (500e-9 / 6.5 * 180 / math.pi * 3600) ** 2
    planet = seen * contrast * 0.3
    star = seen * 1e-10 * 2.0
    sky = 3.0e5 * 0.2 * 100.0 * omega_arcsec2 * 0.6
    local, disk = sky * 1e-5, sky * 3e-5
    dark = 8.0 * (3e-5 + 1e-3 / frame_s)
    background = star + local + disk + dark
    room = planet**2 - (7.0 * share * star) ** 2
    want = 7.0**2 * (planet + 2 * background) / room
    here, flux = one.counts(frame_s, speckle=share)
    np.testing.assert_allclose(here.visit_time_s(flux, 7.0), want, rtol=1e-6)


def live_optic():
    """A toy coronagraph behind half of the light, a warm mirror and a noisy chip."""
    optics = ToyCoronagraph(BAND, 6.5, 12 * LOD, stop=0.75, order=48)
    hardware = Hardware(
        pixel_scale_arcsec=PIXEL,
        shape=(33, 33),
        qe=0.8,
        dark_current_e_per_pixel_s=3e-3,
        clock_induced_charge_e_per_pixel_frame=1e-2,
        read_noise_e_rms=1.5,
        excess_noise_factor_sq=1.0,
    )
    return optics, IntegratingDetector(hardware, 2)


def ready(optics, detector, offset_mas=(0.0, 0.0)):
    """One exposure of a star with local zodi through these optics."""
    instrument = Instrument(
        optics,
        "chip",
        BandRule.from_band(BAND, order=2),
        Transmission([500.0, 550.0], [0.5, 0.5]),
        warm_surfaces={"window": WarmSurface(600.0, 0.1)},
    )
    scene = Scene.from_classical(
        FlatStar(3e6, 0.13 * LOD),
        (),
        star_mass_Msun=1.0,
        planet_mass_Msun=0.0,
        dist_pc=10.0,
        a_AU=jnp.zeros(0),
        e=jnp.zeros(0),
        i_rad=jnp.zeros(0),
        W_rad=jnp.zeros(0),
        w_rad=jnp.zeros(0),
        M0_rad=jnp.zeros(0),
        dust_free=True,
        local_zodi=PrecomputedZodi(
            [450.0, 600.0], jnp.full(2, 0.3 / arcsec2rad**2), held="linear"
        ),
    )
    observatory = Observatory(Telescope(30.0), {"chip": detector}, {"cam": instrument})
    exposure = Exposure(
        "one",
        target="a",
        instrument="cam",
        start_s=0.0,
        pointing=Pointing(0.0, offset_mas),
        plan=FramePlan(100.0, 36),
    )
    return prepare({"a": scene}, observatory, exposure)


@vv.case("published-counts", "code-verification")
def test_numbers_read_off_an_optic_give_the_counts_of_its_image():
    """Fails if published numbers give another background or time than the image.

    Each curve is read off the image of a toy coronagraph under an ideal circle, at
    three places along the axis of its mask, and published. The mask varies along
    that axis only, so the curves are read there and not averaged over a ring. Then
    both sides are sums of the same numbers, to 1e-9.
    """
    optics, detector = live_optic()
    image = ready(optics, detector)
    around = collect_background(image)
    circle = IdealCircle(0.7)
    per_flux = image.instrument.response(image.telescope, detector)
    per_flux = per_flux * image.instrument.rule.weights_nm * image.plan.live_time_s
    star_electrons = jnp.sum(per_flux * 3e6)
    omega_sr = math.pi * 0.7**2 * (LOD * arcsec2rad) ** 2
    sky_electrons = omega_sr * jnp.sum(per_flux * 0.3 / arcsec2rad**2)
    step = PIXEL / 8
    separations, curves, images = [2.0, 2.75, 3.5], [], []
    for separation in separations:
        center = (1 + round(separation * LOD / step), 1)
        lattice = PixelGrid.regular((4, 4), step, "arcsec", center=center, frame=FRAME)
        table = reduce_to_apertures(image, circle, lattice)
        offset = jnp.array([separation * LOD, 0.0])
        here = around.counts(table, offset, NOISY)
        throughput = here.response[0] / per_flux
        curves.append(
            (
                jnp.mean(throughput),
                here.background[0, 0] / star_electrons,
                here.background[0, 3] / sky_electrons,
            )
        )
        images.append(here)
        assert not is_unknown(here.status)
    throughput, leaked, sky = (jnp.stack(x) for x in zip(*curves, strict=True))
    design = jaxedith.PublishedCoronagraph(
        separation_lod=separations,
        core_throughput=throughput,
        core_area_lod2=math.pi * 0.7**2,
        core_contrast=leaked / throughput,
        sky_transmission=sky,
        diameter_m=6.5,
        iwa_lod=1.9,
        owa_lod=3.6,
        basis="read off the toy coronagraph",
    )
    numbers = ready(design, detector)
    flux = jnp.full(2, 1.0)
    for separation, seen in zip(separations, images, strict=True):
        here = jaxedith.counts(numbers, jnp.array([separation * LOD, 0.0]), NOISY)
        for name in ("background", "read", "reference"):
            np.testing.assert_allclose(
                getattr(here, name), getattr(seen, name), rtol=1e-9, err_msg=name
            )
        np.testing.assert_allclose(
            here.visit_time_s(flux, 7.0), seen.visit_time_s(flux, 7.0), rtol=1e-9
        )


NUMBERS = dict(
    separation_lod=[2.0, 10.0],
    core_throughput=[0.2, 0.4],
    core_area_lod2=2.0,
    sky_transmission=0.7,
    diameter_m=6.5,
    basis="test",
)


def test_each_statement_of_starlight_gives_its_own_share():
    """Fails if a contrast over the peak is read as one over the core."""
    by = jaxedith.PublishedCoronagraph
    at = 6.0
    assert by(**NUMBERS, intensity_lod2=1e-10).at(at)[2] == pytest.approx(2e-10)
    assert by(**NUMBERS, core_contrast=1e-10).at(at)[2] == pytest.approx(3e-11)
    peak = by(**NUMBERS, peak_contrast=1e-10, peak_throughput_lod2=0.25)
    assert peak.at(at)[2] == pytest.approx(1e-10 * 0.25 * 2.0)
    assert peak.residual_share(2e-12, at) == pytest.approx(0.02)


@pytest.mark.parametrize(
    "starlight",
    [
        {},
        {"intensity_lod2": 1e-10, "core_contrast": 1e-10},
        {"peak_contrast": 1e-10},
        {"core_contrast": 1e-10, "peak_throughput_lod2": 0.2},
    ],
    ids=["none", "two", "no-peak", "stray-peak"],
)
def test_starlight_without_a_stated_convention_is_refused(starlight):
    with pytest.raises(ValueError, match=r"starlight|peak_throughput_lod2"):
        jaxedith.PublishedCoronagraph(**NUMBERS, **starlight)


def test_what_published_numbers_cannot_answer_is_refused():
    """Fails if an image, a pointing offset or a far planet gets a number."""
    _, detector = live_optic()
    design = jaxedith.PublishedCoronagraph(**NUMBERS, core_contrast=1e-10)
    with pytest.raises(NotImplementedError, match="no image"):
        design.lattice(detector.grid)
    offset = jnp.array([3 * LOD, 0.0])
    with pytest.raises(TypeError, match="image"):
        jaxedith.counts(ready(live_optic()[0], detector), offset, NOISY)
    with pytest.raises(Exception, match="star on the mask"):
        jaxedith.counts(ready(design, detector, (5.0, 0.0)), offset, NOISY)
    numbers = ready(design, detector)
    far = jaxedith.counts(numbers, jnp.array([11 * LOD, 0.0]), NOISY)
    assert far.status == OUT_OF_CALIBRATION_DOMAIN
    assert jnp.isnan(far.visit_time_s(jnp.ones(2), 7.0))


def test_the_noise_is_that_of_coronagraphoto(monkeypatch):
    """Fails if this package forms the sums of the noise itself."""
    _, detector = live_optic()
    design = jaxedith.PublishedCoronagraph(**NUMBERS, core_contrast=1e-10)
    monkeypatch.setattr(published, "ideal_counts", lambda *args: "theirs")
    got = published._counts.__wrapped__(
        ready(design, detector), jnp.array([3 * LOD, 0.0]), NOISY
    )
    assert got == "theirs"


def test_the_time_has_a_derivative_in_the_published_numbers():
    """Fails if a study cannot vary a design, or map it over planets."""
    _, detector = live_optic()
    design = jaxedith.PublishedCoronagraph(**NUMBERS, core_contrast=1e-10)
    numbers = ready(design, detector)

    def time(throughput, x):
        changed = eqx.tree_at(
            lambda r: r.instrument.optics.core_throughput, numbers, throughput
        )
        here = jaxedith.counts(changed, jnp.stack((x, 0.0 * x)), NOISY)
        return here.visit_time_s(jnp.ones(2), 7.0)

    at = jnp.array([0.2, 0.4])
    slope = jax.grad(time)(at, 6 * LOD)
    nudge = 1e-6 * at
    change = time(at + nudge, 6 * LOD) - time(at - nudge, 6 * LOD)
    np.testing.assert_allclose(slope @ nudge, change / 2, rtol=1e-6)
    places = jnp.linspace(3.0, 9.0, 4) * LOD
    many = jax.vmap(time, (None, 0))(at, places)
    assert jnp.all(many > 0) and jnp.all(jnp.diff(many) < 0)
