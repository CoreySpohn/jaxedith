"""Published numbers against calculations by hand and against an image."""

import math
from dataclasses import replace

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from chargedup import ChargeResponse, DetectorHardware, InterpixelCapacitance
from chargedup.integration import IntegratingDetector
from coronagraphoto.aperture_counts import (
    Subtraction,
    collect_background,
    reduce_to_apertures,
)
from coronagraphoto.exposure import Exposure, prepare
from coronagraphoto.observatory import Instrument, Observatory, Telescope
from hwoutils.constants import arcsec2rad, c, h, k_B
from hwoutils.status import (
    BLUR_LEFT_OUT,
    HIDDEN,
    NONFINITE,
    OUT_OF_CALIBRATION_DOMAIN,
    SOURCE_LEFT_OUT,
    is_unknown,
)
from optixstuff import FramePlan, Pointing
from optixstuff.aperture_table import IdealCircle
from optixstuff.grids import Frame, PixelGrid
from optixstuff.light import BandRule
from optixstuff.spectral import Band, Transmission
from optixstuff.toy_optics import ToyCoronagraph
from optixstuff.warm_surface import WarmSurface
from orbix.testing import FixedObserver
from reference.scalar_case import ScalarCase
from skyscapes.scene import (
    FieldGalaxies,
    FieldSources,
    FlatStar,
    PrecomputedZodi,
    Scene,
)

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


WARM_K, EMISSIVITY, SLOPE, RISE = 800.0, (0.1, 0.02), 5.0, 0.01
AT = 0.6, 0.8  # direction of the planet, east and north


def sized(one, diameter_m):
    """The case with a warm mirror on either side, and a disk that varies."""
    warm = tuple(WarmSurface(WARM_K, share) for share in EMISSIVITY)
    disk = dict(disk_slope=SLOPE, disk_rise_per_s=RISE)
    return one.ready(50.0, diameter_m=diameter_m, warm=warm, **disk)


def time_of(one, ready, diameter_m):
    """The visit time at S/N 7 with the mirror magnified to ``diameter_m``."""
    ready = eqx.tree_at(lambda r: r.telescope.diameter_m, ready, diameter_m)
    place = one.separation_arcsec * jnp.array(AT)
    here = jaxedith.counts(ready, place, replace(NOISY, star_residual=1e-3))
    flux = jnp.array([one.contrast * one.star_flux * 1e4])
    return here.visit_time_s(flux, 7.0)


@vv.case("published-counts", "code-verification", basis="exact-algebra")
@pytest.mark.parametrize("diameter_m", [4.0, 6.5, 8.0, 15.0])
def test_time_against_the_mirror_by_hand(diameter_m):
    """Fails if a term does not scale with the mirror as it has to.

    The star and the planet grow with the area. Light per solid angle does not: the
    area grows as the core shrinks on the sky. The pixels of the core stay, and the
    dust is read where the planet is on the sky, whatever the mirror.
    """
    one, frame_s, share = case(contrast=1e-8, read_noise=0.5), 50.0, 1e-3
    area = 30.0 * (diameter_m / 6.5) ** 2
    seen = area * 0.2 * 100.0  # electrons/s for one photon/s/m^2/nm, nothing lost
    omega_arcsec2 = 2.0 * (500e-9 / diameter_m * 180 / math.pi * 3600) ** 2
    planet = seen * 100.0e4 * 1e-8 * 0.3
    star = seen * 100.0e4 * 1e-10 * 2.0
    sky = seen * 1.0e4 * omega_arcsec2 * 0.6
    # The disk is that of the middle of the exposure.
    local, disk = sky * 1e-5, sky * 3e-5 * (1 + SLOPE * 0.1 * AT[0] + RISE * 25.0)
    # The glow is the mean over the band, 450 to 550 nm, and not its middle.
    unit, weight = np.polynomial.legendre.leggauss(12)
    m = (500 + 50 * unit) * 1e-9
    planck = 2 * c / m**4 / np.expm1(h * c / (m * k_B * WARM_K)) * 1e-9 @ weight / 2
    even = seen * omega_arcsec2 * arcsec2rad**2 * planck
    thermal = even * (0.6 * EMISSIVITY[0] + EMISSIVITY[1])
    dark = 8.0 * (3e-5 + 1e-3 / frame_s + 0.5**2 / frame_s)
    background = star + local + disk + thermal + dark
    want = 7.0**2 * (planet + 2 * background) / (planet**2 - (7.0 * share * star) ** 2)
    assert 0.01 * local < thermal < 100 * local
    got = time_of(one, sized(one, 6.5), diameter_m)
    np.testing.assert_allclose(got, want, rtol=1e-10)


def test_the_time_has_a_slope_in_the_diameter():
    """Fails if the diameter does not carry its derivative to the time."""
    one = case(contrast=1e-8, read_noise=0.5)
    ready = sized(one, 6.5)
    slope = jax.grad(lambda d: time_of(one, ready, d))(jnp.asarray(8.0))
    step = 1e-4
    ends = [time_of(one, ready, jnp.asarray(8.0 + way * step)) for way in (1, -1)]
    np.testing.assert_allclose(slope, (ends[0] - ends[1]) / (2 * step), rtol=1e-6)


def test_a_smaller_mirror_brings_the_planet_inside_the_working_angle():
    """Fails if the working angle is read on the sky and not in the drawing.

    The planet lies between east and north, so both count.
    """
    one = case()
    ready = eqx.tree_at(
        lambda r: r.instrument.optics.iwa_lod, sized(one, 6.5), jnp.asarray(5.0)
    )
    place = one.separation_arcsec * jnp.array(AT)
    for diameter_m, status in ((6.5, 0), (4.0, OUT_OF_CALIBRATION_DOMAIN)):
        here = eqx.tree_at(lambda r: r.telescope.diameter_m, ready, diameter_m)
        assert jaxedith.counts(here, place, NOISY).status == status


def live_optic(**spread):
    """A toy coronagraph behind half of the light, a warm mirror and a noisy chip."""
    optics = ToyCoronagraph(BAND, 6.5, 12 * LOD, stop=0.75, order=48)
    hardware = DetectorHardware(
        pixel_scale_arcsec=PIXEL,
        shape=(33, 33),
        qe=0.8,
        dark_current_e_per_pixel_s=3e-3,
        clock_induced_charge_e_per_pixel_frame=1e-2,
        read_noise_e_rms=1.5,
        excess_noise_factor_sq=1.0,
        **spread,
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
    for at, (separation, seen) in enumerate(zip(separations, images, strict=True)):
        here = jaxedith.counts(numbers, jnp.array([separation * LOD, 0.0]), NOISY)
        for name in ("background", "read", "reference"):
            np.testing.assert_allclose(
                getattr(here, name), getattr(seen, name), rtol=1e-9, err_msg=name
            )
        np.testing.assert_allclose(
            here.visit_time_s(flux, 7.0), seen.visit_time_s(flux, 7.0), rtol=1e-9
        )
        # A contrast that stays counts from the light that a planet has in the core.
        raw = here.background[0, 0] / here.star_as_planet
        np.testing.assert_allclose(raw, design.starlight[at], rtol=1e-9)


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


@pytest.mark.parametrize(
    ("name", "wrong", "message"),
    [
        ("separation_lod", [10.0, 2.0], "separation_lod"),
        ("separation_lod", [2.0, np.nan], "separation_lod"),
        ("separation_lod", [2.0, np.inf], "separation_lod"),
        ("core_throughput", 40.0, "core_throughput must be finite and in"),
        ("sky_transmission", 70.0, "sky_transmission must be finite and in"),
        ("core_area_lod2", [2.0], "one number or match"),
        ("diameter_m", 0.0, "diameter_m must be positive"),
    ],
)
def test_numbers_that_no_coronagraph_has_are_refused(name, wrong, message):
    """Fails if a curve reads NaN, or a share in percent passes as a hundredfold."""
    with pytest.raises(ValueError, match=message):
        jaxedith.PublishedCoronagraph(**NUMBERS | {name: wrong}, intensity_lod2=1e-10)


def test_closed_core():
    """No planet light can enter a core of zero area and throughput."""
    design = jaxedith.PublishedCoronagraph(
        **(NUMBERS | dict(core_area_lod2=0.0, core_throughput=0.0)),
        intensity_lod2=1e-10,
    )
    _, detector = live_optic()
    here = jaxedith.counts(ready(design, detector), jnp.array([3 * LOD, 0.0]), NOISY)
    flux = jnp.ones(2)
    assert here.passed == 0
    assert here.snr(flux, 1.0) == 0
    assert jnp.isposinf(here.visit_time_s(flux, 5.0))
    assert here.reason(flux, 5.0) & HIDDEN


def test_what_published_numbers_cannot_answer_is_refused():
    """Fails if an image, a pointing offset or a far planet gets a number."""
    _, detector = live_optic()
    design = jaxedith.PublishedCoronagraph(**NUMBERS, core_contrast=1e-10)
    nodes = [525.0], detector.grid
    for image in (
        lambda: design.lattice(detector.grid),
        lambda: design.columns([0.0, 0.0], 0.0, *nodes),
        lambda: design.uniform([1.0], *nodes),
    ):
        with pytest.raises(NotImplementedError, match="no image"):
            image()
    offset = jnp.array([3 * LOD, 0.0])
    with pytest.raises(TypeError, match="image"):
        jaxedith.counts(ready(live_optic()[0], detector), offset, NOISY)
    with pytest.raises(Exception, match="star on the mask"):
        jaxedith.counts(ready(design, detector, (5.0, 0.0)), offset, NOISY)
    numbers = ready(design, detector)
    empty = lambda x: x is None or (isinstance(x, dict) and not x)  # noqa: E731
    for part, what in (
        (lambda r: r.telescope.history, "a known history"),
        (lambda r: r.telescope.drift, "a wavefront that drifts"),
        (lambda r: r.telescope.unknown, "a wavefront that drifts or has unnamed"),
        (
            lambda r: r.telescope.attitude_response,
            "a wavefront that answers to the roll",
        ),
        (lambda r: r.command, "a mirror command"),
        (lambda r: r.noise, "a noise of its own"),
        (lambda r: r.instrument.camera, "a camera"),
        (lambda r: r.instrument.pose, "a displaced detector"),
    ):
        # What it holds does not matter: numbers have no place for any of them.
        more = eqx.tree_at(part, numbers, {"a": 1.0}, is_leaf=empty)
        with pytest.raises(ValueError, match=f"cannot follow {what}"):
            jaxedith.counts(more, offset, NOISY)
    # A place that is no number is not the star, also where the numbers hold on it.
    inner = eqx.tree_at(lambda r: r.instrument.optics.iwa_lod, numbers, jnp.zeros(()))
    for where, x, more in ((numbers, 11 * LOD, 0), (inner, jnp.nan, NONFINITE)):
        far = jaxedith.counts(where, jnp.array([x, 0.0]), NOISY)
        assert far.status == OUT_OF_CALIBRATION_DOMAIN | more
        assert jnp.isnan(far.visit_time_s(jnp.ones(2), 7.0))


@pytest.mark.parametrize(
    "spread",
    [
        {
            "response": ChargeResponse(4.0, max_sigma_um=4.0),
            "pixel_pitch_um": (10.0, 10.0),
        },
        {"ipc": InterpixelCapacitance([[0, 0.01, 0], [0.01, 0, 0.01], [0, 0.01, 0]])},
    ],
    ids=["diffusion", "coupling"],
)
def test_a_detector_that_spreads_charge_is_marked(spread):
    """Fails if an answer hides that the planet's charge leaves the core.

    Of a planet at 3 lambda/D the core gets 0.225 of the light, and 0.4 at the best
    place.
    """
    _, detector = live_optic()
    design = jaxedith.PublishedCoronagraph(**NUMBERS, core_contrast=1e-10)
    place = jnp.array([3 * LOD, 0.0])
    sharp = jaxedith.counts(ready(design, detector), place, NOISY)
    blurred = live_optic(**spread)[1]
    marked = jaxedith.counts(ready(design, blurred), place, NOISY)
    assert sharp.status == 0 and marked.status == BLUR_LEFT_OUT
    np.testing.assert_allclose(marked.background, sharp.background, rtol=1e-12)
    np.testing.assert_allclose(sharp.passed, 0.225 / 0.4, rtol=1e-12)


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


@pytest.mark.parametrize("kind", ["field_sources", "field_galaxies"])
def test_what_stands_behind_the_target_marks_every_planet(kind):
    """Fails if light that has no place in published numbers is left out in silence.

    The wings of a star can outshine a planet far from it, so the distance does not
    matter. The numbers stay those of the scene without it, and stay usable. One star
    beside an empty slot is enough, and two empty slots mark nothing.
    """
    one = case()
    ready, place = one.ready(50.0), jnp.array([one.separation_arcsec, 0.0])
    parts = dict(east_arcsec=[3.0, 4.0], north_arcsec=[0.0, 0.0])
    parts["spectra"] = [FlatStar(1e3), FlatStar(1e3)]
    if kind == "field_sources":
        behind = FieldSources.from_sources(**parts)
    else:
        behind = FieldGalaxies.from_galaxies(half_light_radius_arcsec=0.2, **parts)
    behind = eqx.tree_at(lambda b: b.valid, behind, jnp.array([True, False]))
    frame = replace(
        ready.scene.sky_frame,
        ra_deg=0.0,
        dec_deg=0.0,
        pm_east_mas_per_yr=0.0,
        pm_north_mas_per_yr=0.0,
    )
    before = jaxedith.counts(ready, place, NOISY)
    ready = eqx.tree_at(
        lambda r: (
            r.scene.dynamics.frame,
            getattr(r.scene, kind),
            r.telescope.observer,
        ),
        ready,
        (frame, behind, FixedObserver(jnp.zeros(3))),
        is_leaf=lambda x: x is None,
    )
    here = jaxedith.counts(ready, place, NOISY)
    assert here.status == before.status | SOURCE_LEFT_OUT
    assert not is_unknown(here.status)
    np.testing.assert_allclose(here.background, before.background, rtol=1e-12)
    dark = eqx.tree_at(
        lambda r: getattr(r.scene, kind).valid, ready, jnp.zeros(2, bool)
    )
    assert jaxedith.counts(dark, place, NOISY).status == before.status
