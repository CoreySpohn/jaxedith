"""Aperture rates read the scene's node rows: a rough star is integrated, not sampled.

The truths are band integrals computed independently of the operator that
reduces the tabulated star: Gauss-Legendre points on every cell between the
table knots, with the star and the planet table read through their own point
interpolants. The star is a synthetic line-rich table (80 absorption lines
0.15 to 0.50 nm wide, up to 90 percent deep, on 0.1 nm knots), so four nodes
per band cannot see the lines: a point sample is wrong by percent. The
instrument response is a cubic in wavelength, the highest degree a four-node
piece integrates exactly, so a wrong distribution of the source over the nodes
shows, which a flat response would not.
"""

import warnings

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import jaxtyping
import numpy as np
import optixstuff as ox
import pytest
from hwoutils.conversions import arcsec_to_rad, lambda_d_to_arcsec
from hwoutils.epoch import Epoch
from hwoutils.leaves import canonical
from hwoutils.numerics import sum_roundoff
from hwoutils.provenance import StampMismatchError, UnverifiedWarning
from hwoutils.testing import ulps
from numpy.polynomial.legendre import leggauss
from optixstuff import (
    IdealDetector,
    Instrument,
    Observatory,
    Quadrature,
    SimplePupil,
    Telescope,
)
from optixstuff.optical_elements import AbstractUniformElement
from optixstuff.spectral import Band, Resolution
from skyscapes.disk.base import AbstractDisk
from skyscapes.physical_model import LambertianPhysicalModel, TimeSeriesPhysicalModel
from skyscapes.scene import FlatStar, Planet, Scene, Star, check_sources
from test_rates import (
    AREA,
    AREA_M2,
    DENSITY,
    DIAMETER_M,
    DIST_PC,
    SKY,
    TAU,
    _curves,
)

import jaxedith

BANDS = (Band(500.0, 555.0), Band(735.0, 785.0))
# The caller is this file; under the suite's typechecking import hook the public
# function is wrapped, and the wrapper is the frame that calls it.
_CALLER_FILES = (__file__, jaxtyping._decorator.__file__)
KNOTS_NM = np.arange(400.0, 900.0001, 0.1)
PLANET_NM = np.arange(300.0, 900.0001, 1.0)
DISK_RATIO = 4e-9


class _CubicThroughput(AbstractUniformElement):
    """A throughput that is a cubic in wavelength, degree Q - 1 of a four-node piece."""

    def get_throughput(self, wavelength_nm):
        """Return the cubic at ``wavelength_nm``."""
        u = (jnp.asarray(wavelength_nm) - 650.0) / 200.0
        return 0.5 * (1.0 + 0.3 * u - 0.2 * u**2 + 0.1 * u**3)

    def spectral_breaks_nm(self):
        """Declare no breaks."""
        return np.zeros(0)


class _WideInstrument(Instrument):
    """An instrument that declares a response field, as a coronagraph camera does."""

    def spectral_field_lod(self, band, *, selected):
        """Return the half-diagonal of a 128-pixel detector at 0.25 lambda/D."""
        return 22.6


class _StarRelativeDisk(AbstractDisk):
    """A disk whose radiance is a fixed multiple of the host star's flux density."""

    ratio: float
    flux_scale: float = 1.0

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
        """Return ``ratio`` times the star's flux density, wavelength axes first."""
        wave = jnp.asarray(wavelength_nm)
        sky = jnp.broadcast_shapes(jnp.shape(east_arcsec), jnp.shape(north_arcsec))
        flux = star.photon_flux_density(wave, time_d, dist_pc=dist_pc)
        return self.ratio * flux.reshape(wave.shape + (1,) * len(sky)) * jnp.ones(sky)


def _line_star(flux_scale=1.0):
    """A flat-continuum star with 80 narrow, deep lines, linearly interpolated.

    A second epoch at 100 days is 30 percent brighter in a slow wavelength
    ripple, so a read at the wrong time shows.
    """
    rng = np.random.default_rng(11)
    flux = np.full(KNOTS_NM.size, 3000.0)
    for centre, width, depth in zip(
        rng.uniform(400.0, 900.0, 80),
        rng.uniform(0.15, 0.50, 80),
        rng.uniform(0.3, 0.9, 80),
        strict=True,
    ):
        flux *= 1.0 - depth * np.exp(-0.5 * ((KNOTS_NM - centre) / width) ** 2)
    return Star(
        wavelengths_nm=jnp.asarray(KNOTS_NM),
        times_d=jnp.array([0.0, 100.0]),
        flux_density_jy=jnp.stack(
            [flux, flux * (1.0 + 0.3 * np.cos(KNOTS_NM / 37.0))], axis=1
        ),
        interpolation_method="linear",
        flux_scale=flux_scale,
    )


def _contrast(nm):
    """An albedo-like contrast table with a 50 nm absorption band in each band."""
    bump = lambda c: np.clip(1 - np.abs(nm - c) / 25.0, 0, None)  # noqa: E731
    return 3e-10 * (1 - 0.7 * bump(527.0) - 0.7 * bump(760.0))


def _scene(star=None, *, disk=False):
    model = TimeSeriesPhysicalModel(
        PLANET_NM, np.zeros(1), _contrast(PLANET_NM)[None, :, None]
    )
    return Scene.from_classical(
        _line_star() if star is None else star,
        (Planet(jnp.ones(1), model),),
        star_mass_Msun=1.0,
        planet_mass_Msun=0.0,
        dist_pc=DIST_PC,
        epoch=Epoch(2451545.0),
        ra_deg=100.0,
        dec_deg=-20.0,
        a_AU=jnp.array([1.0]),
        e=0.0,
        W_rad=0.0,
        i_rad=0.5,
        w_rad=0.0,
        M0_rad=0.3,
        disk=_StarRelativeDisk(DISK_RATIO) if disk else None,
    )


def _instrument(cls=Instrument):
    pupil = SimplePupil(circumscribed_diameter_m=DIAMETER_M, collecting_area_m2=AREA_M2)
    configuration = cls(
        "imager",
        attenuating_elements=(_CubicThroughput(),),
        detector=IdealDetector(pixel_scale_arcsec=0.01, shape=(8, 8)),
    )
    return Observatory(Telescope(pupil), (configuration,)).select("imager")


def _build(scene, instrument=None):
    """The documented curves-route build: ``field_lod=0``, instrument as a break."""
    instrument = _instrument() if instrument is None else instrument
    models = [m for m in (instrument, scene.local_zodi, scene.disk) if m is not None]
    quadrature = Quadrature.build(BANDS, *models, field_lod=0)
    return quadrature, Resolution.build(quadrature, *scene.spectral_tables())


def _cells(band, *grids, n=4):
    """Gauss points and weights, n per cell between the grid knots inside the band."""
    inner = [g[(g > band.low_nm) & (g < band.high_nm)] for g in grids]
    edges = np.union1d(np.concatenate([[band.low_nm, band.high_nm], *inner]), [])
    x, w = leggauss(n)
    length = np.diff(edges)[:, None]
    return (edges[:-1, None] + length * (x + 1) / 2).ravel(), (length * w / 2).ravel()


def _star_at(star, x):
    return np.asarray(
        star.photon_flux_density(jnp.asarray(x), jnp.zeros(()), dist_pc=DIST_PC)
    )


def _truth(scene, instrument, band, weight):
    """Band integral of ``weight(x)`` times the area, the response and the star."""
    x, w = _cells(band, KNOTS_NM, PLANET_NM)
    area = np.asarray(instrument.effective_area_m2(jnp.asarray(x)))
    return np.sum(w * area * _star_at(scene.star, x) * weight(x))


def _read(scene, instrument, times=(0.0,)):
    quadrature, resolution = _build(scene, instrument)
    return quadrature, jaxedith.scene_rates(
        _curves(),
        scene,
        instrument,
        quadrature,
        jnp.asarray(times),
        resolution=resolution,
    )


@vv.case("aperture-photon-budget", "code-verification", basis="floating-point")
def test_scene_rates_integrate_a_line_rich_star_and_an_absorbing_planet():
    """Fails if a rate samples the star at the nodes, or the planet's table through it.

    Truth: eight-fold Gauss points on every cell between the star and planet
    knots, the star through its own interpolant, the contrast table through
    ``numpy.interp``, the cubic response through the instrument, times the
    constant curve value at the band centre (and, for the exozodi, the
    aperture solid angle of the curves). Frozen tolerance 1e-4 relative; the
    rule is exact on each cell, so the measured error is floating point
    (6e-16). Measured on this fixture, a point-sampled star misses star
    leakage and exozodi by 1.4e-2 and 5.6e-2 (the two bands), a point-sampled
    contrast by 3.1e-2 and 2.3e-2, and both together miss the planet by
    7.4e-2 and 8.9e-2.
    """
    scene, instrument = _scene(disk=True), _instrument()
    quadrature, record = _read(scene, instrument)
    assert record.planet.shape == (2, 4, 1, 1)
    for index, band in enumerate(BANDS):
        lod_arcsec = float(lambda_d_to_arcsec(1.0, band.center_nm, DIAMETER_M))
        solid_angle = AREA * float(arcsec_to_rad(lod_arcsec)) ** 2
        planet = _truth(
            scene,
            instrument,
            band,
            lambda x: np.interp(x, PLANET_NM, _contrast(PLANET_NM)) * TAU,
        )
        leakage = _truth(scene, instrument, band, lambda x: DENSITY * AREA)
        disk = DISK_RATIO * SKY * solid_angle
        exozodi = _truth(scene, instrument, band, lambda x, disk=disk: disk + 0 * x)
        for name, truth in (
            ("planet", planet),
            ("star_leakage", leakage),
            ("exozodi", exozodi),
        ):
            got = quadrature.integrate(getattr(record, name)[:, :, 0, 0])[index]
            np.testing.assert_allclose(got, truth, rtol=1e-4, err_msg=name)


@vv.case("aperture-photon-budget", "code-verification", basis="exact-algebra")
def test_rates_reads_the_node_rows_and_not_the_scene_star():
    """Fails if ``rates`` evaluates a spectrum itself instead of reading ``sources``.

    The rows come from a scene whose star is scaled by 2 and carry the digests
    of the unscaled scene, so the pair verifies; the call is made with the
    unscaled scene. Star leakage and the star-relative exozodi follow the rows,
    and so does the planet, which is the star row times the contrast argument.
    Each doubles exactly. Basis: products of float64 scalars, rtol 1e-12.
    """
    base, scaled = _scene(disk=True), _scene(_line_star(2.0), disk=True)
    instrument = _instrument()
    quadrature, resolution = _build(base, instrument)
    args = (_curves(), base, instrument, quadrature, 0.03, 0.04, 3e-10)
    rows = base.sources(quadrature, resolution, 0.0)
    own = scaled.sources(quadrature, resolution, 0.0)
    doubled = eqx.tree_at(lambda r: r.scene_digests, own, rows.scene_digests)
    assert check_sources(doubled, base, quadrature) == ()

    def read(rows):
        return jaxedith.rates(rows, *args[:-1], contrast=args[-1])

    once, twice = read(rows), read(doubled)
    for name, factor in (("star_leakage", 2.0), ("exozodi", 2.0), ("planet", 2.0)):
        np.testing.assert_allclose(
            getattr(twice, name), factor * getattr(once, name), rtol=1e-12
        )


@vv.case("aperture-photon-budget", "code-verification", basis="exact-algebra")
def test_rates_refuse_rows_of_another_scene_or_another_quadrature():
    """Fails if rows built for another star, or another band rule, are read.

    A quadrature with the node count of the first and a different band passes
    the shape check, and a scene with a star of another scale passes it too;
    both must raise ``hwoutils.provenance.StampMismatchError`` naming the fact.
    The disk and the planets are read live and are not stamped, so a scene with
    another disk reads. Exact: the refusals and the equality of the allowed read.
    """
    base = _scene(disk=True)
    instrument = _instrument()
    quadrature, resolution = _build(base, instrument)
    rows = base.sources(quadrature, resolution, 0.0)
    args = (_curves(), base, instrument, quadrature, 0.03, 0.04)
    want = jaxedith.rates(rows, *args, contrast=3e-10)

    shifted = Quadrature.build(
        (Band(500.0, 555.0), Band(735.0, 790.0)), *[instrument], field_lod=0
    )
    assert shifted.nodes_nm.shape == quadrature.nodes_nm.shape
    with pytest.raises(StampMismatchError, match=r"layout|quadrature"):
        jaxedith.rates(
            rows, _curves(), base, instrument, shifted, 0.03, 0.04, contrast=3e-10
        )
    swapped = _scene(_line_star(2.0), disk=True)
    with pytest.raises(StampMismatchError, match=r"scene\.star"):
        jaxedith.rates(rows, _curves(), swapped, *args[2:], contrast=3e-10)
    for function, extra in (
        (jaxedith.planet_snr, dict(time_s=10.0)),
        (jaxedith.planet_exposure_time, dict(target_snr=5.0)),
    ):
        with pytest.raises(StampMismatchError, match=r"scene\.star"):
            function(
                rows,
                _curves(),
                swapped,
                *args[2:],
                3e-10,
                frame_time_s=100.0,
                post_processing=ox.PostProcessing(background_variance_factor=1.0),
                **extra,
            )
    other_disk = _scene(disk=False)
    got = jaxedith.rates(rows, args[0], other_disk, *args[2:], contrast=3e-10)
    np.testing.assert_array_equal(got.star_leakage, want.star_leakage)


@vv.case("aperture-photon-budget", "code-verification", basis="exact-algebra")
def test_rows_built_under_jit_read_with_one_warning_and_strict_runs_refuse_them():
    """Fails if unverified rows read silently, warn twice or ignore the strict filter.

    Rows built inside ``jax.jit`` have no digest of the scene, so the read on
    concrete inputs emits one ``UnverifiedWarning`` naming the scene labels and
    returns the same rates as verified rows. ``check_sources`` itself never
    warns. A strict filter turns the warning into an error; a traced read stays
    silent. Exact: counts and equality.
    """
    base = _scene()
    instrument = _instrument()
    quadrature, resolution = _build(base, instrument)
    verified = base.sources(quadrature, resolution, 0.0)
    built = jax.jit(lambda s: s.sources(quadrature, resolution, 0.0))(base)
    args = (_curves(), base, instrument, quadrature, 0.03, 0.04)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert check_sources(built, base, quadrature) == (
            "scene.dynamics.frame",
            "scene.star",
        )
        got = jaxedith.rates(verified, *args, contrast=3e-10)
    with pytest.warns(UnverifiedWarning, match=r"scene\.star") as seen:
        again = jaxedith.rates(built, *args, contrast=3e-10)
    assert len(seen) == 1
    # The warning blames the caller, never jaxedith's own frames.
    assert seen[0].filename in _CALLER_FILES
    np.testing.assert_array_equal(again.planet, got.planet)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UnverifiedWarning)
        with pytest.raises(UnverifiedWarning):
            jaxedith.rates(built, *args, contrast=3e-10)
        jax.jit(lambda r: jaxedith.rates(r, *args, contrast=3e-10).planet)(built)


@vv.case("aperture-photon-budget", "code-verification", basis="exact-algebra")
def test_scene_rates_reads_the_sources_once_for_all_planets_and_times(monkeypatch):
    """Fails if the sources are recomputed inside the map over planets and times.

    ``Scene.sources`` is called exactly once, with the whole time vector and no
    batch dimension added by a map; a call inside the mapped read would see a
    single time. Exact counts.
    """
    seen = []
    original = Scene.sources

    def counting(self, quadrature, resolution, time_d, **kwargs):
        seen.append(jnp.shape(time_d))
        return original(self, quadrature, resolution, time_d, **kwargs)

    monkeypatch.setattr(Scene, "sources", counting)
    scene, instrument = _scene(), _instrument()
    _read(scene, instrument, times=(0.0, 10.0, 20.0))
    assert seen == [(3,)]


@vv.case("aperture-photon-budget", "code-verification", basis="exact-algebra")
def test_scene_rates_equal_the_per_time_rates_and_run_under_jit_and_grad():
    """Fails if a time of ``scene_rates`` reads another time's rows, or a trace breaks.

    Three times, a star that varies in time through its scale at the node rows:
    each time of the vmapped read equals ``rates`` fed ``sources`` of that time
    alone. Allow 16 rounding operations for the temporal interpolation,
    cubic throughput and aperture products, plus the pairwise-sum depths
    of the star and contrast table reductions on each path. The derivative
    with respect to the star's scale equals the rate because the planet
    signal is linear in that scale. That comparison allows eight products
    and the pairwise sum of eight band/node rates on both paths.
    """
    scene, instrument = _scene(disk=True), _instrument()
    quadrature, resolution = _build(scene, instrument)
    times = jnp.array([0.0, 40.0, 90.0])
    got = jax.jit(
        lambda t: jaxedith.scene_rates(
            _curves(),
            scene,
            instrument,
            quadrature,
            t,
            resolution=resolution,
        )
    )(times)
    sources = scene.sources(quadrature, resolution, times)
    east, north = scene.positions(times)
    rtol = float(
        ulps(16, 1.0)
        + 2 * (sum_roundoff(1.0, KNOTS_NM.size) + sum_roundoff(1.0, PLANET_NM.size))
    )
    for t in range(3):
        want = jaxedith.rates(
            scene.sources(quadrature, resolution, times[t]),
            _curves(),
            scene,
            instrument,
            quadrature,
            east[0, t],
            north[0, t],
            contrast=sources.contrast[:, :, 0, t],
        )
        for name in ("planet", "star_leakage", "exozodi"):
            np.testing.assert_allclose(
                getattr(got, name)[:, :, 0, t], getattr(want, name), rtol=rtol
            )

    def total(scale):
        tuned = eqx.tree_at(lambda s: s.star.flux_scale, scene, scale)
        return jaxedith.scene_rates(
            _curves(),
            tuned,
            instrument,
            quadrature,
            times[:1],
            resolution=resolution,
        ).planet.sum()

    scale = jnp.asarray(1.0)
    gradient_rtol = float(
        ulps(8, scale) + 2 * sum_roundoff(scale, quadrature.nodes_nm.size)
    )
    np.testing.assert_allclose(jax.grad(total)(scale), total(scale), rtol=gradient_rtol)


@vv.case("aperture-photon-budget", "code-verification", basis="exact-algebra")
def test_the_curves_route_build_keeps_the_nodes_of_the_order():
    """Fails if the documented curves-route build lets the response add nodes.

    An instrument that declares a 22.6 lambda/D field, passed as a break
    model, with ``field_lod=0`` gives every band exactly the nodes of a build
    that has no field, here four each. The same build with the field left to
    the instrument must have more, which keeps this test from passing for a
    build that ignores the argument. Exact counts.
    """
    instrument = _instrument(_WideInstrument)
    flat = Quadrature.build(BANDS, order=4)
    curves = Quadrature.build(BANDS, instrument, order=4, field_lod=0)
    declared = Quadrature.build(BANDS, instrument, order=4, field_lod=None)
    plain = Quadrature.build(BANDS, _instrument(), order=4, field_lod=None)
    assert instrument.spectral_field_lod(BANDS[0]) == 22.6
    assert curves.nodes_nm.shape == flat.nodes_nm.shape == (2, 4)
    np.testing.assert_array_equal(curves.nodes_nm, flat.nodes_nm)
    assert declared.nodes_nm.shape[1] > plain.nodes_nm.shape[1] >= 4


@vv.case("aperture-photon-budget", "code-verification", basis="exact-algebra")
def test_rates_refuse_sources_of_another_layout():
    """Fails if ``rates`` accepts rows for another quadrature or several times.

    The rows must be those of one time on this quadrature; a mismatch would
    contract the wrong nodes silently. Exact: the call raises before any read.
    """
    scene, instrument = _scene(), _instrument()
    quadrature, resolution = _build(scene, instrument)
    other = Quadrature.build(BANDS[:1], instrument, field_lod=0)
    several = scene.sources(quadrature, resolution, jnp.array([0.0, 1.0]))
    wrong = scene.sources(other, Resolution.build(other, *scene.spectral_tables()), 0.0)
    for rows in (several, wrong):
        with pytest.raises(ValueError, match="sources hold star rows"):
            jaxedith.rates(
                rows,
                _curves(),
                scene,
                instrument,
                quadrature,
                0.03,
                0.04,
                contrast=3e-10,
            )


@vv.case("aperture-photon-budget", "code-verification", basis="exact-algebra")
def test_every_public_read_blames_its_caller_for_an_unverified_warning():
    """Fails if a refactor adds a frame between a public read and its warning.

    Exact: the warning of ``rates``, ``planet_snr`` and ``planet_exposure_time``
    points at this file, the caller (or the typechecking wrapper that calls the
    function under the suite's import hook), and never at jaxedith.
    """
    base = _scene()
    instrument = _instrument()
    quadrature, resolution = _build(base, instrument)
    built = jax.jit(lambda s: s.sources(quadrature, resolution, 0.0))(base)
    args = (_curves(), base, instrument, quadrature, 0.03, 0.04)
    more = dict(
        frame_time_s=100.0,
        post_processing=ox.PostProcessing(background_variance_factor=1.0),
    )
    calls = (
        lambda: jaxedith.rates(built, *args, contrast=3e-10),
        lambda: jaxedith.planet_snr(built, *args, 3e-10, time_s=10.0, **more),
        lambda: jaxedith.planet_exposure_time(
            built, *args, 3e-10, target_snr=5.0, **more
        ),
    )
    for call in calls:
        with pytest.warns(UnverifiedWarning) as seen:
            call()
        assert len(seen) == 1 and seen[0].filename in _CALLER_FILES


def _untabulated_scene():
    """A scene with no tabulated source, which a hand-made rule can serve."""
    return Scene.from_classical(
        FlatStar(flux_phot_per_nm_m2=3000.0),
        (Planet(jnp.ones(1), LambertianPhysicalModel(jnp.array([0.3]))),),
        star_mass_Msun=1.0,
        planet_mass_Msun=0.0,
        dist_pc=DIST_PC,
        epoch=Epoch(2451545.0),
        ra_deg=100.0,
        dec_deg=-20.0,
        a_AU=jnp.array([1.0]),
        e=0.0,
        W_rad=0.0,
        i_rad=0.5,
        w_rad=0.0,
        M0_rad=0.3,
    )


@vv.case("aperture-photon-budget", "code-verification", basis="exact-algebra")
def test_a_hand_made_monochromatic_rule_reads_without_a_warning():
    """Fails if a rule with no pieces makes every read warn.

    A hand-made rule has no layout, a known absence, so its record verifies in
    full: under the strict filter ``rates`` on ``Quadrature.monochromatic(550)``
    sources reads and returns finite rates.
    """
    base = _untabulated_scene()
    instrument = _instrument()
    rule = Quadrature.monochromatic(550.0)
    sources = base.sources(rule, Resolution(), 0.0)
    assert check_sources(sources, base, rule) == ()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = jaxedith.rates(
            sources, _curves(), base, instrument, rule, 0.03, 0.04, contrast=3e-10
        )
    assert np.isfinite(np.asarray(got.planet)).all()


@vv.case("aperture-photon-budget", "code-verification", basis="exact-algebra")
def test_rates_refuse_a_record_narrowed_after_the_build_and_say_to_rebuild(precision):
    """Fails if a float32 scene is read beside a float64 record, or the refusal
    does not say to rebuild.

    Stamps are bitwise digests of what the record was built from, so narrowing an
    owner after the build is refused; the message names the remedy.
    """
    if np.dtype(precision) != np.float64:
        pytest.skip("narrowing needs a float64 record to start from")
    base = _untabulated_scene()
    instrument = _instrument()
    rule = Quadrature.monochromatic(550.0)
    sources = base.sources(rule, Resolution(), 0.0)
    narrowed = canonical(base, precision="float32")
    with pytest.raises(StampMismatchError, match=r"rebuild the record"):
        jaxedith.rates(
            sources, _curves(), narrowed, instrument, rule, 0.03, 0.04, contrast=3e-10
        )
