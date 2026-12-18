"""Analytic aperture rates: each term against the scalar formulas, and contracts."""

import ast
import inspect
import pathlib
import warnings

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import optixstuff as ox
import pytest
from hwoutils.constants import Rsun2m, rad2arcsec
from hwoutils.conversions import arcsec_to_rad, lambda_d_to_arcsec
from hwoutils.epoch import Epoch
from hwoutils.provenance import UnverifiedWarning
from hwoutils.testing import precision_pair, ulps
from optixstuff import (
    ConstantThroughput,
    IdealDetector,
    PerformanceCurves,
    Quadrature,
    SampledProfile,
    SimplePupil,
)
from optixstuff.apertures import Circular
from optixstuff.grids import Frame
from optixstuff.optical_elements import AbstractUniformElement
from optixstuff.spectral import Band, Resolution
from reference.primitives import (
    exozodi_rate,
    planet_rate,
    stellar_leakage_rate,
    thermal_rate,
    zodi_rate,
)
from reference.scalar_case import ConstantDisk
from skyscapes import AYOZodi
from skyscapes.disk import AYOExozodi
from skyscapes.physical_model import BlackbodyPhysicalModel, GridPhysicalModel
from skyscapes.scene import (
    BlackbodyStar,
    FieldGalaxies,
    FieldSources,
    FlatStar,
    Planet,
    Scene,
)

import jaxedith
from jaxedith import analytic

DIAMETER_M = 6.0
AREA_M2 = 28.0
OPTICS = 0.4
FLUX = 1e6
BAND = Band(500.0, 600.0)
EAST, NORTH = 0.03, 0.04
DIST_PC = 10.0
CONTRAST = 3e-10
# Distinct mean and squared-weight moments.
TAU, TAU2 = 0.3, 0.22
AREA, AREA2 = 1.5, 1.1
DENSITY, DENSITY2 = 2e-11, 1.4e-11
SKY = 0.5


def _frame():
    return Frame(550.0, DIAMETER_M, "circumscribed")


def _curves(frame=None, throughput=(TAU, TAU), extent=15.0, last=20.0, *, sky=SKY):
    """Constant curves on a two-point axis; the throughput may vary with separation."""
    flat = lambda value: np.array([value, value])  # noqa: E731
    frame = _frame() if frame is None else frame
    return PerformanceCurves(
        np.array([0.0, last]),
        frame,
        Circular(0.7),
        np.array(throughput),
        flat(AREA),
        flat(1e-10),
        flat(DENSITY),
        flat(1e-9),
        1.0,
        extent,
        throughput_variance=flat(TAU2),
        core_area_variance_lod2=flat(AREA2),
        leakage_fraction_variance=flat(1e-10),
        leakage_density_variance_lod2=flat(DENSITY2),
        uniform_sky=None if sky is None else _sky(frame, sky),
    )


def _sky(frame, transmission=SKY):
    return SampledProfile(
        np.array([0.0, 20.0]),
        np.full(2, transmission),
        quantity="uniform_sky_response",
        frame=frame,
        interpolation="linear",
    )


def _scene(*, disk=True, zodi=True, diameter_arcsec=0.0):
    wavelengths = jnp.array([300.0, 900.0])
    model = GridPhysicalModel(
        wavelengths,
        jnp.array([0.0, 180.0]),
        jnp.full((1, 2, 2), 1e-10),
    )
    return Scene.from_classical(
        FlatStar(flux_phot_per_nm_m2=FLUX, fixed_diameter_arcsec=diameter_arcsec),
        (Planet(jnp.ones(1), model),),
        star_mass_Msun=1.0,
        planet_mass_Msun=3e-6,
        dist_pc=DIST_PC,
        epoch=Epoch(2451545.0),
        ra_deg=100.0,
        dec_deg=-20.0,
        a_AU=jnp.array([1.0]),
        e=0.0,
        W_rad=0.0,
        i_rad=0.0,
        w_rad=0.0,
        M0_rad=0.0,
        disk=AYOExozodi(level_zodis=3.0) if disk else None,
        local_zodi=AYOZodi() if zodi else None,
    )


def _selected(
    pupil, elements, detector, *, telescope_elements=(), name="imager", **kwargs
):
    """One-configuration observatory view with the released test layout."""
    observatory = ox.Observatory(
        ox.Telescope(pupil, attenuating_elements=telescope_elements),
        (
            ox.Instrument(
                name,
                attenuating_elements=elements,
                detector=detector,
                **kwargs,
            ),
        ),
    )
    return observatory.select(name)


def _instrument(diameter=DIAMETER_M, area=AREA_M2, **kwargs):
    return _selected(
        SimplePupil(circumscribed_diameter_m=diameter, collecting_area_m2=area),
        (ConstantThroughput(OPTICS),),
        IdealDetector(pixel_scale_arcsec=0.01, shape=(8, 8)),
        **kwargs,
    )


def _quadrature(bands=(BAND,)):
    return Quadrature.build(bands, order=1)


def _quadrature_for(band, order):
    return Quadrature.build((band,), order=order)


def _resolution(scene, quadrature):
    """Operators for the scene's tables on the quadrature, built on the host."""
    return Resolution.build(quadrature, *scene.spectral_tables())


def _sources(scene, quadrature, time_d=0.0):
    """The scene's node-effective sources at one time."""
    return scene.sources(quadrature, _resolution(scene, quadrature), time_d)


def _read(curves=None, scene=None, instrument=None, quadrature=None, **kwargs):
    quadrature = _quadrature() if quadrature is None else quadrature
    scene = _scene() if scene is None else scene
    arguments = dict(east_arcsec=EAST, north_arcsec=NORTH, contrast=CONTRAST)
    arguments.update(kwargs)
    return jaxedith.rates(
        _sources(scene, quadrature),
        _curves() if curves is None else curves,
        scene,
        _instrument() if instrument is None else instrument,
        quadrature,
        arguments.pop("east_arcsec"),
        arguments.pop("north_arcsec"),
        contrast=arguments.pop("contrast"),
    )


@pytest.mark.float64_only(reason="mixed float32 and float64 require x64")
def test_direct_rates_constructor_respects_caller_promotion():
    """Fails if the diagnostic relaxes strict promotion outside jaxedith."""
    planet = jnp.ones(1, jnp.float32)
    pixels = jnp.ones(1, jnp.float64)
    with jax.numpy_dtype_promotion("strict"):
        with pytest.raises(jax.dtypes.TypePromotionError):
            ox.Rates((BAND,), "electron", planet=planet, n_pix=pixels)


def test_strict_dtypes_checks_only_owned_arithmetic(pytestconfig, monkeypatch):
    """Fails if the diagnostic misses a mixed sum or checks it inside a curve."""
    strict = pytestconfig.getoption("--strict-dtypes")
    curves = _curves()
    terms = analytic._terms
    by_diameter = PerformanceCurves._evaluate_by_diameter
    visited = set()

    def mixed():
        return jnp.int32(1) + jnp.float32(2)

    # Probe inside evaluate so its promotion wrapper stays in place.
    def curve(*args, **kwargs):
        assert mixed() == 3
        visited.add("curve")
        return by_diameter(*args, **kwargs)

    def owned(*args, **kwargs):
        visited.add("terms")
        assert mixed() == 3
        assert not strict, "strict promotion accepted the mixed sum in _terms"
        return terms(*args, **kwargs)

    monkeypatch.setattr(PerformanceCurves, "_evaluate_by_diameter", curve)
    monkeypatch.setattr(analytic, "_terms", owned)
    with jax.numpy_dtype_promotion("standard"):
        if strict:
            with pytest.raises(jax.dtypes.TypePromotionError):
                _read(curves)
        else:
            _read(curves)
        assert visited == {"curve", "terms"}
        assert mixed() == 3

    # A leaked read context would relax this direct call after the exception.
    with jax.numpy_dtype_promotion("strict"):
        with pytest.raises(jax.dtypes.TypePromotionError):
            curves.evaluate("leakage_density_lod2", 1.0)


def _scalar_expectations():
    """Every term of the first band from the scalar formulas, in photons/s."""
    quadrature = _quadrature()
    node = quadrature.nodes_nm[0, 0]
    width = float(quadrature.weights()[0, 0])
    scene = _scene()
    lod_arcsec = float(lambda_d_to_arcsec(1.0, BAND.center_nm, DIAMETER_M))
    separation = np.hypot(EAST, NORTH)
    zodi_ratio = float(scene.local_zodi.photon_radiance(node, scene.sky_frame, 0.0))
    disk = float(scene.photon_radiance_at(node, 0.0, EAST, NORTH))
    sr = float(arcsec_to_rad(1.0)) ** 2
    out = {}
    for name, (tau, area, density) in {
        "mean": (TAU, AREA, DENSITY),
        "variance": (TAU2, AREA2, DENSITY2),
    }.items():
        common = (AREA_M2, OPTICS)
        out[name] = dict(
            planet=planet_rate(FLUX, 1.0, CONTRAST, *common, tau, width, 1),
            star_leakage=stellar_leakage_rate(
                FLUX, 1.0, *common, width, 1, area, density
            ),
            local_zodi=zodi_rate(
                1.0, zodi_ratio * sr, lod_arcsec, SKY, *common, width, 1, area
            ),
            exozodi=exozodi_rate(
                1.0,
                disk * sr * (DIST_PC * separation) ** 2,
                lod_arcsec,
                SKY,
                *common,
                width,
                1,
                area,
                DIST_PC,
                separation,
            ),
            n_pix=area * lod_arcsec**2 / 0.01**2,
        )
    return out


def _scaled(scene, **scales):
    """The scene with ``flux_scale`` set on the named sources."""
    where = dict(
        star=lambda s: s.star.flux_scale,
        zodi=lambda s: s.local_zodi.flux_scale,
        disk=lambda s: s.disk.flux_scale,
    )
    for name, value in scales.items():
        scene = eqx.tree_at(where[name], scene, jnp.asarray(value))
    return scene


def test_each_flux_scale_scales_its_own_terms_exactly():
    """Fails if a source's scale is applied twice, or reaches another source.

    Basis: the star scale multiplies the planet, the leakage and the exozodi
    (the AYO exozodi scales with its host star), the zodi scale the local zodi,
    the disk scale the exozodi, each by exactly its factor (rtol 1e-12,
    products of float64 scalars) and nothing else. The star scale reaches the
    exozodi through a magnitude round trip, so the float32 lane allows 8 ulps.
    """
    base = _read()
    terms = ("planet", "star_leakage", "local_zodi", "exozodi")
    for source, hit, factor in (
        ("star", ("planet", "star_leakage", "exozodi"), 2.0),
        ("zodi", ("local_zodi",), 3.0),
        ("disk", ("exozodi",), 5.0),
    ):
        rates = _read(scene=_scaled(_scene(), **{source: factor}))
        for name in terms:
            want = factor if name in hit else 1.0
            np.testing.assert_allclose(
                getattr(rates, name),
                want * getattr(base, name),
                rtol=max(1e-12, float(ulps(8, 1.0))),
                err_msg=f"{source} scale on {name}",
            )


def test_a_disk_hook_implementer_sees_the_scale_applied_once():
    """Fails if ``ConstantDisk`` or the base method bypasses the private hook.

    ``ConstantDisk`` implements only ``_photon_radiance_at``; the public method
    must return its radiance times ``flux_scale``, exactly.
    """
    args = (jnp.array([550.0]), 0.0, jnp.array(0.1), jnp.array(0.2))
    kwargs = dict(
        star=FlatStar(flux_phot_per_nm_m2=1.0),
        dist_pc=10.0,
        inclination_deg=0.0,
        position_angle_deg=0.0,
    )
    plain = ConstantDisk(7.0).photon_radiance_at(*args, **kwargs)
    scaled = ConstantDisk(7.0, flux_scale=3.0).photon_radiance_at(*args, **kwargs)
    np.testing.assert_array_equal(plain, 7.0)
    np.testing.assert_array_equal(scaled, 21.0)


def test_every_term_matches_the_scalar_formulas():
    """Fails if a rate departs from its AYO or pyEDITH scalar product.

    Basis: 16 rounding operations cover the constant fits, angular conversion,
    products and one-node integration on both paths. The exozodi reference
    uses the scene's disk radiance and independently checks the aperture factors.
    """
    rates = _read()
    assert rates.carrier == "photon" and rates.spectral
    assert rates.planet.shape == (1, 1) and rates.n_pix.shape == (1,)
    # Detector yield is not applied: electrons of an ideal detector are the rates
    # integrated over the band, which the reference's bandwidth factor includes.
    electrons = ox.IdealDetector(pixel_scale_arcsec=0.01, shape=(8, 8)).electrons(rates)
    expected = _scalar_expectations()
    rtol = float(ulps(16, 1.0))
    for statistic, record, electron in (
        ("mean", rates, electrons),
        ("variance", rates.variance, electrons.variance),
    ):
        for name in ("planet", "star_leakage", "local_zodi", "exozodi"):
            np.testing.assert_allclose(
                electron_value := getattr(electron, name)[0],
                expected[statistic][name],
                rtol=rtol,
                err_msg=f"{statistic} {name}",
            )
            assert np.isfinite(electron_value) and electron_value > 0
        np.testing.assert_allclose(
            record.n_pix[0], expected[statistic]["n_pix"], rtol=rtol
        )
    assert float(jnp.max(jnp.abs(rates.field_sources))) == 0.0


def _with_field(scene, name, valid):
    """The scene with one field point source or galaxy, ``valid`` as given."""
    common = dict(
        east_arcsec=[0.5],
        north_arcsec=[0.2],
        parallax_mas=[0.0],
    )
    if name == "field_sources":
        field = FieldSources.from_sources(spectra=[FlatStar(1.0)], **common)
    else:
        field = FieldGalaxies.from_galaxies(
            half_light_radius_arcsec=0.05,
            sersic_index=1.0,
            axis_ratio=1.0,
            position_angle_deg=0.0,
            spectra=[FlatStar(1.0)],
            **common,
        )
    field = eqx.tree_at(lambda f: f.valid, field, jnp.asarray([valid]))
    return eqx.tree_at(
        lambda s: getattr(s, name), scene, field, is_leaf=lambda x: x is None
    )


@pytest.mark.parametrize("name", ["field_sources", "field_galaxies"])
def test_field_light_is_refused_and_padded_slots_are_read(name):
    """Fails if the analytic rates drop a field source's or galaxy's light silently.

    Truth: the curves model no field light, so a scene with a lit slot raises
    NotImplementedError naming the component, from both ``rates`` and
    ``scene_rates``. A slot that is padded (``valid`` False) carries no light,
    so the scene reads exactly as the scene without it. No tolerance.
    """
    scene, quadrature = _scene(), _quadrature()
    lit = _with_field(scene, name, True)
    with pytest.raises(NotImplementedError, match=name):
        _read(scene=lit)
    with pytest.raises(NotImplementedError, match=name):
        jaxedith.scene_rates(
            _curves(),
            lit,
            _instrument(),
            quadrature,
            jnp.array([0.0]),
            resolution=_resolution(lit, quadrature),
        )
    padded = _read(scene=_with_field(scene, name, False))
    bare = _read(scene=scene)
    for field in ("planet", "star_leakage", "local_zodi", "exozodi", "field_sources"):
        np.testing.assert_array_equal(getattr(padded, field), getattr(bare, field))


def test_a_traced_field_mask_counts_as_lit():
    """Fails if a field mask traced under jit is read as padded, or concretized.

    Truth: under ``jax.jit`` the slot mask is a tracer, so the read cannot know the
    slot is padded and must refuse it as lit (NotImplementedError naming the
    component), not raise a concretization error. No tolerance.
    """
    scene, quadrature = _with_field(_scene(), "field_sources", False), _quadrature()
    sources = _sources(scene, quadrature)

    @jax.jit
    def read(valid):
        traced = eqx.tree_at(lambda s: s.field_sources.valid, scene, valid)
        return jaxedith.rates(
            sources,
            _curves(),
            traced,
            _instrument(),
            quadrature,
            EAST,
            NORTH,
            contrast=CONTRAST,
        ).planet

    with pytest.raises(NotImplementedError, match="field_sources"):
        read(jnp.asarray([False]))


@pytest.mark.parametrize("temperature_K", [290.0, 1500.0])
def test_thermal_matches_the_pyedith_scalar_formula(temperature_K):
    """Fails if the warm telescope's rate departs from pyEDITH calculate_CRbth.

    Basis: ``reference.primitives.thermal_rate`` (the pyEDITH product of Planck
    photon radiance, emissivity times cold transmission, collecting area
    without throughput, bandwidth and aperture solid angle) on the node of a
    one-node band, for the mean and squared-weight records. Both paths share
    the Planck factors. Allow 12 rounding operations for the angular conversion,
    area, emissivity and band products across the two paths, and the same
    allowance for rate rescaling. The system throughput and flux scale must
    not enter, so both are non-unity here.
    """
    eps = 0.638
    instrument = _instrument(
        warm_emission=ox.WarmEmission(temperature_K, eps), flux_scale=1.3
    )
    rates = _read(instrument=instrument)
    electrons = ox.IdealDetector(pixel_scale_arcsec=0.01, shape=(8, 8)).electrons(rates)
    node = float(_quadrature().nodes_nm[0, 0])
    width = float(_quadrature().weights()[0, 0])
    lod_arcsec = float(lambda_d_to_arcsec(1.0, BAND.center_nm, DIAMETER_M))
    lod_rad = float(arcsec_to_rad(lod_arcsec))
    rtol = float(ulps(12, 1.0))
    for record, area in ((electrons, AREA), (electrons.variance, AREA2)):
        expected = thermal_rate(
            node, AREA_M2, width, temperature_K, lod_rad, eps, 1, 1, area
        )
        assert expected > 0
        np.testing.assert_allclose(record.thermal[0], expected, rtol=rtol)
    others = _read()
    for name in ("planet", "star_leakage", "local_zodi", "exozodi"):
        np.testing.assert_allclose(
            getattr(rates, name), 1.3 * getattr(others, name), rtol=rtol
        )


def test_default_instrument_has_zero_thermal():
    """Fails if an instrument without a warm-emission description emits.

    Basis: exact zeros in the mean and the variance record, and in a scene read.
    """
    assert _instrument().warm_emission is None
    rates = _read()
    assert float(jnp.max(jnp.abs(rates.thermal))) == 0.0
    assert float(jnp.max(jnp.abs(rates.variance.thermal))) == 0.0
    scene_read = jaxedith.scene_rates(
        _curves(),
        _scene(),
        _instrument(),
        _quadrature(),
        jnp.array([0.0]),
        resolution=_resolution(_scene(), _quadrature()),
    )
    assert float(jnp.max(jnp.abs(scene_read.thermal))) == 0.0


def test_scene_rates_carries_thermal_to_every_planet():
    """Fails if the vmapped scene read drops or reshapes the thermal term.

    Basis: the scene read at one planet and time equals the scalar read,
    exactly the same arithmetic, so rtol 1e-12.
    """
    instrument = _instrument(warm_emission=ox.WarmEmission(290.0, 0.638))
    scene = _scene()
    read = jaxedith.scene_rates(
        _curves(),
        scene,
        instrument,
        _quadrature(),
        jnp.array([0.0]),
        resolution=_resolution(scene, _quadrature()),
    )
    east, north = scene.positions(jnp.array([0.0]))
    contrast = scene.contrasts(_quadrature().nodes_nm[0, 0], jnp.array([0.0]))
    scalar = _read(
        instrument=instrument,
        east_arcsec=east[0, 0],
        north_arcsec=north[0, 0],
        contrast=contrast[0, 0],
    )
    assert read.thermal.shape == (1, 1, 1, 1)
    assert float(read.thermal[0, 0, 0, 0]) > 0
    np.testing.assert_allclose(
        read.thermal[0, 0, 0, 0], scalar.thermal[0, 0], rtol=1e-12
    )


@pytest.mark.parametrize(
    "leaf, planet_factor, leakage_factor",
    [("star", 1.0, 2.0), ("planet", 2.0, 1.0)],
)
def test_thermal_planet_scale_is_its_own_in_the_scene_read(
    leaf, planet_factor, leakage_factor
):
    """Fails if a star's ``flux_scale`` reaches a thermal planet in a scene read.

    A 300 K blackbody planet's own flux does not depend on the host, so a star
    scale of two doubles only the leakage and a planet scale of two doubles
    only the planet, each by exactly its factor (rtol 1e-12, float64).
    """
    scene = eqx.tree_at(
        lambda s: (s.star, s.planets[0].physical_model),
        _scene(),
        (
            BlackbodyStar(5772.0, Rsun2m),
            BlackbodyPhysicalModel(teff_K=jnp.array([300.0])),
        ),
    )
    where = {
        "star": lambda s: s.star.flux_scale,
        "planet": lambda s: s.planets[0].flux_scale,
    }[leaf]

    def read(scene):
        return jaxedith.scene_rates(
            _curves(),
            scene,
            _instrument(),
            _quadrature(),
            jnp.array([0.0]),
            resolution=_resolution(scene, _quadrature()),
        )

    base = read(scene)
    scaled = read(eqx.tree_at(where, scene, jnp.full_like(where(scene), 2.0)))
    np.testing.assert_allclose(scaled.planet, planet_factor * base.planet, rtol=1e-12)
    np.testing.assert_allclose(
        scaled.star_leakage, leakage_factor * base.star_leakage, rtol=1e-12
    )


def test_missing_sources_are_zero_and_the_sky_is_required_with_them():
    """Fails if an absent disk or zodi contributes or a missing sky profile passes.

    Basis: exact zeros; the error is raised before any read.
    """
    bare = _scene(disk=False, zodi=False)
    rates = jaxedith.rates(
        _sources(bare, _quadrature()),
        _curves(sky=None),
        bare,
        _instrument(),
        _quadrature(),
        EAST,
        NORTH,
        contrast=CONTRAST,
    )
    np.testing.assert_array_equal(rates.local_zodi, 0.0)
    np.testing.assert_array_equal(rates.exozodi, 0.0)
    assert float(rates.planet[0, 0]) > 0
    scene = _scene(disk=False)
    quadrature = _quadrature((BAND, Band(735.0, 785.0)))
    curves = (_curves(), _curves(sky=None))
    with pytest.raises(ValueError, match=r"band 1 \(760\.0 nm\).*no uniform_sky"):
        jaxedith.rates(
            _sources(scene, quadrature),
            curves,
            scene,
            _instrument(),
            quadrature,
            EAST,
            NORTH,
            contrast=CONTRAST,
        )


def test_extended_sources_use_each_bands_sky_transmission():
    """Hand radiance products catch reusing the first profile.

    Basis: 12 rounding operations for the angular conversion, area and
    radiance products on both paths, including the input casts.
    """
    quadrature = _quadrature((BAND, Band(735.0, 785.0)))
    scene, instrument = _scene(), _instrument()
    transmissions = (0.2, 0.8)
    curves = tuple(_curves(sky=sky) for sky in transmissions)
    actual = _read(
        curves=curves, scene=scene, instrument=instrument, quadrature=quadrature
    )
    rtol = float(ulps(12, 1.0))
    for w, (band, sky) in enumerate(zip(quadrature.bands, transmissions, strict=True)):
        node = quadrature.nodes_nm[w, 0]
        lod_arcsec = lambda_d_to_arcsec(1.0, band.center_nm, DIAMETER_M)
        solid_angle = AREA * arcsec_to_rad(lod_arcsec) ** 2
        prefactor = AREA_M2 * OPTICS * sky * solid_angle
        zodi = scene.local_zodi.photon_radiance(node, scene.sky_frame, 0.0)
        disk = scene.photon_radiance_at(node, 0.0, EAST, NORTH)
        np.testing.assert_allclose(actual.local_zodi[w, 0], prefactor * zodi, rtol=rtol)
        np.testing.assert_allclose(actual.exozodi[w, 0], prefactor * disk, rtol=rtol)


@pytest.mark.parametrize("disk,zodi", [(True, False), (False, True), (False, False)])
@pytest.mark.parametrize("sky_start", [2.0, 4.0000004], ids=["overlap", "disjoint"])
def test_sky_profile_support_is_required_only_for_extended_sources(
    disk, zodi, sky_start
):
    """Fails if sky coverage gates bare scenes or slack bridges a gap in coverage.

    Basis: [2, 4] lies inside the aperture domain, while [4.0000004, 6]
    starts just beyond a curve ending at 4 lambda/D. A disjoint profile
    cannot support an extended-source read even within roundoff of both
    endpoints. Unsupported rates are exact zeros.
    """
    sky_end = 4.0 if sky_start == 2.0 else 6.0
    profile = SampledProfile(
        [sky_start, sky_end],
        [0.8, 0.4],
        quantity="uniform_sky_response",
        frame=_frame(),
        interpolation="linear",
    )
    last = 20.0 if sky_start == 2.0 else 4.0
    curves = eqx.tree_at(lambda c: c.uniform_sky, _curves(last=last), profile)
    scene, instrument, quadrature = (
        _scene(disk=disk, zodi=zodi),
        _instrument(),
        _quadrature(),
    )
    sources = _sources(scene, quadrature)
    lod = _frame().lod_to_arcsec(BAND.center_nm)

    def read(east):
        return jaxedith.rates(
            sources,
            curves,
            scene,
            instrument,
            quadrature,
            east,
            0.0,
            contrast=CONTRAST,
        )

    for evaluate in (read, eqx.filter_jit(read)):
        for separation in (1.0, 2.0, 4.0, 7.0):
            result = evaluate(jnp.asarray(separation * lod))
            supported = separation <= last and (
                (not disk and not zodi) or sky_start <= separation <= sky_end
            )
            np.testing.assert_array_equal(result.supported, [supported])
            np.testing.assert_array_equal(result.variance.supported, [supported])
            if supported:
                assert np.all(result.planet > 0)
                if disk:
                    assert np.all(result.exozodi > 0)
                if zodi:
                    assert np.all(result.local_zodi > 0)
            else:
                for record in (result, result.variance):
                    for name in record.component_names():
                        np.testing.assert_array_equal(getattr(record, name), 0.0)
                    np.testing.assert_array_equal(record.n_pix, 0.0)


def test_separation_is_read_at_each_band_centre():
    """Fails if a band reads another band's lambda/D, or per-band curves mix.

    Basis: throughput equal to the separation in lambda/D; the planet rate over
    its prefactor must be the angle over the band-centre lambda/D. Allow
    12 rounding operations for hypot, unit conversion, the linear curve
    read, the planet-rate product and division by the prefactor.
    """
    bands = (Band(500.0, 560.0), Band(640.0, 760.0))
    quadrature = _quadrature(bands)
    curves = _curves(throughput=(0.0, 20.0))
    rates = _read(curves=curves, quadrature=quadrature)
    separation = np.hypot(EAST, NORTH)
    prefactor = AREA_M2 * OPTICS * FLUX * CONTRAST
    centres = np.array([band.center_nm for band in bands])
    lod = lambda_d_to_arcsec(1.0, centres, DIAMETER_M)
    np.testing.assert_allclose(
        rates.planet[:, 0] / prefactor, separation / lod, rtol=float(ulps(12, 1.0))
    )
    # One record per band equals the same record repeated.
    each = _read(curves=(curves, curves), quadrature=quadrature)
    np.testing.assert_array_equal(each.planet, rates.planet)
    with pytest.raises(ValueError, match="one per band"):
        _read(curves=(curves,), quadrature=quadrature)


def test_beyond_the_data_is_zero_and_unsupported_and_a_diameter_mismatch_raises():
    """Fails if an out-of-data read looks supported or another telescope's curves pass.

    Basis: exact zero in every field and ``supported`` False once the aperture
    (separation plus the rule's radius) leaves ``data_extent_lod``, and the
    flag turning the exposure time into NaN with ``valid`` False; a read whose
    aperture ends exactly inside the extent is supported. A 5 percent diameter
    change is far outside the 1e-6 relative tolerance of the frame check.
    """
    short = _curves(extent=1.0)
    outside = _read(curves=short)
    assert not np.any(outside.supported) and not np.any(outside.variance.supported)
    for name in ("planet", "star_leakage", "local_zodi", "exozodi", "thermal"):
        np.testing.assert_array_equal(getattr(outside, name), 0.0)
        np.testing.assert_array_equal(getattr(outside.variance, name), 0.0)
    np.testing.assert_array_equal(outside.n_pix, 0.0)
    result = ox.exposure_time(
        outside,
        _instrument().detector,
        5.0,
        frame_time_s=1.0,
        post_processing=ox.PostProcessing(background_variance_factor=1.0),
    )
    assert np.isnan(result.time_s).all() and not np.any(result.valid)
    # The aperture reaches the extent exactly at separation + radius = extent.
    lod = float(lambda_d_to_arcsec(1.0, BAND.center_nm, DIAMETER_M))
    separation = np.hypot(EAST, NORTH) / lod
    edge = _curves(extent=separation + 0.7)
    assert np.all(_read(curves=edge).supported)
    # The extent and radius round to the same float32 value before subtraction.
    scene, instrument, quadrature = (
        _scene(disk=False, zodi=False),
        _instrument(),
        _quadrature(),
    )
    sources = _sources(scene, quadrature)

    def on_axis(curves, east):
        return jaxedith.rates(
            sources,
            curves,
            scene,
            instrument,
            quadrature,
            east,
            0.0,
            contrast=CONTRAST,
        )

    for extent, supported in ((0.7, True), (0.7 - 1e-8, False)):
        curves = _curves(extent=extent)
        for read in (on_axis, eqx.filter_jit(on_axis)):
            np.testing.assert_array_equal(
                read(curves, jnp.asarray(0.0)).supported, [supported]
            )
    with pytest.raises(ValueError, match="differs from the curves"):
        _read(instrument=_instrument(diameter=DIAMETER_M * 1.05))


@pytest.mark.parametrize("boundary", [3.0, 10.0])
@pytest.mark.parametrize("limit", ["last_sample", "aperture_extent"])
def test_curve_and_aperture_support_at_float32_neighbors(boundary, limit):
    """Fails if the support flags diverge near either radial upper bound.

    Basis: symmetric float32 neighbors at 1, 2 and 4 representable steps
    and the relative offsets 2**-22, 2**-21 and 2**-20 bracket contact.
    The two-operation radial allowance covers hypot and angular conversion. Outside
    support, rates are exact zero and exposure time is NaN. Eight rounding
    operations cover the constant profile reads and final rate products.
    """
    curves = (
        _curves(last=boundary)
        if limit == "last_sample"
        else _curves(extent=boundary + 0.7)
    )
    scene, instrument, quadrature = _scene(), _instrument(), _quadrature()
    sources = _sources(scene, quadrature)
    lod = _frame().lod_to_arcsec(BAND.center_nm)
    step = float(np.spacing(np.float32(boundary)))
    accepted = [0, step, 2 * step, boundary * 2**-22]
    rejected = [4 * step, boundary * 2**-21, boundary * 2**-20]
    samples = sorted(
        {
            (
                float(np.float32(boundary + sign * offset)),
                sign < 0 or offset in accepted,
            )
            for offset in (*accepted, *rejected)
            for sign in (-1, 1)
        }
    )
    east = jnp.asarray([separation * lod for separation, _ in samples])
    supported = np.array([expected for _, expected in samples])

    def read(east, record=curves):
        return jaxedith.rates(
            sources,
            record,
            scene,
            instrument,
            quadrature,
            east,
            0.0,
            contrast=CONTRAST,
        )

    whole_curves = _curves()
    comparisons = [
        read(position, whole_curves) if expected else None
        for position, expected in zip(east, supported, strict=True)
    ]
    # Reuse one compilation across all the positions near this boundary.
    for evaluate in (read, eqx.filter_jit(read)):
        for position, expected, whole in zip(east, supported, comparisons, strict=True):
            got = evaluate(position)
            time = ox.exposure_time(
                got,
                instrument.detector,
                5.0,
                frame_time_s=1.0,
                post_processing=ox.PostProcessing(background_variance_factor=1.0),
            ).time_s
            np.testing.assert_array_equal(got.supported, [expected])
            np.testing.assert_array_equal(got.variance.supported, [expected])
            if whole is not None:
                for name in got.component_names():
                    np.testing.assert_allclose(
                        getattr(got, name),
                        getattr(whole, name),
                        rtol=float(ulps(8, 1.0)),
                        atol=0,
                    )
                assert np.isfinite(time).all()
            else:
                for record in (got, got.variance):
                    for name in record.component_names():
                        np.testing.assert_array_equal(getattr(record, name), 0.0)
                    np.testing.assert_array_equal(record.n_pix, 0.0)
                assert np.isnan(time).all()


@pytest.mark.parametrize("last", [3.1, 3.7])
def test_support_near_a_rounded_last_sample_is_the_same_in_both_lanes(last):
    """Lane and entry invariance of the support decision at the last sample.

    Basis: the last sample 3.1 lambda/D rounds down in float32, so its float32
    image lies one float32 ULP inside the data; 3.7 rounds up, so its float32
    image lies outside the float64 data by less than one float32 ULP. Both are
    supported, in both lanes and whether or not the record is a traced
    argument; the two-operation radial allowance carries the second case. A
    relative offset of 2**-20 outside is beyond that allowance and unsupported.
    Exact boolean comparison.
    """
    edge = np.float32(last)
    assert (float(edge) < last) == (last == 3.1)
    outside = np.float32(last * (1 + 2**-20))
    curves = _curves(last=last)
    scene, instrument, quadrature = _scene(), _instrument(), _quadrature()
    sources = _sources(scene, quadrature)
    lod = _frame().lod_to_arcsec(BAND.center_nm)

    def read(record, east):
        return jaxedith.rates(
            sources,
            record,
            scene,
            instrument,
            quadrature,
            east,
            0.0,
            contrast=CONTRAST,
        ).supported

    for evaluate in (read, eqx.filter_jit(read)):
        for separation, expected in ((edge, True), (outside, False)):
            east = jnp.asarray(float(separation) * lod)
            np.testing.assert_array_equal(evaluate(curves, east), [expected])


def test_scene_rates_flag_the_unsupported_planets_and_have_no_nan_gradient():
    """Fails if ``scene_rates`` drops the flag or the zeroed read poisons a gradient.

    Basis: ``supported`` has shape (W, K, T) and is False for every planet beyond
    the extent, whose fields are exact zeros; the gradient of the summed planet
    rate in the planet position is exactly zero there, not NaN.
    """
    short = _curves(extent=1.0)
    record = jaxedith.scene_rates(
        short,
        _scene(),
        _instrument(),
        _quadrature(),
        jnp.array([0.0]),
        resolution=_resolution(_scene(), _quadrature()),
    )
    assert record.supported.shape == (1, 1, 1)
    assert not np.any(record.supported)
    np.testing.assert_array_equal(record.planet, 0.0)

    def total(east):
        return _read(curves=short, east_arcsec=east).planet.sum()

    assert float(jax.grad(total)(EAST)) == 0.0


@pytest.mark.float64_only(reason="Finite-difference gradient reference")
def test_transformations_are_finite_inside_the_data():
    """Fails if jit, vmap or grad of the read produces a non-finite value.

    Basis: finite outputs and a central-difference check of the planet rate in
    contrast (the rate is linear in it, so the step is exact to 1e-9).
    """
    curves, scene, instrument = _curves(), _scene(), _instrument()
    quadrature = _quadrature()
    sources = _sources(scene, quadrature)

    def planet(east, north, contrast):
        rates = jaxedith.rates(
            sources,
            curves,
            scene,
            instrument,
            quadrature,
            east,
            north,
            contrast=contrast,
        )
        return rates.planet[0, 0] + rates.exozodi[0, 0]

    easts = jnp.linspace(0.02, 0.1, 5)
    values = jax.jit(jax.vmap(planet, in_axes=(0, 0, None)))(easts, easts, CONTRAST)
    assert np.isfinite(values).all()
    grad = jax.grad(planet, argnums=(0, 1, 2))(EAST, NORTH, CONTRAST)
    assert all(np.isfinite(g) for g in grad)
    step = 1e-3 * CONTRAST
    difference = (
        planet(EAST, NORTH, CONTRAST + step) - planet(EAST, NORTH, CONTRAST - step)
    ) / (2 * step)
    np.testing.assert_allclose(grad[2], difference, rtol=1e-9)


def test_a_large_batch_of_positions_compiles_once():
    """Fails if mapping over many positions retraces or rebuilds the scene reads.

    Basis: a trace counter, exact. One compile serves two batches of 1e5
    positions of the same shape.
    """
    curves, scene, instrument = _curves(), _scene(), _instrument()
    quadrature = _quadrature()
    sources = _sources(scene, quadrature)
    traces = []

    @jax.jit
    @jax.vmap
    def planets(east, north):
        traces.append(1)
        return jaxedith.rates(
            sources,
            curves,
            scene,
            instrument,
            quadrature,
            east,
            north,
            contrast=CONTRAST,
        ).planet

    key = jax.random.PRNGKey(0)
    for k in jax.random.split(key, 2):
        east = jax.random.uniform(k, (100_000,), minval=0.02, maxval=0.15)
        result = planets(east, east)
        assert result.shape == (100_000, 1, 1) and np.isfinite(result).all()
    assert len(traces) == 1


def test_photon_counting_frame_time_follows_the_occupancy_rule():
    """Fails if the frame time is not 1 / (6.73 r) per band.

    Basis: eight rounding operations cover the additions and three operations
    in the occupancy formula. A photon-rate record reaches the same value
    through the detector's yield.
    """
    detector = IdealDetector(pixel_scale_arcsec=0.01, shape=(8, 8))
    electrons = ox.Rates(
        (BAND, Band(600.0, 700.0)),
        "electron",
        planet=jnp.array([0.01, 0.02]),
        star_leakage=jnp.array([0.1, 0.2]),
        local_zodi=jnp.array([0.2, 0.1]),
        exozodi=jnp.array([0.3, 0.1]),
        n_pix=jnp.array([20.0, 40.0]),
    )
    expected = 1.0 / (6.73 * jnp.array([0.61 / 20.0, 0.42 / 40.0]))
    rtol = float(ulps(8, 1.0))
    np.testing.assert_allclose(
        jaxedith.photon_counting_frame_time(electrons, detector), expected, rtol=rtol
    )
    rates = _read()
    frame = jaxedith.photon_counting_frame_time(rates, detector)
    total = detector.electrons(rates).total()
    np.testing.assert_allclose(frame, rates.n_pix / (6.73 * total), rtol=rtol)
    with pytest.raises(ValueError, match="n_pix"):
        jaxedith.photon_counting_frame_time(
            eqx.tree_at(lambda r: r.n_pix, rates, None, is_leaf=lambda x: x is None),
            detector,
        )


def test_frame_time_unverified_policy():
    """Fails if the frame time drops the word, admits a fatal bit or skips the frame.

    Under reject any nonzero word gives NaN; under allow an unverified word
    gives the clean cadence, bit for bit, and a fatal word still gives NaN. A
    selected instrument with nothing installed gives the bare detector's
    cadence, so the electrons pass ``detector_frame``; an installed pixel
    response refuses raw electrons on the bare detector and refuses aperture
    sums through the frame, instead of skipping either. Exact.
    """
    detector = IdealDetector(pixel_scale_arcsec=0.01, shape=(8, 8))
    rates = _read()
    clean = jaxedith.photon_counting_frame_time(rates, detector)
    assert np.isfinite(clean).all()
    selected = _instrument()
    framed = jaxedith.photon_counting_frame_time(rates, selected)
    assert framed.tobytes() == clean.tobytes()
    for word, unverified_only in (
        (ox.NO_LINEAR_BOUND, True),
        (ox.OUT_OF_CALIBRATION_DOMAIN | ox.OUT_OF_LINEAR_RANGE, True),
        (ox.NONFINITE, False),
        (ox.NO_LINEAR_BOUND | ox.HEAD_ACCURACY, False),
    ):
        flagged = eqx.tree_at(lambda r: r.status, rates, jnp.int32(word))
        for hardware in (detector, selected):
            rejected = jaxedith.photon_counting_frame_time(flagged, hardware)
            allowed = jaxedith.photon_counting_frame_time(
                flagged, hardware, unverified="allow"
            )
            assert np.isnan(rejected).all()
            if unverified_only:
                assert allowed.tobytes() == clean.tobytes()
            else:
                assert np.isnan(allowed).all()


def test_frame_time_applies_pixel_record_domains():
    """Fails if the frame time cannot take conditions for an installed record.

    An offset record with a named domain needs conditions at the detector
    frame. Without them the call is refused; inside the domain the cadence
    equals the clean instrument's, bit for bit; outside it the unverified
    word gives NaN under reject and the clean cadence under allow. The same
    holds for a record batched over three trials, which share the conditions.
    Exact.
    """
    rates = _read()
    axes = jax.tree.map(lambda _: -1, rates)
    axes = eqx.tree_at(lambda r: r.quadrature, axes, None)
    if rates.variance is not None:
        axes = eqx.tree_at(lambda r: r.variance.quadrature, axes, None)
    batched = jax.vmap(
        lambda scale: eqx.tree_at(lambda r: r.planet, rates, scale * rates.planet),
        out_axes=axes,
    )(jnp.array([1.0, 2.0, 3.0]))
    pupil = _instrument().pupil
    elements = (ConstantThroughput(OPTICS),)
    detector = ox.GaussianDetector(pixel_scale_arcsec=0.01, shape=(8, 8))
    axis = "pointing_x_arcsec"
    clean = _selected(pupil, elements, detector)
    calibrated = _selected(
        pupil, elements, detector, discrepancies=(_offset_record(detector, axis),)
    )
    for record in (rates, batched):
        expected = jaxedith.photon_counting_frame_time(record, clean)
        assert expected.shape[1:] == record.batch_shape
        assert np.isfinite(expected).all()
        with pytest.raises(ValueError, match="conditions are required"):
            jaxedith.photon_counting_frame_time(record, calibrated)
        for coordinate, outside in ((0.0, False), (2.0, True)):
            for policy in ("reject", "allow"):
                frame = jaxedith.photon_counting_frame_time(
                    record,
                    calibrated,
                    conditions={axis: coordinate},
                    unverified=policy,
                )
                if outside and policy == "reject":
                    assert np.isnan(frame).all()
                else:
                    assert frame.tobytes() == expected.tobytes()


def test_photon_counting_frame_time_integrates_and_aligns_pixel_counts_by_band():
    """The two bandwidths and pixel counts act along the leading band axis.

    Basis: eight rounding operations cover the one-node integration and the
    occupancy formula on host float64 products, including the input casts.
    """
    quadrature = _quadrature((BAND, Band(600.0, 650.0)))
    detector = IdealDetector(pixel_scale_arcsec=0.01, shape=(8, 8))
    per_nm = np.array([[1.0, 2.0, 4.0], [2.0, 3.0, 5.0]])
    pixel_counts = np.array([20.0, 40.0])
    rates = ox.Rates(
        quadrature, "electron", planet=per_nm[:, None, :], n_pix=pixel_counts
    )
    expected = pixel_counts[:, None] / (6.73 * np.array([[100.0], [50.0]]) * per_nm)
    for record in (rates, rates.integrate()):
        got = jaxedith.photon_counting_frame_time(record, detector)
        np.testing.assert_allclose(
            got, expected, rtol=float(ulps(8, jnp.ones((), got.dtype)))
        )


@pytest.fixture
def planet_exposure_inputs():
    """The two-band observation shared by the one-planet exposure tests."""
    quadrature = _quadrature((BAND, Band(600.0, 700.0)))
    scene = _scene()
    common = (
        _sources(scene, quadrature),
        _curves(),
        scene,
        _instrument(),
        quadrature,
        EAST,
        NORTH,
    )
    keywords = {}
    return common, keywords, jnp.array([5.0, 7.0]), jnp.array([100.0, 60.0])


@vv.case("etc-inversion", "code-verification", basis="spike", srq="exposure-time")
@pytest.mark.float64_only(reason="precision_pair needs x64")
@pytest.mark.parametrize(
    ("quantity", "bound"),
    [
        ("time_s", 1.4e-6),
        ("planet", 4.0e-9),
        ("star_leakage", 9.0e-7),
        ("background", 1.2e-6),
    ],
)
def test_planet_exposure_precision(planet_exposure_inputs, quantity, bound):
    """Fails if narrowing the ETC inputs loses accuracy in time or count rates.

    A flat star at 10 pc, a 6 m primary and a planet at 0.05 arcsec with
    contrast 1e-6 or 3e-10. The 500-600 and 600-700 nm bands use S/N 5 and 7
    and frames of 100 and 60 s, with zero residuals and unit background factor.
    Maximum errors relative to each band's float64 value were 4.51e-7 for
    time, 1.30e-9 for planet, 2.97e-7 for leakage and 3.93e-7 for total
    background. Bounds are three times the unrounded maxima, rounded up to
    two significant figures: 1.4e-6, 4.0e-9, 9.0e-7 and 1.2e-6, respectively.
    """
    common, keywords, target_snr, frame = planet_exposure_inputs
    exposure = dict(
        target_snr=target_snr,
        frame_time_s=frame,
        post_processing=ox.PostProcessing(background_variance_factor=1.0),
    )
    owners = common[1:]

    def read(owners, keywords, exposure, contrast):
        # The record is rebuilt in each lane from that lane's scene and rule, so
        # its stamps name exactly what it holds and the read is fully verified.
        sources = _sources(owners[1], owners[3])
        with warnings.catch_warnings():
            warnings.simplefilter("error", UnverifiedWarning)
            return _read_one((sources, *owners), keywords, exposure, contrast)

    def _read_one(common, keywords, exposure, contrast):
        if quantity == "time_s":
            value = jaxedith.planet_exposure_time(
                *common, contrast, **keywords, **exposure
            ).time_s
        else:
            rates = jaxedith.rates(*common, contrast=contrast, **keywords).integrate()
            if quantity == "background":
                value = (
                    rates.star_leakage
                    + rates.local_zodi
                    + rates.exozodi
                    + rates.thermal
                    + rates.field_sources
                )
            else:
                value = getattr(rates, quantity)
        assert value.dtype == contrast.dtype
        return value

    for contrast in (1e-6, CONTRAST):
        args64 = (owners, keywords, exposure, jnp.asarray(contrast))
        precision_pair(read, args64, bound=bound, scale=0.0)


def test_scene_entry_points_equal_the_two_step_calls(planet_exposure_inputs):
    """Fails if a scene entry point does any work of its own.

    Basis: exact equality with ``rates`` followed by the optixstuff function,
    for a unit background factor with no residual, for the AYO setting and for
    per-band times.
    """
    common, keywords, target_snr, frame = planet_exposure_inputs
    instrument = common[3]
    rates = jaxedith.rates(*common, contrast=1e-6, **keywords)
    for post_processing in (
        ox.PostProcessing(background_variance_factor=1.0),
        ox.PostProcessing(0.1, 0.05, background_variance_factor=2.0),
    ):
        wanted = ox.exposure_time(
            rates,
            instrument,
            target_snr,
            frame_time_s=frame,
            post_processing=post_processing,
        )
        got = jaxedith.planet_exposure_time(
            *common,
            contrast=1e-6,
            **keywords,
            target_snr=target_snr,
            frame_time_s=frame,
            post_processing=post_processing,
        )
        assert bool(got.valid.all())
        np.testing.assert_array_equal(got.time_s, wanted.time_s)
        np.testing.assert_array_equal(got.valid, wanted.valid)
        np.testing.assert_array_equal(
            jaxedith.planet_snr(
                *common,
                contrast=1e-6,
                **keywords,
                time_s=3600.0,
                frame_time_s=frame,
                post_processing=post_processing,
            ),
            ox.snr(
                rates,
                instrument,
                3600.0,
                frame_time_s=frame,
                post_processing=post_processing,
            ),
        )


def test_wrappers_thread_unverified(planet_exposure_inputs, monkeypatch):
    """Fails if a one-call wrapper drops or fixes the ``unverified`` policy.

    Each wrapper hands its policy to the optixstuff calculator, which it calls
    with nothing else changed, and allow on a clean record equals the
    default, bit for bit. Exact.
    """
    common, keywords, target_snr, frame = planet_exposure_inputs
    post_processing = ox.PostProcessing(background_variance_factor=1.0)
    calls = (
        (jaxedith.planet_exposure_time, "exposure_time", dict(target_snr=target_snr)),
        (jaxedith.planet_snr, "snr", dict(time_s=3600.0)),
    )
    for function, name, given in calls:
        seen = []
        original = getattr(ox, name)

        def spy(*args, original=original, seen=seen, **kwargs):
            seen.append(kwargs["unverified"])
            return original(*args, **kwargs)

        monkeypatch.setattr(ox, name, spy)
        kwargs = dict(
            contrast=1e-6,
            **keywords,
            **given,
            frame_time_s=frame,
            post_processing=post_processing,
        )
        default = function(*common, **kwargs)
        allowed = function(*common, unverified="allow", **kwargs)
        assert seen == ["reject", "allow"]
        for got, want in zip(
            jax.tree.leaves(allowed), jax.tree.leaves(default), strict=True
        ):
            assert np.asarray(got).tobytes() == np.asarray(want).tobytes()


def _offset_record(detector, axis):
    """Return a detector offset record whose domain is ``axis`` in [-1, 1]."""
    return ox.PixelDiscrepancy(
        frame="detector",
        kind="offset",
        origin_yx=(0, 0),
        basis=[[[0.5, -0.25]]],
        grid=ox.PixelGrid.regular((1, 2), 1, "pixel"),
        support=jnp.ones((1, 2), dtype=bool),
        footprint=jnp.ones(detector.shape, dtype=bool),
        coefficients=[1.0],
        prior_mean=[0.0],
        prior_root=[[2.0]],
        domain=ox.CalibrationDomain.from_points(
            [[-1.0], [1.0]],
            names=(axis,),
            scale=(1.0,),
            margin=(0.0,),
            off_span_tolerance=1e-5,
        ),
        certificate=None,
        built_at=(),
    )


@pytest.mark.parametrize(
    ("calculate", "time_input"),
    [(jaxedith.planet_snr, "time_s"), (jaxedith.planet_exposure_time, "target_snr")],
)
def test_planet_calculators_apply_pixel_record_domains(
    planet_exposure_inputs, calculate, time_input
):
    """Fails if the installed offset domain does not reach the calculator policy.

    A calculator that skipped the record would return the clean result without
    conditions instead of refusing the call. An offset leaves aperture
    statistics unchanged, so admitted values equal the clean instrument's
    values bit for bit.
    """
    common, keywords, target_snr, frame = planet_exposure_inputs
    pupil = common[3].pupil
    elements = (ConstantThroughput(OPTICS),)
    detector = ox.GaussianDetector(pixel_scale_arcsec=0.01, shape=(8, 8))
    axis = "pointing_x_arcsec"
    offset = _offset_record(detector, axis)
    clean = _selected(pupil, elements, detector)
    calibrated = _selected(pupil, elements, detector, discrepancies=(offset,))

    def read(selected, **policy):
        return calculate(
            *common[:3],
            selected,
            *common[4:],
            contrast=1e-6,
            frame_time_s=frame,
            post_processing=ox.PostProcessing(background_variance_factor=1.0),
            **keywords,
            **{time_input: 3600.0 if time_input == "time_s" else target_snr},
            **policy,
        )

    expected = read(clean)
    is_exposure = isinstance(expected, ox.ExposureTime)
    expected_value = expected.time_s if is_exposure else expected
    assert np.isfinite(expected_value).all()
    if is_exposure:
        assert expected.valid.all()
    # The record reaches the detector frame, so its named domain needs conditions.
    with pytest.raises(ValueError, match="conditions are required"):
        read(calibrated)

    for coordinate, outside in ((0.0, False), (2.0, True)):
        for policy in ("reject", "allow"):
            result = read(calibrated, conditions={axis: coordinate}, unverified=policy)
            rejected = outside and policy == "reject"
            value = result.time_s if is_exposure else result
            if rejected:
                assert np.isnan(value).all()
            else:
                assert value.tobytes() == expected_value.tobytes()
            if is_exposure:
                valid = jnp.zeros_like(expected.valid) if rejected else expected.valid
                np.testing.assert_array_equal(result.valid, valid)
                assert result.status == (ox.OUT_OF_CALIBRATION_DOMAIN if outside else 0)


def _two_planet_scene():
    wavelengths = jnp.array([300.0, 900.0])
    angles = jnp.array([0.0, 180.0])
    models = (
        GridPhysicalModel(wavelengths, angles, jnp.full((1, 2, 2), 1e-10)),
        GridPhysicalModel(wavelengths, angles, jnp.full((1, 2, 2), 4e-10)),
    )
    return Scene.from_classical(
        FlatStar(flux_phot_per_nm_m2=FLUX),
        tuple(Planet(jnp.ones(1), model) for model in models),
        star_mass_Msun=1.0,
        planet_mass_Msun=jnp.array([3e-6, 1e-5]),
        dist_pc=DIST_PC,
        epoch=Epoch(2451545.0),
        ra_deg=100.0,
        dec_deg=-20.0,
        a_AU=jnp.array([1.0, 2.0]),
        e=jnp.array([0.0, 0.1]),
        W_rad=0.0,
        i_rad=jnp.array([0.3, 0.6]),
        w_rad=0.0,
        M0_rad=jnp.array([0.0, 1.0]),
        disk=AYOExozodi(level_zodis=3.0),
        local_zodi=AYOZodi(),
    )


def test_scene_rates_equals_the_loop_over_rates_and_compiles_once():
    """Fails if scene_rates differs from the loop over rates.

    Basis: two planets, three times, two bands. Each field, pixel count and
    squared-weight field is compared with the Python loop over ``rates`` at the
    scene's own positions and contrasts. Allow 16 rounding operations for
    the scalar products and fits. The zodi terms add the projected-orbit
    and inverse-square arithmetic (24 operations) and three magnitude
    operations at the sensitivity of the AB exponential, 0.4 ln(10) per
    magnitude. One trace serves a second call with new times.
    """
    curves, scene, instrument = _curves(), _two_planet_scene(), _instrument()
    quadrature = _quadrature((BAND, Band(600.0, 700.0)))
    times = jnp.array([0.0, 40.0, 90.0])
    resolution = _resolution(scene, quadrature)
    sources = scene.sources(quadrature, resolution, times)
    traces = []

    @jax.jit
    def read(time_d):
        traces.append(1)
        return jaxedith.scene_rates(
            curves,
            scene,
            instrument,
            quadrature,
            time_d,
            resolution=resolution,
        )

    got = read(times)
    assert got.planet.shape == (2, 1, 2, 3) and got.n_pix.shape == (2, 2, 3)
    assert got.variance.planet.shape == (2, 1, 2, 3)
    east, north = scene.positions(times)
    rtol = float(ulps(16, 1.0))
    mag_scale = scene.local_zodi.surface_brightness_mag_arcsec2
    zodi_ops = 24 + int(np.ceil(3 * 0.4 * np.log(10.0) * mag_scale))
    zodi_rtol = float(ulps(zodi_ops, 1.0))
    for k in range(2):
        for t in range(3):
            at_time = scene.sources(quadrature, resolution, times[t])
            want = jaxedith.rates(
                at_time,
                curves,
                scene,
                instrument,
                quadrature,
                east[k, t],
                north[k, t],
                contrast=sources.contrast[:, :, k, t],
            )
            for name in ("planet", "star_leakage", "local_zodi", "exozodi"):
                for record, expected in ((got, want), (got.variance, want.variance)):
                    np.testing.assert_allclose(
                        getattr(record, name)[:, :, k, t],
                        getattr(expected, name),
                        rtol=zodi_rtol if name in ("local_zodi", "exozodi") else rtol,
                        err_msg=name,
                    )
            np.testing.assert_allclose(got.n_pix[:, k, t], want.n_pix, rtol=rtol)
    read(times + 1.0)
    assert len(traces) == 1
    with pytest.raises(ValueError, match="shape"):
        jaxedith.scene_rates(
            curves,
            scene,
            instrument,
            quadrature,
            0.0,
            resolution=resolution,
        )


DIAMETERS_LOD = np.array([0.0, 0.05, 0.2])
DENSITY_ROWS = np.array([1.0, 3.0, 10.0])


def _diameter_curves(diameters=DIAMETERS_LOD, rows=DENSITY_ROWS):
    """Curves with one flat leakage profile per tabulated stellar diameter."""
    flat = lambda value: np.array([value, value])  # noqa: E731
    over = lambda value: np.outer(rows, flat(value))  # noqa: E731
    return PerformanceCurves(
        np.array([0.0, 20.0]),
        _frame(),
        Circular(0.7),
        flat(TAU),
        flat(AREA),
        over(1e-10),
        over(DENSITY),
        over(1e-9),
        1.0,
        15.0,
        stellar_diameters_lod=diameters,
        throughput_variance=flat(TAU2),
        core_area_variance_lod2=flat(AREA2),
        leakage_fraction_variance=over(1e-10),
        leakage_density_variance_lod2=over(DENSITY2),
        uniform_sky=_sky(_frame()),
    )


def _band_lod_arcsec():
    return _frame().lod_to_arcsec(BAND.center_nm)


def _star_leakage(curves, diameter_lod):
    """The leakage of a star of ``diameter_lod`` (lambda/D at the band centre)."""
    scene = _scene(diameter_arcsec=diameter_lod * _band_lod_arcsec())
    return _read(curves=curves, scene=scene)


@pytest.mark.parametrize("diameter_lod", [0.0, 0.03, 0.05, 0.12])
def test_leakage_is_read_at_the_stars_diameter_in_lambda_over_d(diameter_lod):
    """Fails if the star's size is dropped, or its units are not band-centre lambda/D.

    Basis: the leakage rate is linear in the density the record returns, so the
    ratio to a point star's rate equals the host curve read at that diameter.
    Six rounding operations cover the rate products and ratio. The log-density
    spline adds nine operations for its Horner weights and three-term dot
    product, at the scale of the largest absolute log-density. Exponentiation
    converts absolute error there to relative error in the rate. The rows
    differ by factors of 3 and 10, well above either lane's bound.
    """
    curves = _diameter_curves()
    base = _star_leakage(curves, 0.0)
    rates = _star_leakage(curves, diameter_lod)
    separation = np.hypot(EAST, NORTH) / _band_lod_arcsec()
    for name, rate, point in (
        ("leakage_density_lod2", rates, base),
        ("leakage_density_variance_lod2", rates.variance, base.variance),
    ):
        want = curves.evaluate(name, separation, diameter_lod) / curves.evaluate(
            name, separation, 0.0
        )
        log_scale = np.max(np.abs(np.log(getattr(curves, name))))
        rtol = ulps(6, 1.0) + ulps(9, log_scale)
        np.testing.assert_allclose(
            rate.star_leakage / point.star_leakage, want, rtol=float(rtol)
        )
    if diameter_lod > 0:
        assert float(rates.star_leakage[0, 0]) > float(base.star_leakage[0, 0])


@pytest.mark.float64_only(reason="Finite-difference gradient reference")
def test_leakage_gradient_in_the_star_diameter():
    """Fails if the star's size cannot be differentiated through the rates.

    Basis: the autodiff derivative of the leakage rate in the stellar diameter
    against a central finite difference (rtol 1e-6, float64 step 1e-5 lambda/D);
    it is finite and nonzero.
    """
    curves = _diameter_curves()
    lod = _band_lod_arcsec()

    def leakage(diameter_lod):
        scene = _scene(diameter_arcsec=diameter_lod * lod)
        return _read(curves=curves, scene=scene).star_leakage[0, 0]

    at = 0.07
    grad = float(jax.grad(leakage)(at))
    step = 1e-5
    fd = float(leakage(at + step) - leakage(at - step)) / (2 * step)
    assert np.isfinite(grad) and grad != 0.0
    np.testing.assert_allclose(grad, fd, rtol=1e-6)


def test_a_one_profile_record_serves_only_its_own_star():
    """Fails if a record measured for one star is read for another without notice."""
    own = 0.05
    curves = _diameter_curves(np.array([own]), np.array([1.0]))
    rates = _star_leakage(curves, own)
    assert np.isfinite(float(rates.star_leakage[0, 0]))
    with pytest.raises(ValueError, match="one profile"):
        _star_leakage(curves, 0.3)


def test_a_diameter_record_refuses_a_star_beyond_its_table():
    """Fails if a star larger than the tabulated range is read by extrapolation."""
    with pytest.raises(ValueError, match="outside the tabulated range"):
        _star_leakage(_diameter_curves(), 0.5)


def test_leakage_reads_the_stellar_diameter_at_the_observing_band_centre():
    """All nodes see the same star size in the yield-code aperture.

    The 495 nm observing band centre is 0.9 times the 550 nm frame reference.
    At that scale the star is exactly 0.25 lambda/D, a knot of the linear
    density table. The hand rate is the incident photon density times
    effective area, aperture area and tabulated leakage density. Allow six
    rounding operations for the products and four more at the log-density
    scale for conversion of the diameter and a read within rounding of the
    knot. Exponentiation maps that absolute log error to relative rate error.
    """
    diameters = np.array([0.0, 0.125, 0.25, 0.375, 0.5])
    curves = _diameter_curves(diameters, 1 + 3 * diameters)
    band = Band(470.0, 520.0)
    quadrature = Quadrature.build((band,), breaks_nm=[490.0], order=2)
    diameter_lod = 0.25
    diameter_arcsec = diameter_lod * (495e-9 / DIAMETER_M) * rad2arcsec
    scene = _scene(diameter_arcsec=diameter_arcsec, disk=False, zodi=False)
    result = _read(curves=curves, scene=scene, quadrature=quadrature)
    for rate, area, density in (
        (result, AREA, DENSITY),
        (result.variance, AREA2, DENSITY2),
    ):
        expected = FLUX * AREA_M2 * OPTICS * area * density * (1 + 3 * diameter_lod)
        log_scale = abs(np.log(density))
        rtol = ulps(6, 1.0) + ulps(4, log_scale)
        np.testing.assert_allclose(rate.star_leakage, expected, rtol=float(rtol))


def test_zero_star_thermal_planet_flux():
    """Truth: source photon density times unit collecting gain and curve throughput.

    Floating-point basis: rtol=1e-12, atol=0 for the x64 hand product;
    dividing by the exactly zero host before multiplying gives NaN.
    """
    scene = _scene(disk=False, zodi=False)
    scene = eqx.tree_at(
        lambda s: s.star, scene, FlatStar(flux_phot_per_nm_m2=1.0, flux_scale=0.0)
    )
    scene = eqx.tree_at(
        lambda s: s.planets,
        scene,
        (Planet(jnp.ones(1), BlackbodyPhysicalModel(jnp.array([300.0]))),),
    )
    instrument = _selected(
        SimplePupil(circumscribed_diameter_m=DIAMETER_M, collecting_area_m2=1.0),
        (ConstantThroughput(1.0),),
        IdealDetector(pixel_scale_arcsec=0.01, shape=(8, 8)),
    )
    quadrature = _quadrature()
    times = jnp.array([0.0])
    resolution = _resolution(scene, quadrature)
    sources = scene.sources(quadrature, resolution, times)
    record = jaxedith.scene_rates(
        _curves(throughput=(1.0, 1.0), sky=None),
        scene,
        instrument,
        quadrature,
        times,
        resolution=resolution,
    )
    assert np.isfinite(record.planet).all()
    assert record.supported.all()
    np.testing.assert_allclose(record.planet, sources.planets, rtol=1e-12, atol=0)
    np.testing.assert_allclose(
        record.variance.planet, sources.planets * TAU2, rtol=1e-12, atol=0
    )


@pytest.mark.parametrize("kwargs", [{}, {"contrast": CONTRAST, "planet": 3.0}])
def test_rates_requires_one_planet_input(kwargs):
    """Truth: one radiometric input; exact-algebra host refusal, no tolerance."""
    scene, quadrature = _scene(), _quadrature()
    for read in (jaxedith.rates, eqx.filter_jit(jaxedith.rates)):
        with pytest.raises(ValueError, match=r"contrast.*planet|planet.*contrast"):
            read(
                _sources(scene, quadrature),
                _curves(),
                scene,
                _instrument(),
                quadrature,
                EAST,
                NORTH,
                **kwargs,
            )


class _StepThroughput(AbstractUniformElement):
    """A throughput that is flat on each side of one declared break."""

    break_nm: float = eqx.field(static=True)

    def get_throughput(self, wavelength_nm):
        """Return 0.9 below the break and 0.6 above it."""
        return jnp.where(jnp.asarray(wavelength_nm) < self.break_nm, 0.9, 0.6)

    def spectral_breaks_nm(self):
        """Declare the break."""
        return np.array([self.break_nm])


def _read_fields(selected, **kwargs):
    rates = _read(instrument=selected, **kwargs)
    return {
        name: np.asarray(getattr(rates, name))
        for name in ("planet", "star_leakage", "local_zodi", "exozodi", "thermal")
    }


@pytest.mark.parametrize("by", ["contrast", "planet"])
def test_each_planet_input_alone_and_the_selected_keyword(by):
    """Fails if the one-planet-input rule or the ``selected`` name changes.

    Basis: exact equality between the positional and the keyword call, and the
    released refusal when neither or both inputs are given.
    """
    scene, quadrature = _scene(), _quadrature()
    sources = _sources(scene, quadrature)
    given = {"contrast": CONTRAST} if by == "contrast" else {"planet": 3.0}
    first = jaxedith.rates(
        sources, _curves(), scene, _instrument(), quadrature, EAST, NORTH, **given
    )
    second = jaxedith.rates(
        sources,
        _curves(),
        scene,
        selected=_instrument(),
        quadrature=quadrature,
        east_arcsec=EAST,
        north_arcsec=NORTH,
        **given,
    )
    np.testing.assert_array_equal(first.planet, second.planet)
    np.testing.assert_array_equal(first.n_pix, second.n_pix)


def test_field_radius_of_a_curve_only_configuration_uses_the_circumscribed_diameter():
    """Fails if the no-coronagraph field radius reads another pupil diameter.

    Closed form: the detector half-diagonal over lambda/D at the band center for
    the circumscribed diameter, with an inscribed diameter that differs.
    Basis: four ulps for the division and the frame conversion.
    """
    pupil = SimplePupil(
        circumscribed_diameter_m=DIAMETER_M,
        inscribed_diameter_m=0.8 * DIAMETER_M,
        collecting_area_m2=AREA_M2,
    )
    selected = _selected(
        pupil, (), IdealDetector(pixel_scale_arcsec=0.01, shape=(6, 8))
    )
    assert selected.coronagraph is None
    expected = 5.0 * 0.01 / float(lambda_d_to_arcsec(1.0, BAND.center_nm, DIAMETER_M))
    np.testing.assert_allclose(
        selected.spectral_field_lod(BAND), expected, rtol=float(ulps(4, 1.0))
    )
    assert np.isfinite(_read(instrument=selected).planet).all()


@pytest.mark.parametrize(
    ("delta", "raises"), [(1e-5, True), (1e-7, False)], ids=["1e-5", "1e-7"]
)
def test_curves_frame_is_checked_against_the_selected_pupil(delta, raises):
    """Fails if the curve-only frame check moves off ``selected.pupil``.

    Truth: the pupil match tolerance of 1e-6 relative; exact accept or refuse.
    """
    frame = Frame(550.0, DIAMETER_M * (1.0 + delta), "circumscribed")
    if raises:
        with pytest.raises(ValueError, match="curves"):
            _read(curves=_curves(frame=frame))
    else:
        assert np.isfinite(_read(curves=_curves(frame=frame)).planet).all()


def test_telescope_train_scales_the_rates_but_not_the_thermal_rate():
    """Fails if a telescope element enters the thermal rate or misses a source rate.

    Closed form (rule: total throughput is the telescope train times the
    configuration train): a half-throughput telescope element halves the planet,
    leakage and both zodi rates and leaves the thermal rate unchanged.
    Basis: four ulps for one product.
    """
    pupil = SimplePupil(circumscribed_diameter_m=DIAMETER_M, collecting_area_m2=AREA_M2)
    detector = IdealDetector(pixel_scale_arcsec=0.01, shape=(8, 8))
    warm = ox.WarmEmission(290.0, 0.638)
    bare = _read_fields(
        _selected(pupil, (ConstantThroughput(OPTICS),), detector, warm_emission=warm)
    )
    half = _read_fields(
        _selected(
            pupil,
            (ConstantThroughput(OPTICS),),
            detector,
            warm_emission=warm,
            telescope_elements=(ConstantThroughput(0.5),),
        )
    )
    rtol = float(ulps(4, 1.0))
    for name in ("planet", "star_leakage", "local_zodi", "exozodi"):
        assert np.all(bare[name] > 0)
        np.testing.assert_allclose(half[name], 0.5 * bare[name], rtol=rtol)
    assert np.all(bare["thermal"] > 0)
    np.testing.assert_allclose(half["thermal"], bare["thermal"], rtol=rtol)


def test_a_telescope_break_is_a_piece_edge_of_the_quadrature():
    """Fails if a telescope-only spectral break does not reach the quadrature.

    Exact: the break is the shared edge of two adjacent pieces, the piece count
    changes, and a step function at the break integrates to its closed form,
    which a rule with no edge there misses.
    Basis: four ulps for a four-node Gauss rule on a constant piece.
    """
    pupil = SimplePupil(circumscribed_diameter_m=DIAMETER_M, collecting_area_m2=AREA_M2)
    detector = IdealDetector(pixel_scale_arcsec=0.01, shape=(8, 8))
    plain = _selected(pupil, (ConstantThroughput(OPTICS),), detector)
    broken = _selected(
        pupil,
        (ConstantThroughput(OPTICS),),
        detector,
        telescope_elements=(_StepThroughput(break_nm=530.0),),
    )
    assert 530.0 in broken.spectral_breaks_nm()
    assert 530.0 not in plain.spectral_breaks_nm()
    without = Quadrature.build((BAND,), plain, order=4, field_lod=0)
    with_break = Quadrature.build((BAND,), broken, order=4, field_lod=0)
    assert len(without.pieces[0]) == 1 and len(with_break.pieces[0]) == 2
    (low, middle, _), (middle_again, high, _) = with_break.pieces[0]
    assert (low, middle, middle_again, high) == (500.0, 530.0, 530.0, 600.0)
    step = jnp.where(with_break.nodes_nm < 530.0, 0.9, 0.6)
    np.testing.assert_allclose(
        with_break.integrate(step),
        [30.0 * 0.9 + 70.0 * 0.6],
        rtol=float(ulps(4, 1.0)),
    )
    wrong = jnp.where(without.nodes_nm < 530.0, 0.9, 0.6)
    assert abs(float(without.integrate(wrong)[0]) - 69.0) > 1e-3


def _detector_pair():
    """Two configurations with different nonzero dark, clock-induced and read terms."""
    return tuple(
        ox.Detector(
            pixel_scale_arcsec=0.01,
            shape=(8, 8),
            dark_current_e_per_pixel_s=dark,
            clock_induced_charge_e_per_pixel_frame=cic,
            read_noise_e_rms=read,
        )
        for dark, cic, read in ((0.02, 0.003, 2.0), (0.11, 0.017, 5.0))
    )


def _two_configuration_observatory():
    pupil = SimplePupil(circumscribed_diameter_m=DIAMETER_M, collecting_area_m2=AREA_M2)
    first, second = _detector_pair()
    return ox.Observatory(
        ox.Telescope(pupil),
        tuple(
            ox.Instrument(
                name, attenuating_elements=(ConstantThroughput(OPTICS),), detector=d
            )
            for name, d in (("a", first), ("b", second))
        ),
    )


@pytest.mark.parametrize("name", ["a", "b"])
def test_exposure_time_uses_the_selected_configurations_own_detector(name):
    """Fails if the detector terms come from another configuration or are repeated.

    Closed form from the detector law, computed here from ideal electron rates:
    ``T = snr**2 (v + n (dark + (cic + read**2) / frame)) / s**2`` with signal
    rate ``s``, source variance rate ``v`` and pixel count ``n``, for a
    continuous live time and unit background factor. Basis: 64 ulps for the
    chain of sums from the rate record to the time.
    """
    observatory = _two_configuration_observatory()
    selected = observatory.select(name)
    detector = selected.detector
    scene, quadrature = _scene(), _quadrature()
    sources = _sources(scene, quadrature)
    frame, target = 60.0, 7.0
    args = (sources, _curves(), scene, selected, quadrature, EAST, NORTH, CONTRAST)
    result = jaxedith.planet_exposure_time(
        *args,
        target_snr=target,
        frame_time_s=frame,
        post_processing=ox.PostProcessing(background_variance_factor=1.0),
    )
    record = jaxedith.rates(*args[:-1], contrast=CONTRAST)
    ideal = ox.IdealDetector(pixel_scale_arcsec=0.01, shape=(8, 8)).electrons(record)
    signal = float(ideal.planet[0])
    variance = float(ideal.variance.total()[0])
    pixels = float(ideal.variance.n_pix[0])
    law = (
        float(detector.dark_current_e_per_pixel_s)
        + float(detector.clock_induced_charge_e_per_pixel_frame) / frame
        + float(detector.read_noise_e_rms) ** 2 / frame
    )
    expected = target**2 * (variance + pixels * law) / signal**2
    np.testing.assert_allclose(result.time_s[0], expected, rtol=float(ulps(64, 1.0)))
    snr = jaxedith.planet_snr(
        *args,
        time_s=result.time_s[0],
        frame_time_s=frame,
        post_processing=ox.PostProcessing(background_variance_factor=1.0),
    )
    np.testing.assert_allclose(snr[0], target, rtol=float(ulps(64, 1.0)))
    other = observatory.select("b" if name == "a" else "a").detector
    assert float(other.read_noise_e_rms) != float(detector.read_noise_e_rms)


def test_the_wrong_view_refusal_is_the_optixstuff_one():
    """Fails if an entry keeps its own wrong-typed-view check.

    Exact: no function named ``_require_selected`` in the package, and the
    entry points call ``optixstuff.require_selected``, whose ``TypeError``
    both entries raise for a bare ``Instrument``.
    """
    source = pathlib.Path(jaxedith.__file__).parent
    for path in source.rglob("*.py"):
        tree = ast.parse(path.read_text())
        names = {
            node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
        }
        assert "_require_selected" not in names, path
    scene, quadrature = _scene(), _quadrature()
    bare = _instrument().instrument
    unwrapped = inspect.unwrap(jaxedith.rates)
    with pytest.raises(TypeError) as local:
        unwrapped(
            _sources(scene, quadrature),
            _curves(),
            scene,
            bare,
            quadrature,
            EAST,
            NORTH,
            contrast=CONTRAST,
        )
    with pytest.raises(TypeError) as shared:
        ox.require_selected(bare)
    assert str(local.value) == str(shared.value)


def test_a_bare_instrument_is_refused_and_the_view_traces_once():
    """Fails if a bare ``Instrument`` is accepted, or the view retraces.

    Exact: ``TypeError`` naming ``select`` from every public entry; the view
    passes through ``eqx.filter_jit`` and ``jax.vmap`` over a batched collecting
    area with one trace (the pupil diameter is static).
    """
    scene, quadrature = _scene(), _quadrature()
    sources = _sources(scene, quadrature)
    bare = _instrument().instrument
    # The test-time annotation checker would refuse first; reach the entry's own check.
    rates, scene_rates, planet_snr, planet_exposure_time = (
        inspect.unwrap(function)
        for function in (
            jaxedith.rates,
            jaxedith.scene_rates,
            jaxedith.planet_snr,
            jaxedith.planet_exposure_time,
        )
    )
    # A bare instrument is refused as the wrong view.
    bare_other = _selected(
        _instrument().pupil,
        (ConstantThroughput(OPTICS),),
        IdealDetector(pixel_scale_arcsec=0.01, shape=(8, 8)),
    ).instrument
    exposure = dict(
        contrast=CONTRAST,
        frame_time_s=100.0,
        post_processing=ox.PostProcessing(background_variance_factor=1.0),
    )
    for call in (
        lambda: rates(
            sources,
            _curves(),
            scene,
            bare,
            quadrature,
            EAST,
            NORTH,
            contrast=CONTRAST,
        ),
        lambda: scene_rates(
            _curves(),
            scene,
            bare,
            quadrature,
            jnp.array([0.0]),
            resolution=_resolution(scene, quadrature),
        ),
        lambda: planet_snr(
            sources,
            _curves(),
            scene,
            bare_other,
            quadrature,
            EAST,
            NORTH,
            time_s=3600.0,
            **exposure,
        ),
        lambda: planet_exposure_time(
            sources,
            _curves(),
            scene,
            bare_other,
            quadrature,
            EAST,
            NORTH,
            target_snr=5.0,
            **exposure,
        ),
    ):
        with pytest.raises(TypeError, match=r"observatory\.select\(name\)"):
            call()
    traces = []

    @eqx.filter_jit
    def read(area):
        traces.append(1)
        selected = _instrument(area=area)
        return jaxedith.rates(
            sources,
            _curves(),
            scene,
            selected,
            quadrature,
            EAST,
            NORTH,
            contrast=CONTRAST,
        ).planet

    batched = jax.vmap(read)(AREA_M2 * jnp.ones(3))
    assert batched.shape == (3, 1, 1) and np.isfinite(batched).all()
    assert len(traces) == 1


def test_the_curve_only_route_leaves_the_pupil_identity_unverified():
    """Fails if detached curves start refusing a pupil of another identity.

    Two pupils of equal diameter with different identifiers read the same curves
    with equal results: the route checks the frame diameter only, as the
    ``rates`` docstring states.
    """
    assert "identity of the" in jaxedith.rates.__doc__.replace("\n    ", " ")
    reads = []
    for pupil_id in ("alpha", "beta"):
        pupil = SimplePupil(
            circumscribed_diameter_m=DIAMETER_M,
            collecting_area_m2=AREA_M2,
            pupil_id=pupil_id,
        )
        selected = _selected(
            pupil,
            (ConstantThroughput(OPTICS),),
            IdealDetector(pixel_scale_arcsec=0.01, shape=(8, 8)),
        )
        reads.append(_read(instrument=selected).planet)
    np.testing.assert_array_equal(reads[0], reads[1])


def _target_scene(k):
    """A two-planet scene that differs with ``k`` in values only."""
    scene = _two_planet_scene()
    f = float(k)
    return Scene.from_classical(
        FlatStar(flux_phot_per_nm_m2=FLUX * (1.0 + 0.07 * f)),
        scene.planets,
        star_mass_Msun=0.8 + 0.04 * f,
        planet_mass_Msun=jnp.array([3e-6, 1e-5]),
        dist_pc=DIST_PC * (1.0 + 0.11 * f),
        epoch=Epoch(2451545.0),
        ra_deg=100.0 + 9.0 * f,
        dec_deg=-20.0 + 3.0 * f,
        a_AU=jnp.array([1.0 + 0.05 * f, 2.0 - 0.03 * f]),
        e=jnp.array([0.0, 0.1]),
        W_rad=0.1 * f,
        i_rad=jnp.array([0.3 + 0.05 * f, 0.6]),
        w_rad=0.2 * f,
        M0_rad=jnp.array([0.4 * f, 1.0 + 0.3 * f]),
        disk=AYOExozodi(level_zodis=3.0 + 0.2 * f),
        local_zodi=AYOZodi(),
    )


# Observed maximum relative differences between the compiled and eager reads over
# the 150-target yield set (12 epochs), in ulps of the lane's precision: rates 66
# (float32) and 68 (float64), exposure time 125 and 140. XLA fuses and contracts
# multiply-adds in the compiled program; no sum is reordered. Each bound is about
# four times the largest observed.
def _per_trial(fn, record):
    """Map ``fn`` over the trailing batch axes of a batched ``Rates``.

    A ``Rates`` is one trial with a scalar status word, so detector methods
    that rebuild one run inside the map, as ``scene_rates`` itself does.
    """
    axes = jax.tree.map(lambda _: -1, record)
    for where in (
        lambda r: (r.quadrature, r.field_sources),
        lambda r: (r.variance.quadrature, r.variance.field_sources),
    ):
        axes = eqx.tree_at(where, axes, (None, None), is_leaf=lambda x: x is None)
    for _ in record.batch_shape:
        fn = jax.vmap(fn, in_axes=(axes,), out_axes=-1)
    return fn(record)


_COMPILED_ULPS = 256
_COMPILED_ULPS_TIME = 512


@pytest.mark.medium(
    reason="The eager reference dispatches every op, about 4 s per target"
)
def test_compiled_scene_rates_equal_the_eager_read_over_a_target_set():
    """Fails if the compiled core of scene_rates differs from the eager read.

    Basis: floating-point. Two targets that differ in distance, orbits, star
    flux and zodi level, three epochs and two bands, every field of ``Rates``
    and of its ``variance`` compared with the same function run with jit
    disabled. The only change is compilation, which may contract multiply-adds
    with no sum reordered, so the bound is ``ulps(256, x)`` on each rate and
    ``ulps(512, x)`` on the exposure time to SNR 7, about four times the
    largest difference seen over a 150-target set in each lane.

    This test compares one code path with itself, so it cannot catch a wrong
    physics term: a dropped factor changes both sides alike. It detects only
    faults of the compiled route (a stale baked constant, a static or traced
    mix-up, fusion beyond the bound). ``tests/test_rates.py`` (the analytic
    rate and aperture tests above) and ``tests/test_sources.py`` pin the
    physics through the compiled route.
    """
    curves, instrument = _curves(), _instrument()
    quadrature = _quadrature((BAND, Band(600.0, 700.0)))
    times = jnp.linspace(0.0, 730.0, 3)
    for k in range(2):
        scene = _target_scene(k)
        resolution = _resolution(scene, quadrature)
        args = (curves, scene, instrument, quadrature, times)
        got = jaxedith.scene_rates(*args, resolution=resolution)
        with jax.disable_jit():
            want = jaxedith.scene_rates(*args, resolution=resolution)
        for record, expected in ((got, want), (got.variance, want.variance)):
            for name in (*_READ_NAMES, "n_pix"):
                np.testing.assert_allclose(
                    getattr(record, name),
                    getattr(expected, name),
                    rtol=float(ulps(_COMPILED_ULPS, 1.0)),
                    atol=0,
                )
            np.testing.assert_array_equal(record.supported, expected.supported)
        times_s = [
            _per_trial(
                lambda trial: (
                    ox.exposure_time(
                        instrument.detector.electrons(trial),
                        instrument.detector,
                        7.0,
                        frame_time_s=1000.0,
                        post_processing=ox.PostProcessing(
                            speckle_residual_fraction=0.0,
                            exozodi_residual_fraction=0.0,
                            background_variance_factor=1.0,
                        ),
                    ).time_s
                ),
                read,
            )
            for read in (got, want)
        ]
        np.testing.assert_allclose(
            times_s[0],
            times_s[1],
            rtol=float(ulps(_COMPILED_ULPS_TIME, 1.0)),
            atol=0,
            equal_nan=True,
        )


def test_batched_rates_reach_the_detector_one_trial_at_a_time():
    """Fails if a batched record is rebuilt with a batched status word.

    Basis: exact bit words. One lane of a (planets, times) batch carries an
    upstream status bit; mapped over the batch, the detector returns that bit
    in that lane only, and handed the whole batch it refuses it.
    """
    scene = _target_scene(0)
    quadrature = _quadrature((BAND, Band(600.0, 700.0)))
    record = jaxedith.scene_rates(
        _curves(),
        scene,
        _instrument(),
        quadrature,
        jnp.linspace(0.0, 730.0, 3),
        resolution=_resolution(scene, quadrature),
    )
    detector = _instrument().detector
    batch = record.batch_shape
    word = jnp.zeros(batch, dtype=jnp.int32).at[0, 1].set(4)
    flagged = eqx.tree_at(lambda r: (r.status, r.variance.status), record, (word, word))
    with pytest.raises(ValueError, match="scalar trial word"):
        detector.electrons(flagged)
    status = _per_trial(lambda trial: detector.electrons(trial).status, flagged)
    np.testing.assert_array_equal(status, word)


def test_photon_counting_frame_time_maps_a_batched_record_over_its_trials():
    """Fails if a scene read gives a different frame time than its scalar reads.

    Also fails if a trial with a nonzero status word gets a finite frame time:
    its rates are not usable, so its cadence is NaN in every band.

    Basis: the same arithmetic per trial, so ``ulps(8, x)``. The record is a
    ``scene_rates`` batch in photons, with one lane flagged.
    """
    scene = _target_scene(0)
    quadrature = _quadrature((BAND, Band(600.0, 700.0)))
    record = jaxedith.scene_rates(
        _curves(),
        scene,
        _instrument(),
        quadrature,
        jnp.linspace(0.0, 730.0, 3),
        resolution=_resolution(scene, quadrature),
    )
    word = jnp.zeros(record.batch_shape, dtype=jnp.int32).at[0, 1].set(4)
    record = eqx.tree_at(lambda r: (r.status, r.variance.status), record, (word, word))
    detector = _instrument().detector
    frame = jaxedith.photon_counting_frame_time(record, detector)
    assert frame.shape == (2, *record.batch_shape)
    want = _per_trial(
        lambda trial: jaxedith.photon_counting_frame_time(trial, detector), record
    )
    np.testing.assert_array_equal(
        jnp.isnan(frame), jnp.broadcast_to(word != 0, frame.shape)
    )
    np.testing.assert_allclose(
        frame, want, rtol=float(ulps(8, jnp.ones((), frame.dtype))), atol=0
    )


def test_photon_counting_frame_time_maps_batched_field_sources():
    """Fails if a trial does not get its own field source rates.

    Eight ULPs cover the one-node integration, the sum, and the occupancy
    calculation for the batched and individual reads.
    """
    quadrature = _quadrature((BAND, Band(600.0, 650.0)))
    detector = _instrument().detector
    planet = jnp.array([[0.01], [0.02]])
    field = jnp.array([[[0.1], [0.2]], [[0.4], [0.5]], [[0.6], [0.9]]])
    pixel_counts = jnp.array([20.0, 40.0])

    def trial(field_sources):
        variance = ox.Rates(
            quadrature,
            "electron",
            planet=0.5 * planet,
            field_sources=0.5 * field_sources,
            n_pix=0.5 * pixel_counts,
        )
        return ox.Rates(
            quadrature,
            "electron",
            planet=planet,
            field_sources=field_sources,
            n_pix=pixel_counts,
            variance=variance,
        )

    axes = jax.tree.map(lambda _: -1, trial(field[0]))
    axes = eqx.tree_at(
        lambda r: (r.quadrature, r.variance.quadrature), axes, (None, None)
    )
    record = jax.vmap(trial, out_axes=axes)(field)
    frame = jaxedith.photon_counting_frame_time(record, detector)
    want = jnp.stack(
        [jaxedith.photon_counting_frame_time(trial(term), detector) for term in field],
        axis=-1,
    )
    assert frame.shape == want.shape
    np.testing.assert_allclose(
        frame, want, rtol=float(ulps(8, jnp.ones((), frame.dtype))), atol=0
    )


def test_photon_counting_frame_time_maps_a_field_only_batch():
    """Fails if a batch with no planet term pairs a trial with every field term.

    The absent planet term maps to shape ``(3,)`` while the field term is
    ``(W, Q, 3)``, so the two ranks differ although both carry the trial axis.
    Eight ULPs cover the one-node integration, the sum, and the occupancy
    calculation for the batched and individual reads.
    """
    quadrature = _quadrature((BAND, Band(600.0, 650.0)))
    detector = _instrument().detector
    field = jnp.array([[[0.1], [0.2]], [[0.4], [0.5]], [[0.6], [0.9]]])
    pixel_counts = jnp.array([20.0, 40.0])

    def trial(field_sources):
        return ox.Rates(
            quadrature, "electron", field_sources=field_sources, n_pix=pixel_counts
        )

    axes = jax.tree.map(lambda _: -1, trial(field[0]))
    axes = eqx.tree_at(lambda r: r.quadrature, axes, None)
    record = jax.vmap(trial, out_axes=axes)(field)
    frame = jaxedith.photon_counting_frame_time(record, detector)
    want = jnp.stack(
        [jaxedith.photon_counting_frame_time(trial(term), detector) for term in field],
        axis=-1,
    )
    assert frame.shape == want.shape
    np.testing.assert_allclose(
        frame, want, rtol=float(ulps(8, jnp.ones((), frame.dtype))), atol=0
    )


@pytest.mark.parametrize("shared", ["full_rank_field", "band_field", "variance_pixels"])
def test_photon_counting_frame_time_broadcasts_shared_terms(shared):
    """Fails if a term shared by the trials is mapped over or misaligned.

    The three trials of a planet term ``(W, Q, 3)`` share one field term held
    as ``(W, Q, 1)`` or ``(W, Q)``, or one variance pixel count ``(W,)``, so
    each trial reads the shared term with its bands on the leading axis. Eight
    ULPs cover the one-node integration, the sum, and the occupancy
    calculation for the batched and individual reads.
    """
    quadrature = _quadrature((BAND, Band(600.0, 650.0)))
    detector = _instrument().detector
    planets = jnp.array([[[0.01], [0.02]], [[0.03], [0.05]], [[0.04], [0.07]]])
    field = jnp.array([[0.1], [0.4]])
    pixel_counts = jnp.array([20.0, 40.0])

    def trial(planet):
        variance = ox.Rates(
            quadrature,
            "electron",
            planet=0.5 * planet,
            field_sources=0.5 * field,
            n_pix=0.5 * pixel_counts,
        )
        return ox.Rates(
            quadrature,
            "electron",
            planet=planet,
            field_sources=field,
            n_pix=pixel_counts,
            variance=variance,
        )

    axes = jax.tree.map(lambda _: -1, trial(planets[0]))
    axes = eqx.tree_at(
        lambda r: (r.quadrature, r.variance.quadrature), axes, (None, None)
    )
    record = jax.vmap(trial, out_axes=axes)(planets)
    if shared == "variance_pixels":
        record = eqx.tree_at(lambda r: r.variance.n_pix, record, 0.5 * pixel_counts)
    else:
        held = field[..., None] if shared == "full_rank_field" else field
        record = eqx.tree_at(
            lambda r: (r.field_sources, r.variance.field_sources),
            record,
            (held, 0.5 * held),
        )
    frame = jaxedith.photon_counting_frame_time(record, detector)
    want = jnp.stack(
        [jaxedith.photon_counting_frame_time(trial(p), detector) for p in planets],
        axis=-1,
    )
    assert frame.shape == want.shape
    np.testing.assert_allclose(
        frame, want, rtol=float(ulps(8, jnp.ones((), frame.dtype))), atol=0
    )


_READ_NAMES = ("planet", "star_leakage", "local_zodi", "exozodi")


def test_scene_rates_compiles_once_across_targets_and_epochs(monkeypatch):
    """Fails if targets or epochs that differ only in value retrace the core.

    Counts traces, not compiles: ``Scene.sources`` runs once per trace of the
    compiled core. Ten targets and two epoch vectors of thirteen epochs give
    one trace; an epoch vector of nineteen epochs gives exactly one more. No
    other test uses these epoch counts, so the count does not depend on test
    order.
    """
    seen = []
    original = Scene.sources

    def counting(self, quadrature, resolution, time_d, **kwargs):
        seen.append(jnp.shape(time_d))
        return original(self, quadrature, resolution, time_d, **kwargs)

    monkeypatch.setattr(Scene, "sources", counting)
    curves, instrument = _curves(), _instrument()
    quadrature = _quadrature((BAND, Band(600.0, 700.0)))
    for k in range(10):
        scene = _target_scene(k)
        resolution = _resolution(scene, quadrature)
        for times in (jnp.linspace(0.0, 700.0, 13), jnp.linspace(5.0, 720.0, 13) + k):
            jaxedith.scene_rates(
                curves, scene, instrument, quadrature, times, resolution=resolution
            )
    assert seen == [(13,)]
    scene = _target_scene(3)
    jaxedith.scene_rates(
        curves,
        scene,
        instrument,
        quadrature,
        jnp.linspace(0.0, 700.0, 19),
        resolution=_resolution(scene, quadrature),
    )
    assert seen == [(13,), (19,)]


def test_the_read_time_comes_from_sources_and_a_pair_cannot_disagree():
    """Fails if a time is taken beside ``sources`` or a record of other times is read.

    Exact. ``time_d`` is no longer a keyword of the three scalar calculators; a
    record of two times is refused naming its shapes; and the rate read from a
    record built at a later time agrees with that column of ``scene_rates`` to
    16 ULPs (the compiled map fuses differently).
    """
    scene, quadrature = _two_planet_scene(), _quadrature()
    resolution = _resolution(scene, quadrature)
    times = jnp.array([0.0, 40.0])
    both = scene.sources(quadrature, resolution, times)
    one = scene.sources(quadrature, resolution, times[1])
    np.testing.assert_array_equal(one.times_d, times[1:])
    east, north = scene.positions(times)
    args = (_curves(), scene, _instrument(), quadrature, east[0, 1], north[0, 1])
    required = dict(
        target_snr=7.0,
        time_s=3600.0,
        frame_time_s=100.0,
        post_processing=ox.PostProcessing(background_variance_factor=1.0),
    )
    for function, names in (
        (jaxedith.rates, ()),
        (jaxedith.planet_snr, ("time_s", "frame_time_s", "post_processing")),
        (
            jaxedith.planet_exposure_time,
            ("target_snr", "frame_time_s", "post_processing"),
        ),
    ):
        given = {name: required[name] for name in names}
        with pytest.raises(TypeError, match="time_d"):
            function(one, *args, contrast=CONTRAST, time_d=times[1], **given)
    with pytest.raises(ValueError, match=r"times of shape \(2,\)"):
        jaxedith.rates(
            both,
            *args,
            contrast=CONTRAST,
        )
    got = jaxedith.rates(
        one,
        *args,
        contrast=CONTRAST,
    )
    every = jaxedith.scene_rates(
        _curves(), scene, _instrument(), quadrature, times, resolution=resolution
    )
    assert float(got.exozodi[0, 0]) > 0
    np.testing.assert_allclose(
        got.exozodi[:, :], every.exozodi[:, :, 0, 1], rtol=float(ulps(16, 1.0))
    )
