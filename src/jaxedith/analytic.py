"""Analytic aperture rates from performance curves, a scene and an instrument.

:func:`rates` evaluates the scalar terms of the AYO and pyEDITH exposure-time
calculators with the read of the image path: star leakage, local zodi, exozodi
and planet rates are products of a collecting area, a throughput, a source
radiance and the aperture, evaluated once per spectral node. The result is an
``optixstuff.Rates`` that ``optixstuff.snr`` and ``optixstuff.exposure_time``
reduce to a signal-to-noise ratio or a time.

Thermal emission is read from ``SelectedInstrument.warm_emission`` and is zero
when the selected configuration has none. The analytic curves do not model the
light of field point sources or field galaxies, so a scene that carries any
(a ``valid`` slot) is refused rather than read with that light dropped.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optixstuff as ox
from hwoutils.conversions import arcsec_to_rad
from hwoutils.leaves import is_traced
from hwoutils.numerics import COARSEST, roundoff
from hwoutils.precision import like
from jax import Array
from jax.typing import ArrayLike
from optixstuff import (
    AbstractDetector,
    ExposureTime,
    PerformanceCurves,
    PostProcessing,
    Quadrature,
    Rates,
    Resolution,
    SelectedInstrument,
    require_selected,
)
from skyscapes import Scene
from skyscapes.scene import Sources

# A photon-counting EMCCD is run at 1 / 6.73 electrons per pixel per frame.
_OCCUPANCY_DIVISOR = 6.73
_READ_FIELDS = ("planet", "star_leakage", "local_zodi", "exozodi", "thermal")


def _refuse_field_light(scene):
    """Refuse a scene whose field point sources or galaxies carry light.

    A component whose slots are all padded (``valid`` False) carries none and is
    read; a traced ``valid`` counts as lit.
    """
    lit = [
        name
        for name in ("field_sources", "field_galaxies")
        if (component := getattr(scene, name)) is not None
        and (is_traced(component.valid) or bool(np.any(np.asarray(component.valid))))
    ]
    if lit:
        raise NotImplementedError(
            f"the analytic rates do not model the scene's {' and '.join(lit)}, so "
            "they would drop their light; read the scene's images with "
            "coronagraphoto.photon_rates or expected"
        )


def _curves_for_bands(curves, bands, scene):
    """Expand a shared record and check the scene's sources against it.

    Extended sources need sky profiles, and field light is refused.
    """
    _refuse_field_light(scene)
    per_band = curves if isinstance(curves, tuple) else (curves,) * len(bands)
    if len(per_band) != len(bands):
        raise ValueError("curves must be one record or one per band of the quadrature")
    if scene.disk is not None or scene.local_zodi is not None:
        for index, (band, record) in enumerate(zip(bands, per_band, strict=True)):
            if record.uniform_sky is None:
                raise ValueError(
                    f"band {index} ({band.center_nm} nm): the curves carry no "
                    "uniform_sky profile, which a scene with a disk or a local "
                    "zodi needs"
                )
    return per_band


def _moments(record, separation, diameter, squared):
    """Return throughput, core area and leakage density, as means or squared weights.

    The leakage density is read at ``diameter``, the star's angular diameter
    in lambda/D at the observing band centre.
    """
    suffix = "_variance" if squared else ""
    return (
        record.evaluate(f"throughput{suffix}", separation),
        record.evaluate(f"core_area{suffix}_lod2", separation),
        record.evaluate(f"leakage_density{suffix}_lod2", separation, diameter),
    )


def _radial_support(angle, axes, extent, lod_arcsec):
    """Intersect the measured domains, then test on the float32 arcsec grid."""
    # The axes are static float64 host grids: intersect them on the host
    # through the nonempty check, the same in both precisions.
    curve, *sky = (np.asarray(axis, dtype=np.float64) for axis in axes)
    low, high = curve[0], np.minimum(curve[-1], np.float64(extent))
    for axis in sky:
        low, high = np.maximum(low, axis[0]), np.minimum(high, axis[-1])
    nonempty = (extent >= 0) & (low <= high)

    scale = np.float64(lod_arcsec)
    low = jnp.asarray(low * scale, dtype=COARSEST)
    high = jnp.asarray(high * scale, dtype=COARSEST)
    # Near either bound the residual is exact on the decision grid. Allow
    # roundoff from hypot and the endpoint's angular conversion.
    return (
        nonempty
        & jnp.isfinite(angle)
        & (low - angle <= roundoff(jnp.abs(low), n_ops=2))
        & (angle - high <= roundoff(jnp.abs(high), n_ops=2))
    )


def _terms(
    moments, gain, star, zodi, disk, sky, contrast, planet, thermal, solid_angle
):
    """Return the node fields of one band, each of shape (Q,).

    ``moments`` is (throughput, core area, leakage density) in the same
    statistic, mean or squared weight, ``thermal`` the warm telescope's photon
    rate per steradian and ``solid_angle`` the aperture in sr.
    """
    throughput, area, density = moments
    flux = gain * star
    return dict(
        planet=(gain * planet if contrast is None else flux * contrast) * throughput,
        star_leakage=flux * density * area,
        local_zodi=gain * zodi * sky * solid_angle,
        exozodi=gain * disk * sky * solid_angle,
        thermal=thermal * solid_angle,
    )


def _at_time(sources: Sources, index) -> Sources:
    """Return ``sources`` holding only the time at ``index``, which may be traced."""
    held = jnp.take(sources.unscaled_star, index, axis=-1)[..., None]
    sources = eqx.tree_at(lambda s: s.unscaled_star, sources, held)
    if sources.local_zodi is not None:
        zodi = jnp.take(sources.local_zodi, index, axis=-1)[..., None]
        sources = eqx.tree_at(lambda s: s.local_zodi, sources, zodi)
    return sources


def rates(
    curves: PerformanceCurves | tuple[PerformanceCurves, ...],
    scene: Scene,
    selected: SelectedInstrument,
    quadrature: Quadrature,
    east_arcsec: ArrayLike,
    north_arcsec: ArrayLike,
    *,
    contrast: ArrayLike | None = None,
    planet: ArrayLike | None = None,
    time_d: ArrayLike,
    sources: Sources,
) -> Rates:
    """Return one planet's aperture rates in photons/s/nm, fields ``(W, Q)``.

    The planet sits ``east_arcsec`` east and ``north_arcsec`` north of the
    star, the order and meaning of ``coronagraphoto.aperture_rates``, with
    exactly one of ``planet`` (photon flux density in photons/s/m^2/nm) or
    ``contrast`` (planet-to-star flux ratio), scalar or broadcastable to
    ``(W, Q)``. Per node, with collecting area ``A``, system throughput ``T``,
    star photon flux density ``F``, planet photon flux density ``P`` and ``s``
    the separation in lambda/D at the band center:

    - ``planet = A T P throughput(s)`` or ``A T F contrast throughput(s)``
    - ``star_leakage = A T F leakage_density(s) core_area(s)``
    - ``local_zodi = A T L_zodi sky(s) Omega``
    - ``exozodi = A T L_disk sky(s) Omega``
    - ``thermal = A_geo e B Omega``

    with ``Omega = core_area(s) (lambda_c / D)**2`` the aperture solid angle,
    ``L_zodi`` the scene's local-zodi radiance and ``L_disk`` the disk radiance
    at the aperture centre. ``thermal`` is the warm telescope's own emission,
    pyEDITH's ``calculate_CRbth``: ``B`` the Planck photon radiance at the
    temperature of ``selected.warm_emission``, ``e`` its effective emissivity
    (warm emissivity times cold transmission) and ``A_geo`` the geometric
    collecting area, with no system throughput and no flux scale (see
    ``SelectedInstrument.thermal_photon_rate_per_sr``). Telescope elements
    multiply into the throughput only, never into this term. It is zero for a
    configuration without ``warm_emission``, the default. ``optixstuff`` owns the
    description; ``jaxedith`` and the image path of ``coronagraphoto`` both
    fill the term.
    ``n_pix`` is ``Omega`` over the detector pixel solid angle, and
    ``variance`` holds the same terms from the squared-weight moments of the
    curves. Detector yield is not applied: the record is
    photons, and ``detector.electrons`` applies QE and survival once.

    ``curves`` is one ``PerformanceCurves`` or a tuple with one per band of
    ``quadrature``, measured for this telescope. The leakage is read at the
    star's angular diameter (``sources.star_diameter_arcsec``) in lambda/D.
    A record of one profile that carries its diameter (``stellar_diameters_lod``
    set) raises for a star of a different diameter.
    A record with ``stellar_diameters_lod=None`` has no provenance to check and
    is read for any star unchecked; the caller vouches for it. The separation,
    the aperture solid angle and the stellar diameter are read at the band centre.

    ``selected`` is ``observatory.select(name)``, a view held only for the call.
    A bare ``optixstuff.Instrument`` raises ``TypeError``, because only the view
    knows the telescope pupil. ``time_d`` is days from the scene epoch and no
    exposure event is taken. From an event, ``selected`` is
    ``observatory.select(exposure.instrument)``, ``time_d`` is
    ``exposure.on_epoch(scene.epoch).time_d`` and the quadrature is
    ``sampling.quadrature``.

    Curves supplied separately carry no pupil identity, so the route checks the
    frame diameter against ``selected.pupil`` only and the identity of the
    pupil is unverified.

    The function reads no source spectrum. ``F``, ``L_zodi`` and the star the
    disk is defined against are the node-effective rows of ``sources``, from
    ``scene.sources(quadrature, resolution, time_d)`` at the one time read
    here, so a tabulated star or local zodi is integrated exactly over each
    band however few nodes it has. A scene read should pass the planet's
    node-effective photon flux density from ``sources.planets`` as ``planet``.
    ``contrast`` states a hypothesis relative to ``sources.star``; a scalar
    is exact for a contrast that does not vary across the band. Build the quadrature
    with ``Quadrature.build(bands, *models, field_lod=0)``: the curves are read
    at the band-centre lambda/D for every node, so the response sets no
    extra nodes. Under a different ``field_lod`` the result is the same to
    quadrature accuracy and costs more nodes.

    At a given stellar diameter the leakage curve is a function of separation
    alone, so the position angle of the planet is never used. What
    ``leakage_density`` means at a separation depends on how the record was
    made. For a rotationally symmetric (1D) product it is the aperture
    leakage, the same at every angle. For a 2D product prepared by yippy with
    its default rule (``aperture_ring_mean``) it is the exact-coverage aperture
    averaged over position angle at that separation, the roll-averaged
    leakage and not the value at the planet's own angle; with ``aperture_mean``
    it is the aperture on the +x axis only. Where the leakage at a specific
    planet position angle and roll is wanted, read it from the image or
    aperture-record route (``coronagraphoto.aperture_record``), which agrees
    with a roll average of this read and gives the single-angle value.

    The curves route reads every product at the observing band centre,
    following the yield-code recipe. For a band-averaged product this is the
    reading specified by Stark and Krist (2019), "Standardized Coronagraph
    Parameters for Input into Yield Calculations". For a single-wavelength
    product it approximates the chromatic change in image scale across the
    observing band by fixing the aperture in angle.
    The support interval is the intersection of the curve sample span and
    the separations where the aperture fits inside ``data_extent_lod``. A
    scene with a disk or local zodi also intersects the span of the sky
    profile, which it requires on each band's record. A nonempty interval
    includes its endpoints, with a two-operation roundoff allowance for
    the radial norm and angular conversion on the float32 arcsec grid in both
    lanes. Outside support every rate is zero and ``Rates.supported`` is
    False, so ``optixstuff.snr`` and ``exposure_time`` return NaN there.
    Sky transmission is read from each band's ``PerformanceCurves.uniform_sky``
    at its band-centre separation in lambda/D. The read omits the instrument's
    coronagraph slot, speckle field and channel multiplier. A scene whose field
    point sources or field galaxies carry light (any ``valid`` slot) raises
    NotImplementedError: the curves do not model that light.

    ``time_d`` is days from the scene epoch. The function is a pure scalar
    read; batch it with ``jax.vmap`` over position and planet flux or contrast,
    or read a whole scene with :func:`scene_rates`.

    Args:
        curves: Performance curves measured for this telescope, one
            record or a tuple with one per band of ``quadrature``. Each band
            reads sky transmission from its record.
        scene: Scene holding the star, the planets and any disk or local zodi.
        selected: Selected instrument, ``observatory.select(name)``, supplying
            the collecting area, detector pixel scale and any warm emission.
        quadrature: Spectral bands and their wavelength nodes in nm.
        east_arcsec: Planet offset east of the star in arcsec.
        north_arcsec: Planet offset north of the star in arcsec.
        contrast: Planet-to-star hypothesis, scalar or broadcastable to
            ``(W, Q)``. Mutually exclusive with ``planet``.
        planet: Planet photon flux density in photons/s/m^2/nm, scalar or
            broadcastable to ``(W, Q)``. Mutually exclusive with ``contrast``.
        time_d: Time in days from the scene epoch.
        sources: Node-effective sources of ``scene`` on ``quadrature`` at
            ``time_d`` alone (shape ``T = 1``), from ``scene.sources``.

    Returns:
        Aperture rates in photons/s/nm with fields of shape ``(W, Q)``,
        ``n_pix`` of shape ``(W,)``, the squared-weight rates in ``variance``
        and the per-band ``supported`` flag.
    """
    require_selected(selected)
    if (contrast is None) == (planet is None):
        raise ValueError("give exactly one of contrast and planet")
    bands = quadrature.bands
    per_band = _curves_for_bands(curves, bands, scene)
    for record in {id(record): record for record in per_band}.values():
        ox.check_pupil_matches_frame(selected.pupil, record.frame, source="curves")

    time_d = jnp.asarray(time_d)
    east, north = jnp.asarray(east_arcsec), jnp.asarray(north_arcsec)
    nodes = quadrature.nodes_nm
    held = sources.unscaled_star.shape
    if held != (*nodes.shape, 1):
        raise ValueError(
            f"sources hold star rows of shape {held}; rates reads one time on "
            f"the nodes {nodes.shape}, so pass scene.sources(quadrature, "
            "resolution, time_d) for this quadrature and a single time"
        )

    def per_node(values):
        return jnp.broadcast_to(values, nodes.shape)

    gain = per_node(selected.effective_area_m2(nodes))
    star = per_node(sources.star[..., 0])
    disk = per_node(
        scene.photon_radiance_at(nodes, time_d, east, north, star=sources.node_star())
    )
    zodi = per_node(0.0 if sources.local_zodi is None else sources.local_zodi[..., 0])
    thermal = per_node(selected.thermal_photon_rate_per_sr(nodes))
    contrast = None if contrast is None else per_node(jnp.asarray(contrast))
    planet = None if planet is None else per_node(jnp.asarray(planet))
    pixel_arcsec2 = selected.detector.pixel_scale_arcsec**2
    angle = jnp.hypot(east, north)
    # Use the same coordinate resolution for support in both lanes.
    support_angle = jnp.hypot(east.astype(COARSEST), north.astype(COARSEST))
    extended = scene.disk is not None or scene.local_zodi is not None

    mean, variance, n_pix, n_pix_variance, supported = [], [], [], [], []
    for w, (band, record) in enumerate(zip(bands, per_band, strict=True)):
        lod_arcsec = record.frame.lod_to_arcsec(band.center_nm)
        separation = angle / lod_arcsec
        diameter = sources.star_diameter_arcsec / lod_arcsec
        first, last = record.separation_lod[0], record.separation_lod[-1]
        radius = getattr(record.rule, "radius_lod", 0.0)
        # Subtract the static lengths on the host before narrowing the limit.
        extent = record.data_extent_lod - float(radius)
        sky = 1.0
        axes = (record.separation_lod,)
        profile = record.uniform_sky if extended else None
        if profile is not None:
            low, high = profile.separation_lod[0], profile.separation_lod[-1]
            axes += (profile.separation_lod,)
            sky = profile.evaluate(
                jnp.clip(separation, like(low, separation), like(high, separation))
            )
        inside = _radial_support(support_angle, axes, extent, lod_arcsec)
        outside = ~inside
        # Read inside the table so values and gradients stay finite; the
        # unsupported reads are zeroed below.
        separation = jnp.clip(
            separation, like(first, separation), like(last, separation)
        )
        for squared, fields_out, pixels_out in (
            (False, mean, n_pix),
            (True, variance, n_pix_variance),
        ):
            throughput, area, density = _moments(record, separation, diameter, squared)
            solid_angle = area * arcsec_to_rad(lod_arcsec) ** 2
            fields = _terms(
                (throughput, area, density),
                gain[w],
                star[w],
                zodi[w],
                disk[w],
                sky,
                None if contrast is None else contrast[w],
                None if planet is None else planet[w],
                thermal[w],
                solid_angle,
            )
            fields_out.append(
                {name: jnp.where(outside, 0.0, v) for name, v in fields.items()}
            )
            pixels = area * lod_arcsec**2 / pixel_arcsec2
            pixels_out.append(jnp.where(outside, 0.0, pixels))
        supported.append(inside)

    def stack(fields):
        return {name: jnp.stack([band[name] for band in fields]) for name in fields[0]}

    flag = jnp.stack(supported)
    return Rates(
        quadrature,
        "photon",
        n_pix=jnp.stack(n_pix),
        variance=Rates(
            quadrature,
            "photon",
            n_pix=jnp.stack(n_pix_variance),
            supported=flag,
            **stack(variance),
        ),
        supported=flag,
        **stack(mean),
    )


def scene_rates(
    curves: PerformanceCurves | tuple[PerformanceCurves, ...],
    scene: Scene,
    selected: SelectedInstrument,
    quadrature: Quadrature,
    time_d: ArrayLike,
    *,
    resolution: Resolution,
) -> Rates:
    """Return every planet of a scene at every time, in photons/s/nm.

    A ``jax.vmap`` of :func:`rates` over the scene's planets and the times:
    positions come from ``scene.positions(time_d)``. The sources are read once,
    outside the map, with ``scene.sources(quadrature, resolution, time_d)``,
    and each planet's photon flux density is ``sources.planets`` at every spectral node
    of ``quadrature``, so a tabulated star or planet is integrated exactly over
    each band and nothing is recomputed per planet or time. Build the
    resolution on the host with
    ``Resolution.build(quadrature, *scene.spectral_tables())``, and the
    quadrature with ``field_lod=0`` (see :func:`rates`). It follows
    ``coronagraphoto.scene_aperture_rates``, so the two reads swap:
    ``time_d`` has shape ``(T,)``, days from the scene epoch, and the returned
    ``Rates`` has the band and node axes leading and the batch axes trailing.
    Fields have shape ``(W, Q, K, T)``, ``n_pix`` has shape ``(W, K, T)``, and
    ``variance`` holds the squared-weight rates. Pass it to
    ``optixstuff.snr`` or ``optixstuff.exposure_time``, which return one value
    per band, planet and time. A planet with ``scene.valid`` False reads zero
    in every field, so its exposure time is invalid, not a number. A scene with
    a batch of systems is not read; map this function over them. A scene with
    lit field point sources or field galaxies is refused, as in :func:`rates`.

    The read is compiled once and reused: scenes, curves and instruments that
    differ only in array values (distance, orbits, fluxes, throughputs) share
    one program. It retraces, and compiles again, on a changed quadrature
    size, epoch count or planet count, and on a new ``Band`` or ``Frame``,
    whose edges are Python floats and so static; a wavelength scan pays one
    compile per band.

    Each band reads the sky transmission profile on its curves, as in
    :func:`rates`. Every planet is read with the same aperture rule as
    :func:`rates`, so a planet the curves do not support reads zero with
    ``supported`` False, shape ``(W, K, T)``.

    Args:
        curves: Performance curves measured for this telescope, one
            record or a tuple with one per band of ``quadrature``. Each band
            reads sky transmission from its record.
        scene: Scene holding the star, the planets and any disk or local zodi.
        selected: Selected instrument, ``observatory.select(name)``, supplying
            the collecting area, detector pixel scale and any warm emission.
        quadrature: Spectral bands and their wavelength nodes in nm.
        time_d: Times in days from the scene epoch, shape ``(T,)``.
        resolution: Operators for the scene's tables on ``quadrature``.

    Returns:
        Aperture rates in photons/s/nm with fields of shape ``(W, Q, K, T)``,
        ``n_pix`` and ``supported`` of shape ``(W, K, T)``, and the
        squared-weight rates in ``variance``.
    """
    require_selected(selected)
    per_band = _curves_for_bands(curves, quadrature.bands, scene)
    time_d = jnp.asarray(time_d)
    if time_d.ndim != 1:
        raise ValueError("time_d must have shape (T,)")
    if scene.batch_shape:
        raise ValueError("scene_rates reads one system; vmap it over a batch")
    return _scene_rates_core(per_band, scene, selected, quadrature, time_d, resolution)


@eqx.filter_jit
def _scene_rates_core(
    per_band: tuple[PerformanceCurves, ...],
    scene: Scene,
    selected: SelectedInstrument,
    quadrature: Quadrature,
    time_d: Array,
    resolution: Resolution,
) -> Rates:
    """Compiled body of :func:`scene_rates`, after host validation.

    Array leaves are traced, so scenes that differ only in values share one
    program; it retraces on a changed quadrature size, epoch count, planet
    count, band or frame.
    """
    ephemeris = scene.ephemeris(time_d)
    east, north = scene.positions(time_d, ephemeris=ephemeris)
    sources = scene.sources(quadrature, resolution, time_d, ephemeris=ephemeris)
    planet = sources.planets

    def read(east_arcsec, north_arcsec, planet, time, index):
        record = rates(
            per_band,
            scene,
            selected,
            quadrature,
            east_arcsec,
            north_arcsec,
            planet=planet,
            time_d=time,
            sources=_at_time(sources, index),
        )
        return tuple(
            (*(getattr(r, name) for name in _READ_FIELDS), r.n_pix, r.supported)
            for r in (record, record.variance)
        )

    over_times = jax.vmap(read, in_axes=(0, 0, -1, 0, 0), out_axes=-1)
    mean, variance = jax.vmap(over_times, in_axes=(0, 0, -2, None, None), out_axes=-2)(
        east, north, planet, time_d, jnp.arange(time_d.size)
    )

    def build(values, variance=None):
        *fields, n_pix, supported = values
        fields = [jnp.where(scene.valid[:, None], v, 0.0) for v in fields]
        n_pix = jnp.where(scene.valid[:, None], n_pix, 0.0)
        return Rates(
            quadrature,
            "photon",
            **dict(zip(_READ_FIELDS, fields, strict=True)),
            n_pix=n_pix,
            variance=variance,
            supported=supported,
        )

    return build(mean, build(variance))


def planet_exposure_time(
    curves: PerformanceCurves | tuple[PerformanceCurves, ...],
    scene: Scene,
    selected: SelectedInstrument,
    quadrature: Quadrature,
    east_arcsec: ArrayLike,
    north_arcsec: ArrayLike,
    contrast: ArrayLike,
    *,
    time_d: ArrayLike,
    sources: Sources,
    target_snr: ArrayLike,
    frame_time_s: ArrayLike,
    post_processing: PostProcessing,
) -> ExposureTime:
    """Return the live time reaching ``target_snr`` for one planet.

    The one-call entry point for the scalar calculators, for the single planet
    at ``east_arcsec``, ``north_arcsec`` with ``contrast``; the scene's other
    planets are not read (:func:`scene_rates` reads all of them). It is
    ``optixstuff.exposure_time(rates(...), selected.detector, target_snr,
    frame_time_s=frame_time_s, post_processing=post_processing)`` and does no
    arithmetic of its own; see those functions for every argument and for the
    meaning of ``valid``.

    Args:
        curves: Performance curves measured for this telescope, one
            record or a tuple with one per band of ``quadrature``. Each band
            reads sky transmission from its record.
        scene: Scene holding the star, the planets and any disk or local zodi.
        selected: Selected instrument, ``observatory.select(name)``, supplying
            the collecting area, detector pixel scale and any warm emission.
        quadrature: Spectral bands and their wavelength nodes in nm.
        east_arcsec: Planet offset east of the star in arcsec.
        north_arcsec: Planet offset north of the star in arcsec.
        contrast: Planet-to-star flux ratio, a scalar or shape ``(W, Q)``.
        time_d: Time in days from the scene epoch.
        sources: Node-effective sources of ``scene`` on ``quadrature`` at
            ``time_d`` alone, from ``scene.sources``; see :func:`rates`.
        target_snr: Target S/N, a scalar or shape ``(W,)``.
        frame_time_s: Seconds per detector frame, a scalar or shape ``(W,)``.
        post_processing: Residual fractions and background variance factor of
            the speckle and exozodi subtraction.

    Returns:
        Continuous live seconds per band, shape ``(W,)``, with NaN and
        ``valid`` False where the target cannot be reached or the read is not
        ``Rates.supported``.
    """
    record = rates(
        curves,
        scene,
        selected,
        quadrature,
        east_arcsec,
        north_arcsec,
        contrast=contrast,
        time_d=time_d,
        sources=sources,
    )
    return ox.exposure_time(
        record,
        selected.detector,
        target_snr,
        frame_time_s=frame_time_s,
        post_processing=post_processing,
    )


def planet_snr(
    curves: PerformanceCurves | tuple[PerformanceCurves, ...],
    scene: Scene,
    selected: SelectedInstrument,
    quadrature: Quadrature,
    east_arcsec: ArrayLike,
    north_arcsec: ArrayLike,
    contrast: ArrayLike,
    *,
    time_d: ArrayLike,
    sources: Sources,
    time_s: ArrayLike,
    frame_time_s: ArrayLike,
    post_processing: PostProcessing,
) -> Array:
    """Return one planet's S/N per band after ``time_s`` live seconds.

    The planet is the one at ``east_arcsec``, ``north_arcsec`` with
    ``contrast``; the scene's other planets are not read. It is
    ``optixstuff.snr(rates(...), selected.detector, time_s,
    frame_time_s=frame_time_s, post_processing=post_processing)`` and does no
    arithmetic of its own.

    Args:
        curves: Performance curves measured for this telescope, one
            record or a tuple with one per band of ``quadrature``. Each band
            reads sky transmission from its record.
        scene: Scene holding the star, the planets and any disk or local zodi.
        selected: Selected instrument, ``observatory.select(name)``, supplying
            the collecting area, detector pixel scale and any warm emission.
        quadrature: Spectral bands and their wavelength nodes in nm.
        east_arcsec: Planet offset east of the star in arcsec.
        north_arcsec: Planet offset north of the star in arcsec.
        contrast: Planet-to-star flux ratio, a scalar or shape ``(W, Q)``.
        time_d: Time in days from the scene epoch.
        sources: Node-effective sources of ``scene`` on ``quadrature`` at
            ``time_d`` alone, from ``scene.sources``; see :func:`rates`.
        time_s: Live exposure time in seconds, a scalar or shape ``(W,)``.
        frame_time_s: Seconds per detector frame, a scalar or shape ``(W,)``.
        post_processing: Residual fractions and background variance factor of
            the speckle and exozodi subtraction.

    Returns:
        S/N per band, shape ``(W,)``, NaN where the read is not
        ``Rates.supported``.
    """
    record = rates(
        curves,
        scene,
        selected,
        quadrature,
        east_arcsec,
        north_arcsec,
        contrast=contrast,
        time_d=time_d,
        sources=sources,
    )
    return ox.snr(
        record,
        selected.detector,
        time_s,
        frame_time_s=frame_time_s,
        post_processing=post_processing,
    )


def photon_counting_frame_time(rates: Rates, detector: AbstractDetector) -> Array:
    """Return the photon-counting frame time per band, shape ``(W, *batch)`` seconds.

    The frame time at which a photon-counting EMCCD sees a mean of 1/6.73
    electrons per aperture pixel per frame, ``1 / (6.73 r)`` with ``r`` the
    electron rate of all sources, planet included, per aperture pixel (the
    cadence pyEDITH takes for clock-induced charge). ``rates`` is one aperture
    in photons/s/nm, electrons/s/nm or electrons/s with ``n_pix`` set.
    Spectral inputs are integrated over their bands. The batch axes are those
    of ``rates``: ``()`` for one aperture, ``(K, T)`` for a record from
    :func:`scene_rates`. ``optixstuff.snr`` and ``optixstuff.exposure_time``
    take a frame time that is a scalar or ``(W,)``, so a cadence per planet is a
    ``jax.vmap`` of the calculator over the batch axes.

    Args:
        rates: Aperture rates of one or more apertures, in photons/s/nm,
            electrons/s/nm or electrons/s, with ``n_pix`` set. A pixel count
            can be scalar, per band, or supplied for each aperture.
        detector: Detector whose yield converts photon rates to electrons.

    Returns:
        Frame time in seconds per band, shape ``(W, *batch)``.
    """
    if rates.n_pix is None:
        raise ValueError("rates must carry n_pix, the aperture's pixel count")
    if rates.carrier == "photon":
        electrons = detector.electrons(rates)
    else:
        electrons = rates.integrate() if rates.spectral else rates
    total = electrons.total()
    pixels = electrons.n_pix
    pixels = pixels.reshape(pixels.shape + (1,) * (total.ndim - pixels.ndim))
    per_pixel = total / pixels
    return 1.0 / (_OCCUPANCY_DIVISOR * per_pixel)
