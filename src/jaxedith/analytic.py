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

import os
import sys
from collections.abc import Mapping
from functools import partial
from typing import Any, Literal, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optixstuff as ox
from hwoutils.conversions import arcsec_to_rad
from hwoutils.leaves import is_concrete
from hwoutils.numerics import COARSEST, roundoff
from hwoutils.precision import like
from hwoutils.provenance import warn_unverified
from jax import Array
from jax.typing import ArrayLike
from skyscapes import Scene
from skyscapes.scene import Sources, check_sources

# A photon-counting EMCCD is run at 1 / 6.73 electrons per pixel per frame.
_OCCUPANCY_DIVISOR = 6.73


def _skip_frames():
    """Directories whose frames never take the blame for an unverified read.

    This package, plus jaxtyping when it is loaded: under its import hook the
    public functions are wrapped, and the wrapper frame sits between the caller
    and the function. jaxtyping is a test-time tool, so it is looked up in
    ``sys.modules`` rather than imported.
    """
    frames = [os.path.join(os.path.dirname(__file__), "")]
    hook = sys.modules.get("jaxtyping")
    if hook is not None and getattr(hook, "__file__", None):
        frames.append(os.path.join(os.path.dirname(hook.__file__), ""))
    return tuple(frames)


def _refuse_field_light(scene):
    """Refuse a scene whose field point sources or galaxies carry light."""
    lit = scene.field_light_components()
    if lit:
        raise NotImplementedError(
            f"the analytic rates do not model the scene's {' and '.join(lit)}, so "
            "they would drop their light; read the scene's images with "
            "coronagraphoto.photon_rates or expected"
        )


def _curves_for_bands(curves, bands, scene):
    """Expand a shared record and check the scene's sources against it.

    Extended sources need sky profiles, and field light is refused. Returns
    the record of each band and whether the scene has extended sources.
    """
    _refuse_field_light(scene)
    per_band = curves if isinstance(curves, tuple) else (curves,) * len(bands)
    if len(per_band) != len(bands):
        raise ValueError("curves must be one record or one per band of the quadrature")
    extended = scene.disk is not None or scene.local_zodi is not None
    if extended:
        for index, (band, record) in enumerate(zip(bands, per_band, strict=True)):
            if record.uniform_sky is None:
                raise ValueError(
                    f"band {index} ({band.center_nm} nm): the curves carry no "
                    "uniform_sky profile, which a scene with a disk or a local "
                    "zodi needs"
                )
    return per_band, extended


def _check_pupils(selected, per_band):
    """Check each distinct record's frame against the selected pupil."""
    for record in {id(record): record for record in per_band}.values():
        ox.check_pupil_matches_frame(selected.pupil, record.frame, source="curves")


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


class _Nodes(NamedTuple):
    """Per-node inputs of one band, each of shape (Q,).

    Attributes:
        gain: Effective collecting area in m^2.
        star: Star photon flux density.
        zodi: Local-zodi radiance.
        disk: Disk radiance at the aperture centre.
        thermal: Warm telescope photon rate per steradian.
        contrast: Planet-to-star flux ratio, None when ``planet`` is given.
        planet: Planet photon flux density, None when ``contrast`` is given.
    """

    gain: Array
    star: Array
    zodi: Array
    disk: Array
    thermal: Array
    contrast: Array | None
    planet: Array | None


class _Geometry(NamedTuple):
    """Where one band reads its record.

    Attributes:
        lod_arcsec: One lambda/D at the band centre, in arcsec.
        separation: Planet separation in lambda/D, clipped into the table.
        diameter: Star diameter in lambda/D.
        sky: Sky transmission at the separation, 1.0 without extended sources.
        inside: Whether the read is inside the measured support.
    """

    lod_arcsec: Array
    separation: Array
    diameter: Array
    sky: Array | float
    inside: Array


def _terms(moments, node, sky, solid_angle):
    """Return the node fields of one band, each of shape (Q,).

    ``moments`` is (throughput, core area, leakage density) in the same
    statistic, mean or squared weight, and ``solid_angle`` the aperture in sr.
    """
    throughput, area, density = moments
    flux = node.gain * node.star
    planet = node.gain * node.planet if node.contrast is None else flux * node.contrast
    return dict(
        planet=planet * throughput,
        star_leakage=flux * density * area,
        local_zodi=node.gain * node.zodi * sky * solid_angle,
        exozodi=node.gain * node.disk * sky * solid_angle,
        thermal=node.thermal * solid_angle,
    )


def _band_geometry(record, band, sources, angle, support_angle, extended):
    """Return the separation, sky transmission and support of one band."""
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
    # Read inside the table so values and gradients stay finite; the
    # unsupported reads are zeroed by the caller.
    separation = jnp.clip(separation, like(first, separation), like(last, separation))
    return _Geometry(lod_arcsec, separation, diameter, sky, inside)


def _band_read(record, geometry, node, squared, keep, pixel_arcsec2):
    """Return one band's node fields and ``n_pix`` in one statistic.

    ``squared`` selects the squared-weight moments of ``record``. Where
    ``keep`` is False every field and the pixel count are zero.
    """
    lod_arcsec = geometry.lod_arcsec
    moments = _moments(record, geometry.separation, geometry.diameter, squared)
    area = moments[1]
    solid_angle = area * arcsec_to_rad(lod_arcsec) ** 2
    fields = _terms(moments, node, geometry.sky, solid_angle)
    fields["n_pix"] = area * lod_arcsec**2 / pixel_arcsec2
    return {name: jnp.where(keep, value, 0.0) for name, value in fields.items()}


def _at_time(sources: Sources, index) -> Sources:
    """Return ``sources`` holding only the time at ``index``, which may be traced."""
    held = jnp.take(sources.unscaled_star, index, axis=-1)[..., None]
    sources = eqx.tree_at(lambda s: s.unscaled_star, sources, held)
    held = jnp.take(sources.times_d, index, axis=-1)[..., None]
    sources = eqx.tree_at(lambda s: s.times_d, sources, held)
    if sources.local_zodi is not None:
        zodi = jnp.take(sources.local_zodi, index, axis=-1)[..., None]
        sources = eqx.tree_at(lambda s: s.local_zodi, sources, zodi)
    return sources


def rates(
    sources: Sources,
    curves: ox.PerformanceCurves | tuple[ox.PerformanceCurves, ...],
    scene: Scene,
    selected: ox.SelectedInstrument,
    quadrature: ox.Quadrature,
    east_arcsec: ArrayLike,
    north_arcsec: ArrayLike,
    *,
    contrast: ArrayLike | None = None,
    planet: ArrayLike | None = None,
) -> ox.Rates:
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
    knows the telescope pupil. The time of the read is ``sources.times_d``, days
    from the scene epoch, and no exposure event is taken. From an event,
    ``selected`` is ``observatory.select(exposure.instrument)``, ``sources`` is
    read at ``exposure.on_epoch(scene.epoch).time_d`` and the quadrature is
    ``sampling.quadrature``.

    Curves supplied separately carry no pupil identity, so the route checks the
    frame diameter against ``selected.pupil`` only and the identity of the
    pupil is unverified.

    The function reads no source spectrum. ``F``, ``L_zodi`` and the star the
    disk is defined against are the node-effective rows of ``sources``, from
    ``scene.sources(quadrature, resolution, time_d)`` at the one time it holds
    (``sources.times_d``), so a tabulated star or local zodi is integrated
    exactly over each band however few nodes it has. A scene read should pass
    the planet's node-effective photon flux density from ``sources.planets`` as
    ``planet``.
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

    ``sources`` is read first, beside the live ``scene`` and ``quadrature`` it
    was built from, and the pair is checked with
    ``skyscapes.scene.check_sources``: the star, the frame and the local zodi
    the record froze must be those of ``scene`` (the disk, the planets and the
    field sources are read live and not stamped), and the band rule must be
    ``quadrature``. A different scene or a rule with the same node count and
    other bands raises ``hwoutils.provenance.StampMismatchError``. Facts that
    cannot be verified (a record built under ``jax.jit``, or a record stored
    before the stamps existed) emit one ``hwoutils.provenance.UnverifiedWarning``
    on concrete inputs; under a trace the read is silent, so call
    ``check_sources`` on the host first. Turn the warning into an error for a
    strict run with
    ``warnings.simplefilter("error", hwoutils.provenance.UnverifiedWarning)``.
    Inputs closed over by a ``jax.jit`` or ``jax.vmap`` of the positions are
    still concrete, so the warning fires once per trace and names a line inside
    the traced function; check on the host first and filter it there if the
    labels are known.

    The function is a pure scalar read; batch it with ``jax.vmap`` over position
    and planet flux or contrast, or read a whole scene with :func:`scene_rates`.

    Args:
        sources: Node-effective sources of ``scene`` on ``quadrature`` at one
            time (``T = 1``), from ``scene.sources``. The record holds that
            time as ``sources.times_d``, the time of the read, so no time is
            given beside it.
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

    Returns:
        Aperture rates in photons/s/nm with fields of shape ``(W, Q)``,
        ``n_pix`` of shape ``(W,)``, the squared-weight rates in ``variance``
        and the per-band ``supported`` flag.

    Raises:
        ValueError: Both or neither of ``contrast`` and ``planet`` are given,
            or ``sources`` do not hold one time on the nodes of ``quadrature``.
        NotImplementedError: The scene has lit field sources or field galaxies.
        TypeError: ``selected`` is not the view of ``Observatory.select``.
        hwoutils.provenance.StampMismatchError: ``sources`` were built from
            another scene or band rule.

    Warns:
        hwoutils.provenance.UnverifiedWarning: Some build facts of ``sources``
            could not be verified on concrete inputs.
    """
    return _rates(
        sources,
        curves,
        scene,
        selected,
        quadrature,
        east_arcsec,
        north_arcsec,
        contrast=contrast,
        planet=planet,
    )


def _rates(
    sources,
    curves,
    scene,
    selected,
    quadrature,
    east_arcsec,
    north_arcsec,
    *,
    contrast,
    planet,
):
    """Body of :func:`rates`; the warning skips this package."""
    ox.require_selected(selected)
    if (contrast is None) == (planet is None):
        raise ValueError("give exactly one of contrast and planet")
    per_band, extended = _curves_for_bands(curves, quadrature.bands, scene)
    _check_pupils(selected, per_band)
    nodes = quadrature.nodes_nm
    held = sources.unscaled_star.shape
    if held != (*nodes.shape, 1) or sources.times_d.shape != (1,):
        raise ValueError(
            f"sources hold star rows of shape {held} at times of shape "
            f"{sources.times_d.shape}; rates reads one time on the nodes "
            f"{nodes.shape}, so pass scene.sources(quadrature, resolution, "
            "time_d) for this quadrature and a single time"
        )
    unverified = check_sources(sources, scene, quadrature)
    if is_concrete(sources, scene, quadrature):
        warn_unverified(unverified, what="sources", skip_file_prefixes=_skip_frames())
    return _read(
        per_band=per_band,
        extended=extended,
        scene=scene,
        selected=selected,
        quadrature=quadrature,
        east=jnp.asarray(east_arcsec),
        north=jnp.asarray(north_arcsec),
        contrast=contrast,
        planet=planet,
        sources=sources,
    )


def _read(
    per_band,
    extended,
    scene,
    selected,
    quadrature,
    east,
    north,
    contrast,
    planet,
    sources,
    valid=None,
):
    """Read one planet on every band after the host checks of :func:`rates`.

    ``valid``, when given, is a boolean that zeroes every field and the pixel
    count of an absent planet and leaves ``supported`` as the support test.
    """
    nodes = quadrature.nodes_nm
    time_d = sources.times_d[0]

    def per_node(values):
        return jnp.broadcast_to(values, nodes.shape)

    node = _Nodes(
        gain=per_node(selected.effective_area_m2(nodes)),
        star=per_node(sources.star[..., 0]),
        zodi=per_node(
            0.0 if sources.local_zodi is None else sources.local_zodi[..., 0]
        ),
        disk=per_node(
            scene.photon_radiance_at(
                nodes, time_d, east, north, star=sources.node_star()
            )
        ),
        thermal=per_node(selected.thermal_photon_rate_per_sr(nodes)),
        contrast=None if contrast is None else per_node(jnp.asarray(contrast)),
        planet=None if planet is None else per_node(jnp.asarray(planet)),
    )
    pixel_arcsec2 = selected.detector.pixel_scale_arcsec**2
    angle = jnp.hypot(east, north)
    # Use the same coordinate resolution for support in both lanes.
    support_angle = jnp.hypot(east.astype(COARSEST), north.astype(COARSEST))
    geometry = [
        _band_geometry(record, band, sources, angle, support_angle, extended)
        for band, record in zip(quadrature.bands, per_band, strict=True)
    ]
    flag = jnp.stack([g.inside for g in geometry])

    def statistic(squared, variance=None):
        reads = [
            _band_read(
                record,
                g,
                jax.tree.map(lambda values, w=w: values[w], node),
                squared,
                g.inside if valid is None else g.inside & valid,
                pixel_arcsec2,
            )
            for w, (record, g) in enumerate(zip(per_band, geometry, strict=True))
        ]
        stacked = jax.tree.map(lambda *bands: jnp.stack(bands), *reads)
        return ox.Rates(
            quadrature, "photon", supported=flag, variance=variance, **stacked
        )

    variance = statistic(True)
    return statistic(False, variance)


def scene_rates(
    curves: ox.PerformanceCurves | tuple[ox.PerformanceCurves, ...],
    scene: Scene,
    selected: ox.SelectedInstrument,
    quadrature: ox.Quadrature,
    time_d: ArrayLike,
    *,
    resolution: ox.Resolution,
) -> ox.Rates:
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
    ox.require_selected(selected)
    per_band, extended = _curves_for_bands(curves, quadrature.bands, scene)
    time_d = jnp.asarray(time_d)
    if time_d.ndim != 1:
        raise ValueError("time_d must have shape (T,)")
    if scene.batch_shape:
        raise ValueError("scene_rates reads one system; vmap it over a batch")
    _check_pupils(selected, per_band)
    return _scene_rates_core(
        per_band, extended, scene, selected, quadrature, time_d, resolution
    )


def _mapped_axes(quadrature, axis):
    """Return ``out_axes`` mapping every rate over ``axis``.

    The quadrature and the zero ``field_sources`` do not depend on the mapped
    inputs, so they stay unmapped.
    """

    def record(variance=None):
        return ox.Rates(
            quadrature, "photon", n_pix=0.0, supported=False, variance=variance
        )

    axes = jax.tree.map(lambda _: axis, record(record()))
    return eqx.tree_at(
        lambda r: (
            r.quadrature,
            r.field_sources,
            r.variance.quadrature,
            r.variance.field_sources,
        ),
        axes,
        (None, None, None, None),
    )


@eqx.filter_jit
def _scene_rates_core(
    per_band: tuple[ox.PerformanceCurves, ...],
    extended: bool,
    scene: Scene,
    selected: ox.SelectedInstrument,
    quadrature: ox.Quadrature,
    time_d: Array,
    resolution: ox.Resolution,
) -> ox.Rates:
    """Compiled body of :func:`scene_rates`, after host validation.

    Array leaves are traced, so scenes that differ only in values share one
    program; it retraces on a changed quadrature size, epoch count, planet
    count, band or frame.
    """
    ephemeris = scene.ephemeris(time_d)
    east, north = scene.positions(time_d, ephemeris=ephemeris)
    sources = scene.sources(quadrature, resolution, time_d, ephemeris=ephemeris)

    def read(east_arcsec, north_arcsec, planet, valid, index):
        return _read(
            per_band=per_band,
            extended=extended,
            scene=scene,
            selected=selected,
            quadrature=quadrature,
            east=east_arcsec,
            north=north_arcsec,
            contrast=None,
            planet=planet,
            sources=_at_time(sources, index),
            valid=valid,
        )

    over_times = jax.vmap(
        read, in_axes=(0, 0, -1, None, 0), out_axes=_mapped_axes(quadrature, -1)
    )
    return jax.vmap(
        over_times,
        in_axes=(0, 0, -2, 0, None),
        out_axes=_mapped_axes(quadrature, -2),
    )(east, north, sources.planets, scene.valid, jnp.arange(time_d.size))


def _check_aperture_pixel_response(selected: Any) -> None:
    """Refuse an installed pixel response, which aperture sums cannot carry.

    The argument is untyped so that a bare instrument reaches ``require_selected``
    and gets its message, not a type-check error.
    """
    ox.require_selected(selected)
    if selected.detector.pixel_response is not None:
        raise ValueError(
            "the analytic rates are aperture sums and the installed pixel response "
            "acts on detector pixels, so this instrument needs pixel-level rendering"
        )


def planet_exposure_time(
    sources: Sources,
    curves: ox.PerformanceCurves | tuple[ox.PerformanceCurves, ...],
    scene: Scene,
    selected: ox.SelectedInstrument,
    quadrature: ox.Quadrature,
    east_arcsec: ArrayLike,
    north_arcsec: ArrayLike,
    contrast: ArrayLike,
    *,
    target_snr: ArrayLike,
    frame_time_s: ArrayLike,
    post_processing: ox.PostProcessing,
    conditions: Mapping[str, ArrayLike] | None = None,
    unverified: Literal["reject", "allow"] = "reject",
) -> ox.ExposureTime:
    """Return the live time reaching ``target_snr`` for one planet.

    The one-call entry point for the scalar calculators, for the single planet
    at ``east_arcsec``, ``north_arcsec`` with ``contrast``; the scene's other
    planets are not read (:func:`scene_rates` reads all of them). It is
    ``optixstuff.exposure_time(rates(...), selected, target_snr,
    frame_time_s=frame_time_s, post_processing=post_processing,
    conditions=conditions, unverified=unverified)`` and does no arithmetic
    of its own. The rates pass through the instrument's ``detector_frame``,
    which applies installed pixel records and contributes their status words
    to the ``unverified`` policy.

    Args:
        sources: As in :func:`rates`.
        curves: As in :func:`rates`.
        scene: As in :func:`rates`.
        selected: As in :func:`rates`.
        quadrature: As in :func:`rates`.
        east_arcsec: As in :func:`rates`.
        north_arcsec: As in :func:`rates`.
        contrast: Planet-to-star flux ratio, a scalar or shape ``(W, Q)``.
        target_snr: Target S/N, a scalar or shape ``(W,)``.
        frame_time_s: Seconds per detector frame, a scalar or shape ``(W,)``.
        post_processing: Residual fractions and background variance factor of
            the speckle and exozodi subtraction.
        conditions: Exposure coordinates in raw units, one scalar per coordinate
            in the installed pixel record domains.
        unverified: ``"reject"`` (default) or ``"allow"``, keyword-only and
            static, passed to ``optixstuff.exposure_time``.

    Returns:
        Continuous live seconds per band, shape ``(W,)``, with NaN and
        ``valid`` False where the target cannot be reached, the read is not
        ``Rates.supported``, or the status word is not admitted.

    Raises:
        ValueError: If the detector has a pixel response that requires
            pixel-level rendering.
    """
    _check_aperture_pixel_response(selected)
    record = _rates(
        sources,
        curves,
        scene,
        selected,
        quadrature,
        east_arcsec,
        north_arcsec,
        contrast=contrast,
        planet=None,
    )
    return ox.exposure_time(
        record,
        selected,
        target_snr,
        frame_time_s=frame_time_s,
        post_processing=post_processing,
        conditions=conditions,
        unverified=unverified,
    )


def planet_snr(
    sources: Sources,
    curves: ox.PerformanceCurves | tuple[ox.PerformanceCurves, ...],
    scene: Scene,
    selected: ox.SelectedInstrument,
    quadrature: ox.Quadrature,
    east_arcsec: ArrayLike,
    north_arcsec: ArrayLike,
    contrast: ArrayLike,
    *,
    time_s: ArrayLike,
    frame_time_s: ArrayLike,
    post_processing: ox.PostProcessing,
    conditions: Mapping[str, ArrayLike] | None = None,
    unverified: Literal["reject", "allow"] = "reject",
) -> Array:
    """Return one planet's S/N per band after ``time_s`` live seconds.

    The planet is the one at ``east_arcsec``, ``north_arcsec`` with
    ``contrast``; the scene's other planets are not read. It is
    ``optixstuff.snr(rates(...), selected, time_s,
    frame_time_s=frame_time_s, post_processing=post_processing,
    conditions=conditions, unverified=unverified)`` and does no arithmetic
    of its own. The rates pass through the instrument's ``detector_frame``,
    which applies installed pixel records and contributes their status words
    to the ``unverified`` policy.

    Args:
        sources: As in :func:`rates`.
        curves: As in :func:`rates`.
        scene: As in :func:`rates`.
        selected: As in :func:`rates`.
        quadrature: As in :func:`rates`.
        east_arcsec: As in :func:`rates`.
        north_arcsec: As in :func:`rates`.
        contrast: Planet-to-star flux ratio, a scalar or shape ``(W, Q)``.
        time_s: Live exposure time in seconds, a scalar or shape ``(W,)``.
        frame_time_s: Seconds per detector frame, a scalar or shape ``(W,)``.
        post_processing: Residual fractions and background variance factor of
            the speckle and exozodi subtraction.
        conditions: Exposure coordinates in raw units, one scalar per coordinate
            in the installed pixel record domains.
        unverified: ``"reject"`` (default) or ``"allow"``, keyword-only and
            static, passed to ``optixstuff.snr``.

    Returns:
        S/N per band, shape ``(W,)``, NaN where the read is not
        ``Rates.supported`` or the status word is not admitted.

    Raises:
        ValueError: If the detector has a pixel response that requires
            pixel-level rendering.
    """
    _check_aperture_pixel_response(selected)
    record = _rates(
        sources,
        curves,
        scene,
        selected,
        quadrature,
        east_arcsec,
        north_arcsec,
        contrast=contrast,
        planet=None,
    )
    return ox.snr(
        record,
        selected,
        time_s,
        frame_time_s=frame_time_s,
        post_processing=post_processing,
        conditions=conditions,
        unverified=unverified,
    )


def photon_counting_frame_time(
    rates: ox.Rates,
    detector: (
        ox.IdealDetector
        | ox.PoissonDetector
        | ox.Detector
        | ox.GaussianDetector
        | ox.EMCCDDetector
        | ox.SelectedInstrument
    ),
    *,
    conditions: Mapping[str, ArrayLike] | None = None,
    unverified: Literal["reject", "allow"] = "reject",
) -> Array:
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

    With a selected instrument the electrons pass through its
    ``detector_frame``, which applies the installed pixel records and pixel
    response and merges their words; raw electrons are refused when a pixel
    response is installed, as ``optixstuff.exposure_time`` refuses them. The
    frame time drops the status word, so the policy is applied here
    (``optixstuff.status_ok``): a fatal bit gives NaN under either policy, an
    unverified bit gives NaN under ``"reject"`` and the cadence of the model
    under ``"allow"``.

    Args:
        rates: Aperture rates of one or more apertures, in photons/s/nm,
            electrons/s/nm or electrons/s, with ``n_pix`` set. A pixel count
            can be scalar, per band, or supplied for each aperture.
        detector: Frame-plan detector whose yield converts photon rates to
            electrons, or a selected instrument holding one.
        conditions: Exposure coordinates in raw units, one scalar per coordinate
            in the installed pixel record domains, shared by every trial of a
            batched record (map the calculator for conditions per trial).
            Ignored with a bare detector.
        unverified: ``"reject"`` (default) or ``"allow"``, keyword-only and
            static.

    Returns:
        Frame time in seconds per band, shape ``(W, *batch)``; NaN for a trial
        whose status word, after the detector's yield and frame, is not
        admitted by ``unverified``.

    Raises:
        ValueError: If ``rates`` has no ``n_pix``, ``unverified`` is neither
            ``"reject"`` nor ``"allow"``, or a pixel response is installed and
            the electrons are raw.
    """
    ox.status_ok(0, unverified=unverified)
    if rates.n_pix is None:
        raise ValueError("rates must carry n_pix, the aperture's pixel count")
    batch = rates.batch_shape
    if not batch:
        return _trial_frame_time(rates, detector, conditions, unverified)
    # A Rates is one trial with a scalar status word, so the detector methods
    # that rebuild one run per trial, mapped over the trailing batch axes that
    # scene_rates returns. n_pix, scalar or per band, is broadcast to them.
    # A field term shared by the trials (a scalar, bands first without the
    # trial axes, or a singleton trial axis) is broadcast against the planet
    # term, so every leaf maps over its last axis.
    rates = eqx.tree_at(
        lambda r: (r.n_pix, r.field_sources),
        rates,
        (_batched_pixels(rates.n_pix, batch), _with_planet(rates, batch)),
    )
    variance = rates.variance
    if variance is not None:
        rates = eqx.tree_at(
            lambda r: r.variance.field_sources, rates, _with_planet(variance, batch)
        )
        if variance.n_pix is not None:
            rates = eqx.tree_at(
                lambda r: r.variance.n_pix,
                rates,
                _batched_pixels(variance.n_pix, batch),
            )
    axes = _trial_axes(rates)
    mapped = partial(
        _trial_frame_time,
        detector=detector,
        conditions=conditions,
        unverified=unverified,
    )
    for _ in batch:
        mapped = jax.vmap(mapped, in_axes=(axes,), out_axes=-1)
    return mapped(rates)


def _batched_pixels(n_pix, batch):
    """Return a scalar or per-band pixel count broadcast to the batch axes."""
    pixels = jnp.asarray(n_pix)
    if not pixels.ndim:
        return jnp.broadcast_to(pixels, batch)
    pixels = pixels.reshape(pixels.shape + (1,) * (1 + len(batch) - pixels.ndim))
    return jnp.broadcast_to(pixels, pixels.shape[:1] + batch)


def _with_planet(rates, batch):
    """Return the field term broadcast against the planet term's shape.

    A field term whose trailing axes are not the batch axes is shared by the
    trials. When it also has a lower rank than the planet term, it holds the
    leading axes (bands first), so it is padded with trailing unit axes before
    broadcasting.
    """
    field = rates.field_sources
    planet = rates.planet
    shared = field.shape[max(field.ndim - len(batch), 0) :] != batch
    if shared and 0 < field.ndim < planet.ndim:
        field = field.reshape(field.shape + (1,) * (planet.ndim - field.ndim))
    return jnp.broadcast_to(field, jnp.broadcast_shapes(field.shape, planet.shape))


def _trial_axes(rates):
    """Return ``in_axes`` mapping the trial leaves over their last axis.

    The quadrature stays unmapped in both the rates and the variance record.
    """
    axes = jax.tree.map(lambda _: -1, rates)
    axes = eqx.tree_at(lambda r: r.quadrature, axes, None, is_leaf=lambda x: x is None)
    if rates.variance is not None:
        axes = eqx.tree_at(lambda r: r.variance, axes, _trial_axes(rates.variance))
    return axes


def _trial_frame_time(rates, detector, conditions, unverified):
    """Return the frame time of one trial, shape ``(W, ...)`` seconds."""
    selected = isinstance(detector, ox.SelectedInstrument)
    head = detector.detector if selected else detector
    if rates.carrier == "photon":
        electrons = head.electrons(rates)
    else:
        electrons = rates.integrate() if rates.spectral else rates
    if selected and electrons.frame == "raw":
        electrons = detector.detector_frame(electrons, conditions=conditions)
    if head.pixel_response is not None and electrons.frame != "detector":
        raise ValueError(
            "raw electron rates skip the installed pixel response: give a "
            "SelectedInstrument, or the electrons from "
            "SelectedInstrument.detector_frame"
        )
    total = electrons.total()
    pixels = electrons.n_pix
    pixels = pixels.reshape(pixels.shape + (1,) * (total.ndim - pixels.ndim))
    per_pixel = total / pixels
    frame_time = 1.0 / (_OCCUPANCY_DIVISOR * per_pixel)
    admitted = ox.status_ok(electrons.status, unverified=unverified)
    return jnp.where(admitted, frame_time, jnp.nan)
