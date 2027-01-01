"""A coronagraph known only by its published numbers, and the counts it gives.

:class:`PublishedCoronagraph` is the optics of an instrument, so the telescope, the
instrument, the observatory and the exposure are those that an image is made from.
:func:`counts` returns the :class:`~coronagraphoto.aperture_counts.Counts` that an
image gives, which answer for the signal to noise ratio and the time of a visit. This
package has no noise law of its own.
"""

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from coronagraphoto.aperture_counts import Counts, Subtraction
from coronagraphoto.exposure import PreparedExposure
from coronagraphoto.ideal_aperture import ideal_counts
from hwoutils.conversions import arcsec_to_rad, lambda_d_to_arcsec
from hwoutils.leaves import as_float_leaf, require_increasing, require_range
from hwoutils.numerics import safe_hypot
from hwoutils.status import (
    BLUR_LEFT_OUT,
    OUT_OF_CALIBRATION_DOMAIN,
    SOURCE_LEFT_OUT,
)
from jax import Array
from jax.typing import ArrayLike
from optixstuff.optics import AbstractOptics
from skyscapes.light import background, disk_radiance, sources

_Curve = ArrayLike | list | tuple
_NO_IMAGE = "published numbers make no image: take optics that do"


class PublishedCoronagraph(AbstractOptics):
    """The curves of a coronagraph as a paper or a yield code states them.

    Every curve is one number, or one for each entry of ``separation_lod``, read
    linearly between them. Beyond the first and the last entry it keeps its end value.
    lambda/D is that of the centre of the instrument's band and of ``diameter_m``, the
    diameter that the publisher divided by. A share of starlight is stated in exactly
    one of three ways, since the codes of the field differ.

    The star is on the mask, and its size is that for which the numbers were worked
    out. They hold at every wavelength of the band.

    Attributes:
        separation_lod: Separations of the curves from the star, shape (N,), rising.
        core_throughput: Share of the planet's photons on the telescope's
            ``area_m2`` that land in the core, mask and stops counted, mirrors,
            filters and detector not.
        core_area_lod2: Solid angle of the core, in (lambda/D)^2.
        sky_transmission: What an even sky gives through mask and stops over what it
            would give without them.
        starlight: The curve of starlight as stated, see ``starlight_as``.
        peak_throughput_lod2: Peak of the planet's image, as a share of its photons per
            (lambda/D)^2, for ``peak_contrast``, else zero.
        iwa_lod: Smallest separation that the numbers hold at. It is not checked
            against ``separation_lod`` or ``owa_lod``.
        owa_lod: Largest one, also not checked.
        diameter_m: Diameter of the mirror as these numbers are drawn, in m: the D of
            their lambda/D. ``Telescope.diameter_m`` magnifies them to another mirror:
            the curves stay in lambda/D, so the core and the working angles shrink on
            the sky as the mirror grows. These optics say no open share, so the
            telescope then needs ``area_m2`` too, that of the mirror as drawn.
        starlight_as: ``"intensity_lod2"``, ``"core_contrast"`` or ``"peak_contrast"``.
        basis: Where the numbers come from, for a person to read.
    """

    separation_lod: Array
    core_throughput: Array
    core_area_lod2: Array
    sky_transmission: Array
    starlight: Array
    peak_throughput_lod2: Array
    iwa_lod: Array
    owa_lod: Array
    diameter_m: float = eqx.field(static=True)
    starlight_as: str = eqx.field(static=True)
    basis: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        separation_lod: _Curve,
        core_throughput: _Curve,
        core_area_lod2: _Curve,
        sky_transmission: _Curve,
        diameter_m: float,
        basis: str,
        intensity_lod2: _Curve | None = None,
        core_contrast: _Curve | None = None,
        peak_contrast: _Curve | None = None,
        peak_throughput_lod2: _Curve | None = None,
        iwa_lod: _Curve | None = None,
        owa_lod: _Curve | None = None,
    ):
        """Take the curves, with the starlight stated in exactly one way.

        Args:
            separation_lod: See the attributes.
            core_throughput: See the attributes.
            core_area_lod2: See the attributes.
            sky_transmission: See the attributes.
            diameter_m: See the attributes.
            basis: See the attributes.
            intensity_lod2: Starlight per (lambda/D)^2 as a share of all the star's
                photons on the telescope (the ``I_star`` of AYO, pyEDITH's ``Istar``
                over its pixel's area).
            core_contrast: Starlight in the core over ``core_throughput``
                (EXOSIMS).
            peak_contrast: Surface brightness of the starlight over that at the peak
                of a planet's image (the raw contrast of AYO).
            peak_throughput_lod2: That peak, needed with ``peak_contrast`` and refused
                without it.
            iwa_lod: Smallest separation, or the first of ``separation_lod``.
            owa_lod: Largest one, or the last of ``separation_lod``.

        Raises:
            ValueError: For none or several statements of the starlight, a
                ``peak_contrast`` without ``peak_throughput_lod2`` or a
                ``peak_throughput_lod2`` without ``peak_contrast``, separations that
                are not one rising list, curves of another length, a value that no
                coronagraph has (a curve below 0, or a ``core_throughput`` or
                ``sky_transmission`` above 1), a ``diameter_m`` that is not positive,
                or a ``basis`` that is empty or not text.
        """
        stated = {
            "intensity_lod2": intensity_lod2,
            "core_contrast": core_contrast,
            "peak_contrast": peak_contrast,
        }
        given = [name for name, value in stated.items() if value is not None]
        if len(given) != 1:
            raise ValueError(
                f"state the starlight in one way, one of {', '.join(stated)}: got "
                f"{', '.join(given) or 'none'}"
            )
        self.starlight_as = given[0]
        if (peak_throughput_lod2 is None) == (given[0] == "peak_contrast"):
            raise ValueError("peak_throughput_lod2 goes with peak_contrast only")
        separation = as_float_leaf(jnp.atleast_1d(jnp.asarray(separation_lod)))
        if separation.ndim != 1:
            raise ValueError("separation_lod must be a list of separations")
        require_increasing("separation_lod", separation)

        def curve(name, value, high=np.inf):
            value = as_float_leaf(value)
            if value.ndim and value.shape != separation.shape:
                raise ValueError(f"{name} must be one number or match separation_lod")
            require_range(name, value, 0.0, high)
            return jnp.broadcast_to(value, separation.shape)

        self.separation_lod = separation
        self.core_throughput = curve("core_throughput", core_throughput, 1.0)
        self.core_area_lod2 = curve("core_area_lod2", core_area_lod2)
        self.sky_transmission = curve("sky_transmission", sky_transmission, 1.0)
        self.starlight = curve(given[0], stated[given[0]])
        peak = 0.0 if peak_throughput_lod2 is None else peak_throughput_lod2
        self.peak_throughput_lod2 = curve("peak_throughput_lod2", peak)
        self.iwa_lod = as_float_leaf(separation[0] if iwa_lod is None else iwa_lod)
        self.owa_lod = as_float_leaf(separation[-1] if owa_lod is None else owa_lod)
        if not diameter_m > 0:
            raise ValueError("diameter_m must be positive")
        self.diameter_m = float(diameter_m)
        if not isinstance(basis, str) or not basis.strip():
            raise ValueError("basis must say where the numbers come from")
        self.basis = basis

    def at(self, separation_lod: ArrayLike) -> tuple[Array, Array, Array, Array]:
        """Return the throughput, core area, starlight and sky at one separation.

        The starlight is the share of the star's photons that lands in the core.
        """

        def read(values):
            return jnp.interp(separation_lod, self.separation_lod, values)

        throughput, area = read(self.core_throughput), read(self.core_area_lod2)
        leaked = read(self.starlight)
        if self.starlight_as == "intensity_lod2":
            leaked = leaked * area
        elif self.starlight_as == "core_contrast":
            leaked = leaked * throughput
        else:
            leaked = leaked * read(self.peak_throughput_lod2) * area
        return throughput, area, leaked, read(self.sky_transmission)

    @property
    def support(self):
        """Refuse: without an image there is no reach of light."""
        raise NotImplementedError(_NO_IMAGE)

    @property
    def varies_with_wavelength(self) -> bool:
        """The numbers hold for the whole band."""
        return False

    def columns(
        self,
        offset_arcsec,
        diameter_arcsec,
        nodes_nm,
        grid,
        wavefront=None,
        pose=None,
    ):
        """Refuse: published numbers make no image."""
        raise NotImplementedError(_NO_IMAGE)

    def lattice(self, grid):
        """Refuse: published numbers make no image."""
        raise NotImplementedError(_NO_IMAGE)

    def uniform(self, radiance, nodes_nm, grid, wavefront=None, pose=None):
        """Refuse: published numbers make no image."""
        raise NotImplementedError(_NO_IMAGE)


def _require_followed(ready: PreparedExposure) -> None:
    """Refuse an exposure that asks for what published numbers cannot answer."""
    design = ready.instrument.optics
    if not isinstance(design, PublishedCoronagraph):
        raise TypeError(
            f"the optics are a {type(design).__name__}: for an image take "
            "coronagraphoto's collect_background"
        )
    faults = {
        "a camera between optics and detector": ready.instrument.camera is not None,
        "a noise of its own": ready.noise is not None,
        "a displaced detector": ready.instrument.pose is not None,
        "a mirror command": ready.command is not None,
        "a known history of the wavefront": ready.telescope.history is not None,
        "a wavefront that drifts or has unnamed errors": (
            ready.telescope.drift is not None or bool(ready.telescope.unknown)
        ),
        "a wavefront that answers to the roll (Telescope.attitude_response)": (
            ready.telescope.attitude_response is not None
        ),
    }
    for what, fault in faults.items():
        if fault:
            raise ValueError(f"published numbers cannot follow {what}")


def counts(
    ready: PreparedExposure, offset_arcsec: ArrayLike, subtraction: Subtraction
) -> Counts:
    """Return the sums in the core of a published coronagraph at one place.

    For a planet of the scene::

        ready = coronagraphoto.prepare(sky, observatory, exposure)
        seen = skyscapes.light.sources(
            ready.scene, ready.passband, ready.start_s, ready.stop_s
        )  # and ready.telescope.observer if there is something behind the target
        here = jaxedith.counts(ready, seen.offset_arcsec[1], subtraction)
        time_s = here.visit_time_s(seen.flux[1], snr=7.0)

    Entry 0 of ``seen`` is the star. Here entry 1 is the planet.

    The star, the dust at the place, the local zodi, the warm surfaces and the dark
    charge are the background. Other planets are left out, as numbers without an image
    cannot place their light. So are stars and galaxies behind the target, and because
    the wings of one bright star can outshine a planet far from it, every planet of such
    a scene is marked. The core takes ``core_area_lod2 * (lambda/D)**2 / pixel area``
    pixels, with lambda/D in arcsec at the band centre and the design's
    ``diameter_m``, and the pixel area in arcsec^2. So the number of pixels does not
    change with ``Telescope.diameter_m``. Each pixel has the same light, so dark charge
    and reads are paid for all of them.

    Args:
        ready: An exposure of an instrument whose optics are a
            :class:`PublishedCoronagraph`, with the star on the mask.
        offset_arcsec: Place of the planet east and north of the star, shape (2,).
        subtraction: How the light around the planet is taken away.

    Returns:
        The sums. Outside the inner and outer working angles every answer is NaN, with
        ``OUT_OF_CALIBRATION_DOMAIN``. ``BLUR_LEFT_OUT`` marks a detector whose pixels
        spread charge or couple: published numbers do not say how much of the planet
        leaves the core that way. ``SOURCE_LEFT_OUT`` says that the scene has a star or
        a galaxy behind the target, whose light is not in any number here. All pixels
        have the flat of the middle one.

    Raises:
        TypeError: For optics that make images.
        ValueError: For an exposure with a camera, a drift or unnamed errors of the
            wavefront, one that answers to the roll, a known history of the wavefront, a
            mirror command, a displaced detector or a noise of its own.
        RuntimeError: For an exposure with a pointing offset.
    """
    _require_followed(ready)
    return _counts(ready, as_float_leaf(offset_arcsec), subtraction)


@eqx.filter_jit
def _counts(ready, offset_arcsec, subtraction):
    scene, instrument, detector = ready.scene, ready.instrument, ready.detector
    telescope, plan, rule = ready.telescope, ready.plan, instrument.rule
    design, passband = instrument.optics, ready.passband
    offset_arcsec = eqx.error_if(
        offset_arcsec,
        jnp.any(ready.pointing.offset_mas != 0),
        "published numbers hold for a star on the mask: take away the pointing offset",
    )
    lod_arcsec = lambda_d_to_arcsec(1.0, rule.band.center_nm, design.diameter_m)
    separation = ready.magnified(safe_hypot(*offset_arcsec)) / lod_arcsec
    throughput, area, leaked, sky = design.at(separation)
    held = (separation >= design.iwa_lod) & (separation <= design.owa_lod)
    status = jnp.where(held, 0, OUT_OF_CALIBRATION_DOMAIN)
    if detector.margin_px > 0:
        status = status | BLUR_LEFT_OUT
    for behind in (scene.field_sources, scene.field_galaxies):
        if behind is not None:
            lit = jnp.any(behind.valid)
            status = status | jnp.where(lit, SOURCE_LEFT_OUT, 0)

    # The core is in the drawing. On the sky a wider mirror makes it smaller.
    omega_sr = area * arcsec_to_rad(lod_arcsec) ** 2 / ready.magnified(1.0) ** 2
    # Electrons in one exposure for one photon/s/m^2/nm at each node, nothing lost.
    per_flux = instrument.response(telescope, detector) * rule.weights_nm
    per_flux = per_flux * plan.live_time_s
    middle = (ready.start_s + ready.stop_s) / 2

    window_s, observer = (ready.start_s, ready.stop_s), telescope.observer
    star_flux = sources(scene, passband, *window_s, observer).flux[0]
    star = leaked * jnp.sum(per_flux * star_flux)
    even = omega_sr * per_flux
    disk = local = thermal = jnp.zeros(())
    if scene.disk is not None:
        radiance = disk_radiance(scene, passband, middle, offset_arcsec)
        disk = sky * jnp.sum(even * radiance)
    if scene.local_zodi is not None:
        local = sky * jnp.sum(even * background(scene, passband, middle))
    # What is ahead of the coronagraph passes its mask, what is behind it does not.
    for one in telescope.warm_surfaces.values():
        glow = passband.moments(one.photon_radiance)
        thermal = thermal + sky * jnp.sum(even * glow)
    for one in instrument.warm_surfaces.values():
        thermal = thermal + jnp.sum(even * passband.moments(one.photon_radiance))

    pixels = area * lod_arcsec**2 / detector.grid.pixel_area
    none = jnp.zeros(())
    # A closed core has no pixels, hence no charge and no reads.
    light = jnp.stack((star, none, disk, local, thermal, none))
    light = light / jnp.where(pixels == 0, 1.0, pixels)
    best = jnp.max(design.core_throughput)
    return ideal_counts(
        detector,
        plan,
        light,
        pixels,
        throughput * per_flux,
        star_flux,
        throughput / jnp.where(best == 0, 1.0, best),
        subtraction,
        status,
    )
