"""Stored aperture rates: every field of ``Rates`` on fixed cases, in both lanes.

The cases are the scalar read with a contrast and with a planet flux, a scene
without extended sources and a star of finite diameter, per-band curves with a
warm telescope and a planet outside the measured support, and the scene read
over two planets, two bands and three epochs. Each stores the planet, star
leakage, local zodi, exozodi and thermal rates, the pixel count and the support
flag of the record and of its squared-weight ``variance``.

Regenerate one lane's values by running this file under that lane with
``JAXEDITH_REGEN_GOLDEN=1``; the other lane's keys stay as they are.
"""

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optixstuff as ox
import pytest
from hwoutils.testing import PeakUlps, stored_reference
from optixstuff.spectral import Band
from test_rates import (
    BAND,
    EAST,
    NORTH,
    _curves,
    _instrument,
    _quadrature,
    _read,
    _resolution,
    _scene,
    _sources,
    _target_scene,
)

import jaxedith

STORED = Path(__file__).parent / "data" / "rates_stored.npz"
FIELDS = ("planet", "star_leakage", "local_zodi", "exozodi", "thermal", "n_pix")


def _two_bands():
    return _quadrature((BAND, Band(600.0, 700.0)))


def _per_band_curves():
    return (_curves(throughput=(0.3, 0.2)), _curves(throughput=(0.25, 0.35), sky=0.4))


def _case_contrast():
    return _read()


def _case_planet():
    scene = _scene()
    quadrature = _quadrature()
    sources = _sources(scene, quadrature)
    return jaxedith.rates(
        sources,
        _curves(),
        scene,
        _instrument(),
        quadrature,
        EAST,
        NORTH,
        planet=1.5e-3 * sources.star[0, 0],
    )


def _case_bare_star_diameter():
    scene = _scene(disk=False, zodi=False, diameter_arcsec=0.002)
    return _read(curves=_curves(sky=None), scene=scene)


def _case_bands_thermal_unsupported():
    instrument = _instrument(warm_emission=ox.WarmEmission(290.0, 0.4), flux_scale=1.3)
    quadrature = _two_bands()
    curves = _per_band_curves()
    return _read(
        curves=curves,
        instrument=instrument,
        quadrature=quadrature,
        east_arcsec=-0.2,
        north_arcsec=16.0,
    )


def _case_bands_supported():
    return _read(curves=_per_band_curves(), quadrature=_two_bands(), east_arcsec=0.1)


def _case_one_band_unsupported():
    return _read(curves=(_curves(), _curves(extent=2.0)), quadrature=_two_bands())


def _case_scene_rates():
    scene = _target_scene(1)
    quadrature = _two_bands()
    return jaxedith.scene_rates(
        _per_band_curves(),
        scene,
        _instrument(warm_emission=ox.WarmEmission(300.0, 0.3)),
        quadrature,
        jnp.linspace(0.0, 730.0, 3),
        resolution=_resolution(scene, quadrature),
    )


def _case_scene_rates_padded_planet():
    scene = eqx.tree_at(lambda s: s.valid, _target_scene(1), jnp.array([True, False]))
    quadrature = _two_bands()
    return jaxedith.scene_rates(
        _per_band_curves(),
        scene,
        _instrument(),
        quadrature,
        jnp.linspace(0.0, 730.0, 3),
        resolution=_resolution(scene, quadrature),
    )


def _case_scene_rates_one_band():
    scene = _target_scene(2)
    quadrature = _quadrature()
    return jaxedith.scene_rates(
        _curves(),
        scene,
        _instrument(),
        quadrature,
        jnp.array([0.0, 100.0]),
        resolution=_resolution(scene, quadrature),
    )


CASES = {
    "contrast": _case_contrast,
    "planet": _case_planet,
    "bare_star_diameter": _case_bare_star_diameter,
    "bands_thermal_unsupported": _case_bands_thermal_unsupported,
    "bands_supported": _case_bands_supported,
    "one_band_unsupported": _case_one_band_unsupported,
    "scene_rates": _case_scene_rates,
    "scene_rates_one_band": _case_scene_rates_one_band,
    "scene_rates_padded_planet": _case_scene_rates_padded_planet,
}


def _leaves(record):
    out = {}
    for prefix, part in (("mean", record), ("variance", record.variance)):
        for name in FIELDS:
            out[f"{prefix}.{name}"] = np.asarray(getattr(part, name))
        out[f"{prefix}.supported"] = np.asarray(part.supported)
    return out


# tol: algorithm, 4x the Linux maximum of the stored rates (17.8 ulps float32)
_STORED_ULPS = {"float32": 72, "float64": 64}


@pytest.mark.medium
def test_rates_match_the_stored_values(precision):
    """Fails if any field of ``Rates`` departs from the stored read of a case.

    Basis: stored CPU output made by the code before the read was split by
    band and statistic. Integer and boolean leaves compare exactly and floats
    to ``PeakUlps(n)``: the stored values are the output of one machine and a
    different platform vectorizes the same products differently, so a few
    roundings of the final products are allowed. The Mac difference
    measures exactly zero in both lanes. The Linux runner's worst key
    (``bands_supported/mean.local_zodi``) differs by 17.8 roundings in float32 and
    1.8 in float64, so ``n`` is 72 in float32 (four times 17.8, rounded up) and
    stays 64 in float64 (four times 1.8 is below it). The cases cover both
    inputs for the planet, scenes with and without extended light, a finite
    stellar diameter, per-band curves, warm emission, a planet outside the
    support, the scene read over planets, bands and epochs, and a scene whose
    second planet is absent (``valid`` False), which must read zero in every
    field and pixel count with ``supported`` left as the support test.
    """
    if jax.default_backend() != "cpu":
        pytest.skip("the stored values are CPU output")
    values = {
        f"{name}/{key}": leaf
        for name, build in CASES.items()
        for key, leaf in _leaves(build()).items()
    }
    bound = PeakUlps(_STORED_ULPS[np.dtype(precision).name])
    stored_reference(STORED, precision, values, bound, "JAXEDITH_REGEN_GOLDEN")
