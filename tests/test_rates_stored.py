"""Stored aperture rates: every field of ``Rates`` on fixed cases, in both lanes.

The cases are the scalar read with a contrast and with a planet flux, a scene
without extended sources and a star of finite diameter, per-band curves with a
warm telescope and a planet outside the measured support, and the scene read
over two planets, two bands and three epochs. Each stores the planet, star
leakage, local zodi, exozodi and thermal rates, the pixel count and the support
flag of the record and of its squared-weight ``variance``.

Regenerate one lane's values by running this file under that lane with
``JAXEDITH_REGEN_GOLDEN=1``.
"""

import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optixstuff as ox
import pytest
from hwoutils.testing import ulps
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

# Roundings allowed per float leaf, at the leaf's peak magnitude. Basis:
# floating-point. The stored values are CPU output of one machine; a different
# platform vectorizes the same expression differently, so a few roundings of
# the final products are allowed.
_ROUNDINGS = 64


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
        _curves(),
        scene,
        _instrument(),
        quadrature,
        EAST,
        NORTH,
        planet=1.5e-3 * sources.star[0, 0],
        time_d=0.0,
        sources=sources,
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
}


def _leaves(record):
    out = {}
    for prefix, part in (("mean", record), ("variance", record.variance)):
        for name in FIELDS:
            out[f"{prefix}.{name}"] = np.asarray(getattr(part, name))
        out[f"{prefix}.supported"] = np.asarray(part.supported)
    return out


@pytest.mark.parametrize("name", sorted(CASES))
def test_rates_match_the_stored_values(name):
    """Fails if any field of ``Rates`` departs from the stored read of the case.

    Basis: stored CPU output made by the code before the read was split by
    band and statistic. Integer and boolean leaves compare exactly and floats
    to ``ulps(64, peak)`` of the leaf, which allows a different platform's
    vectorization of the same products. The cases cover both inputs for the
    planet, scenes with and without extended light, a finite stellar diameter,
    per-band curves, warm emission, a planet outside the support and the scene
    read over planets, bands and epochs.
    """
    if jax.default_backend() != "cpu":
        pytest.skip("the stored values are CPU output")
    lane = "f64" if jax.config.jax_enable_x64 else "f32"
    leaves = _leaves(CASES[name]())
    prefix = f"{lane}/{name}/"
    if os.environ.get("JAXEDITH_REGEN_GOLDEN"):
        old = dict(np.load(STORED)) if STORED.exists() else {}
        old = {k: v for k, v in old.items() if not k.startswith(prefix)}
        old.update({prefix + k: v for k, v in leaves.items()})
        STORED.parent.mkdir(exist_ok=True)
        np.savez_compressed(STORED, **old)
    stored = np.load(STORED)
    keys = sorted(k[len(prefix) :] for k in stored.files if k.startswith(prefix))
    assert keys == sorted(leaves)
    for key in keys:
        want, got = stored[prefix + key], leaves[key]
        assert got.dtype == want.dtype and got.shape == want.shape, key
        if np.issubdtype(want.dtype, np.inexact):
            atol = float(ulps(_ROUNDINGS, np.abs(want).max(initial=0.0)))
            np.testing.assert_allclose(got, want, rtol=0, atol=atol, err_msg=key)
        else:
            np.testing.assert_array_equal(got, want, err_msg=key)
