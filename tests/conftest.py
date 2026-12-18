"""Shared fixtures for jaxedith tests."""

import importlib.util
import os
from contextvars import ContextVar
from functools import wraps

import pytest
from hypothesis import settings
from jaxtyping import install_import_hook

# Released hwoutils versions may not include the optional budget plugin yet.
pytest_plugins = []
if importlib.util.find_spec("hwoutils.testbudget") is not None:
    pytest_plugins.append("hwoutils.testbudget.plugin")
if importlib.util.find_spec("hwoutils.internal_refs") is not None:
    pytest_plugins.append("hwoutils.internal_refs")
if importlib.util.find_spec("hwoutils.precision_guard") is not None:
    pytest_plugins.append("hwoutils.precision_guard")
if importlib.util.find_spec("hwoutils.leaves_contract") is not None:
    pytest_plugins.append("hwoutils.leaves_contract")

# Drawn shapes are programs, so the quick tier draws the same examples every run: the
# unique-program count the CI gate compares must not move with the hypothesis seed.
settings.register_profile("quick", max_examples=25, deadline=None, derandomize=True)
settings.register_profile("nightly", max_examples=200, deadline=None)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "quick"))

# Runtime shape and dtype checking of the jaxtyping annotations, tests only.
# The hook must be installed before jaxedith is first imported. Set
# JAXEDITH_TYPECHECK=0 to run without it.
if os.environ.get("JAXEDITH_TYPECHECK", "1") == "1":
    install_import_hook(["jaxedith", "reference"], "beartype.beartype")


def pytest_addoption(parser):
    parser.addoption(
        "--strict-dtypes",
        action="store_true",
        help="Check JAX dtype promotion inside jaxedith reads and calculators.",
    )


def pytest_configure(config):
    """Wrap before collection so parametrized tests capture the checked functions."""
    if not config.getoption("--strict-dtypes"):
        return

    import jax
    import optixstuff as ox
    from optixstuff.grids import Frame
    from skyscapes.scene import Scene, Sources

    import jaxedith
    from jaxedith import analytic

    in_read = ContextVar("in_jaxedith_read", default=False)

    def entry_point(fn):
        @wraps(fn)
        def call(*args, **kwargs):
            token = in_read.set(True)
            try:
                with jax.numpy_dtype_promotion("strict"):
                    return fn(*args, **kwargs)
            finally:
                in_read.reset(token)

        return call

    def dependency(fn):
        @wraps(fn)
        def call(*args, **kwargs):
            if not in_read.get():
                return fn(*args, **kwargs)
            with jax.numpy_dtype_promotion("standard"):
                return fn(*args, **kwargs)

        return call

    patch = pytest.MonkeyPatch()
    config.add_cleanup(patch.undo)
    for name in (
        "rates",
        "scene_rates",
        "planet_snr",
        "planet_exposure_time",
        "photon_counting_frame_time",
    ):
        checked = entry_point(getattr(analytic, name))
        patch.setattr(jaxedith, name, checked)
        patch.setattr(analytic, name, checked)

    # Keep provenance warnings attributed to the caller across the extra frame.
    skip = analytic._skip_frames
    prefix = os.path.splitext(__file__)[0]
    patch.setattr(analytic, "_skip_frames", lambda: (*skip(), prefix))

    # Leave sibling computations (including their interpolators) in standard
    # mode. Arguments are evaluated and results consumed under strict promotion.
    boundaries = {
        analytic: (
            "check_sources",
            "is_concrete",
            "warn_unverified",
            "arcsec_to_rad",
            "like",
            "roundoff",
        ),
        Scene: (
            "ephemeris",
            "positions",
            "sources",
            "photon_radiance_at",
            "field_light_components",
        ),
        Sources: ("node_star",),
        Frame: ("lod_to_arcsec",),
        ox: (
            "require_selected",
            "check_pupil_matches_frame",
            "exposure_time",
            "snr",
            "status_ok",
        ),
        ox.SelectedInstrument: (
            "effective_area_m2",
            "thermal_photon_rate_per_sr",
            "detector_frame",
        ),
        ox.SampledProfile: ("evaluate",),
        ox.PerformanceCurves: ("evaluate",),
        ox.AbstractDetector: ("electrons",),
        ox.Rates: ("__init__", "integrate", "total"),
    }
    for owner, names in boundaries.items():
        for name in names:
            patch.setattr(owner, name, dependency(getattr(owner, name)))
    patch.setattr(Sources, "star", property(dependency(Sources.star.fget)))
