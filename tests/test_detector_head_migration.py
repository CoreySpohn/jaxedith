"""The detector-head interface is used through its public contract only."""

import re
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import optixstuff as ox

import jaxedith

SRC = Path(__file__).resolve().parents[1] / "src"
FRAME_DETECTORS = (
    ox.IdealDetector,
    ox.PoissonDetector,
    ox.Detector,
    ox.GaussianDetector,
    ox.EMCCDDetector,
)


def test_src_reads_no_removed_detector_interface():
    """No source file reads a photon-counting flag or names the removed class."""
    pattern = re.compile(
        r"\.photon_counting\b|ReparameterizedDetector|\.fisher_root\(|"
        r"\.log_prob\s+is\b"
    )
    files = list(SRC.rglob("*.py"))
    assert files
    hits = [
        f"{path.relative_to(SRC)}:{number}"
        for path in files
        for number, line in enumerate(path.read_text().splitlines(), 1)
        if pattern.search(line)
    ]
    assert hits == []


def test_photon_counting_frame_time_annotation_names_the_concrete_classes():
    """The detector argument names the frame-plan classes and a selected view."""
    annotation = jaxedith.photon_counting_frame_time.__annotations__["detector"]
    assert set(annotation.__args__) == {*FRAME_DETECTORS, ox.SelectedInstrument}


def test_frame_time_is_the_same_for_every_frame_plan_detector():
    """Detectors differing only in noise share the occupancy cadence of the rates."""
    rates = ox.Rates(
        (ox.Band(500, 600),),
        "electron",
        planet=jnp.full((1,), 2.0),
        n_pix=jnp.array(4.0),
    )
    frames = [
        jaxedith.photon_counting_frame_time(
            rates, cls(pixel_scale_arcsec=0.01, shape=(8, 8))
        )
        for cls in FRAME_DETECTORS
    ]
    for frame in frames:
        np.testing.assert_allclose(frame, frames[0], rtol=0, atol=0)
