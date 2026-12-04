# Comparison references

How do we know that `jaxedith.rates` and `optixstuff.exposure_time` compute what AYO,
pyEDITH and EXOSIMS compute? The package ships none of those codes. It ships the arithmetic
they share, and a separate set of reference implementations in the source checkout lets the
test suite compare the two.

## What the package contains

jaxedith provides {func}`jaxedith.rates` and {func}`jaxedith.photon_counting_frame_time`,
together with the scene and one-call wrappers. The signal-to-noise and exposure-time
reduction, `PostProcessing`, detector yield, variance and frame counting come from
optixstuff. The [architecture page](architecture.md) draws the split.

## What the references contain

The source checkout's `tests/reference/` package holds plain-number pyEDITH, EXOSIMS and
AYO reference implementations, written in scalars so that each formula can be read next to
its source.

| Module | Holds |
|---|---|
| `primitives.py` | the scalar electron-rate formulas of each term |
| `etc.py` | the rate-to-S/N and rate-to-time equations |
| `legacy.py` | adapters for the processing and cadence conventions, which build `optixstuff.PostProcessing` records |

This test support is excluded from both the wheel and the source distribution, and no
calculator rate or detector statistic is taken from it.

## What the comparisons do

Cross-code benchmarks import the references from the test suite and carry
`vv.case(..., "cross-code-benchmark", reference_code=...)` markers. They match photon zero
points, aperture areas, detector yield and spectral weighting explicitly. Algebra,
differentiation and broadcasting checks of the reference equations remain code verification.

A centre-times-width reference agrees with band integration for flat photon spectra and
constant response. A chromatic band needs its stated approximation bound, which is the
reason the library integrates each band exactly on nodes and the references do not.

## What the comparisons do not do

The tests compare conventions and recorded pyEDITH outputs. They do not run the upstream
codes live, and they do not establish agreement with measured data. Agreement of two codes
shows that they implement the same equations, not that the equations describe a telescope.

The [post-processing page](post_processing.md) lists the settings that map each code onto
`PostProcessing`, and the [terms page](conventions.md) lists the routine each field
follows.
