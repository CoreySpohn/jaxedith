# Installation

```bash
pip install jaxedith
```

This pulls in jaxedith and its JAX-CPU dependencies. For most ETC
work (yield curves, sensitivity sweeps, retrievals) the CPU
build is fast enough.

## GPU install

For large vmap loops over targets, wavelengths, or
exposure-time grids, GPU acceleration helps. Install JAX with CUDA
12:

```bash
pip install jaxedith jax[cuda12]
```

See the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html)
for shared-system caveats and CUDA-runtime troubleshooting.

## Sibling libraries

jaxedith reads a scene from skyscapes and performance curves and a detector from
optixstuff. yippy measures the curves from a coronagraph design, and the documentation
uses it to read a telescope pupil.

| Package | Role |
|---|---|
| `optixstuff` | Instrument, Band, Quadrature, PerformanceCurves, photon rates, detector statistics, frame plans, S/N and exposure time |
| `skyscapes` | Scene, local-zodi models, photon spectra and disk radiance |
| `hwoutils` | Constants and conversions |

Runtime dependencies also include JAX.
Install test dependencies with:

```bash
pip install 'jaxedith[test]'
```

The comparison suite itself requires a source checkout; it is not shipped
in the installed distributions.

## Verifying the install

```python
import jaxedith

print(jaxedith.__version__)
```

The first JAX import can take 10-20 s on cold cache as XLA
initializes. This is normal.
