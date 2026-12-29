# Installation

jaxedith needs Python 3.12 or later.

```bash
pip install jaxedith
```

This pulls in jaxedith and its JAX-CPU dependencies. For most exposure time
calculator (ETC) work (yield curves, sensitivity sweeps, retrievals) the CPU
build is fast enough.

## GPU install

For large vmap loops over targets, wavelengths, or
exposure-time grids, GPU acceleration helps. Install JAX with CUDA
12:

```bash
pip install jaxedith "jax[cuda12]"
```

See the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html)
for shared-system caveats and CUDA-runtime troubleshooting.

## Sibling libraries

jaxedith works on objects of the sibling libraries below. The README example
shows which classes it takes from each.

| Package | Role |
|---|---|
| `coronagraphoto` | Telescope, Instrument, Observatory, Exposure, the `Counts` of an aperture and its noise |
| `optixstuff` | The contract of an optic, band rules, frame plans |
| `chargedup` | Detectors |
| `skyscapes` | Scene, local-zodi models, photon spectra and disk radiance |
| `hwoutils` | Constants and conversions |

The runtime dependencies of jaxedith are these libraries except `chargedup`,
together with JAX, jaxlib, Equinox and NumPy. The README example imports
`chargedup`. Install it with `pip install chargedup`, or with the test
dependencies:

```bash
pip install 'jaxedith[test]'
```

The comparison suite, the tests that hold jaxedith against the codes on the
[conventions](explanation/conventions) page, requires a source checkout. It is
not shipped in the installed distributions.

## Verifying the install

```python
import jaxedith

print(jaxedith.__version__)
```

The first JAX import can take 10-20 s on cold cache as XLA
initializes. This is normal.
