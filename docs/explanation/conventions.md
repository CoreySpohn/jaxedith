# Conventions

## What each published number means

Every community divides by something else, so nothing is read by a bare name.

| Argument | Meaning | Elsewhere |
|---|---|---|
| `core_throughput` | share of the planet's photons on the telescope's `area_m2` that land in the core; mask and stops counted, mirrors, filters and detector not | AYO and pyEDITH core throughput, EXOSIMS `core_thruput` |
| `core_area_lod2` | solid angle of the core in (lambda/D)^2, at the band centre and `diameter_m` | EXOSIMS states `core_area` in arcsec^2: divide by (lambda/D)^2 |
| `intensity_lod2` | starlight per (lambda/D)^2 over all the star's photons | AYO `I_star`; pyEDITH `Istar / pixscale^2` |
| `core_contrast` | starlight in the core over `core_throughput` | EXOSIMS `core_contrast` |
| `peak_contrast` | surface brightness of the starlight over that at the peak of a planet's image, given with `peak_throughput_lod2` | AYO raw contrast |
| `sky_transmission` | an even sky through mask and stops over the same without them | AYO and pyEDITH `skytrans`, EXOSIMS `occ_trans` |

`PublishedCoronagraph` takes every argument by keyword, and `diameter_m` and `basis` have
no default. State the starlight in exactly one of `intensity_lod2`, `core_contrast` and `peak_contrast`, and
give `peak_throughput_lod2` with `peak_contrast` and only then. `separation_lod` must rise.
Each curve is one number or one per separation. `core_throughput` and `sky_transmission`
lie in [0, 1], the other curves are 0 or more, `diameter_m` is positive and `basis` is not
empty. The constructor raises ValueError otherwise. Beyond the first and the last
separation each curve keeps its end value. `iwa_lod` and `owa_lod` default to the first and
the last separation and are not checked, so set them inside `separation_lod`.

## The mirror's diameter

`diameter_m` of the design is that of its lambda/D. With `Telescope.diameter_m` set to
another mirror, `s` times as wide, the curves stay in lambda/D: a planet's separation is
`s` times as many of them, the core and the working angles shrink on the sky, dust, local
zodi and warm surfaces cover 1/s^2 of the solid angle, and the area grows as s^2. The
pixels in the core and their noise stay. `area_m2` then stays that of the mirror as drawn.

## Noise floors and references

The third argument of `counts` is a `coronagraphoto.aperture_counts.Subtraction`. Its
`star_residual` is the floor as a share of the mean starlight in the core, and
`disk_residual` the same for the dust. `star_contrast` states the floor as a contrast:
the flux of a planet that gives as many counts in the core, over the flux of the star. It is
in the unit of `core_contrast`.

| Code | `star_residual` | `disk_residual` | reference |
|---|---|---|---|
| AYO | the floor over the raw contrast (the ETC workbook: 0.029) | 0 | `rolls=2` (background counted twice) |
| pyEDITH | `1 / ppf` (`noisefloor / Istar`) | `1 / ez_ppf` | `rolls=2` |
| EXOSIMS characterization | `ppFact * stabilityFact` | 0 | `rolls=1, reference_share=0` |

A floor in the unit of another statement of the starlight, divided by the design's own value
at the planet's separation, is `star_residual`. A floor in the unit of `peak_contrast`, times
`peak_throughput_lod2 * core_area_lod2 / core_throughput`, is `star_contrast`.

**EXOSIMS detection mode cannot be expressed.** It leaves the planet's own shot noise
out of the variance, and `Counts` always counts it, since a detector records it.

## The sky

The star and the planet's place come from the scene, the local zodi and the dust at the
planet's place from skyscapes, and warm surfaces from the telescope and the instrument.
Dust and local sky pass `sky_transmission`. So does the light of the telescope's warm
surfaces, which are ahead of the coronagraph. That of the instrument's warm surfaces,
which are behind it, does not. Other planets are left out, and so are stars and galaxies
behind the target. The dust is read at the planet's place and taken as even over the core.

## Cross-check against three codes

The pinned cases hold term by term. What differs has these causes.

| Term | Difference | Cause |
|---|---|---|
| EXOSIMS exozodi | printed over ours 0.995444 at 500 nm, 1.19111 at 1000 nm | the workbook's cell does not follow from its own surface brightness |
| AYO detector rate, three columns | printed over ours 0.949111, 0.779763, 1.000052 | the cells are stale against their own inputs |
| pyEDITH read noise | `n_pix RN^2 (1/t_frame - 1/t_read)` | pyEDITH divides reads and clock-induced charge by two frame times; a frame plan has one |
| any photon-counting detector | a counting detector records fewer electrons than these codes assume | two electrons in one frame count once; the codes' terms are those of a linear detector |

## What published numbers cannot answer

The star is on the mask, and its size is the one for which the starlight was worked
out: the angular diameter of the scene's star does not change it. A pointing offset raises
RuntimeError. A drifting or unnamed wavefront error, one that answers to the roll
(`Telescope.attitude_response`), a known history of the wavefront, a
mirror command, a displaced detector, a camera between optics and detector and a noise of
the exposure's own raise ValueError. For these, take an optic that makes images. `counts`
raises TypeError for optics that are not a `PublishedCoronagraph`.

The core is coronagraphoto's `IdealCircle`: no pixel blurs its edge, so charge diffusion
and pixel coupling move no light across it. For a detector whose pixels do spread charge or
couple (`margin_px > 0`), the light that leaves the core that way is left out, and every
answer carries `BLUR_LEFT_OUT`. The flat field, dark charge and reads are those of the
detector's middle pixel.

`counts` sets these bits of `hwoutils.status` in the `status` of its `Counts`:

- `OUT_OF_CALIBRATION_DOMAIN`: the planet is outside [`iwa_lod`, `owa_lod`], and every
  answer is NaN.
- `BLUR_LEFT_OUT`: the detector's pixels spread charge or couple (`margin_px > 0`).
- `SOURCE_LEFT_OUT`: the scene has a star or a galaxy behind the target. Every place in
  such a scene is marked.

For an answer `here = jaxedith.counts(...)`, `here.status & BLUR_LEFT_OUT` is not 0 when
that bit is set.
