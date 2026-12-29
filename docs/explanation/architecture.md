# Architecture

`PublishedCoronagraph` holds the curves of a published design: throughput, core area,
starlight and sky transmission against the separation from the star, in lambda/D. The
[conventions](conventions) page says what each curve means. It is an optic in the
contract of optixstuff (an `optixstuff.optics.AbstractOptics`) that makes no image: its
`support`, `columns`, `lattice` and `uniform` raise NotImplementedError.
So a published design sits where an imaging optic sits: in an `Instrument` of an
`Observatory`, and `coronagraphoto.exposure.prepare` looks up what an exposure names.

`jaxedith.counts` takes the planet's place east and north of the star, in arcsec, and
turns it into a separation in lambda/D. It turns the curves at that separation into
electrons per pixel by component (star, disk, local sky, warm surfaces) and hands them to
`coronagraphoto.ideal_aperture.ideal_counts`. That function runs the noise law of the
image path on the detector of chargedup. The result is a
`coronagraphoto.aperture_counts.Counts`, the same record that an image gives.

The core takes `core_area_lod2 * (lambda/D)^2 / pixel area` pixels, with lambda/D in
arcsec at the band centre and the design's `diameter_m`, and the pixel area in arcsec^2.
So the number of pixels does not change with `Telescope.diameter_m`. Each pixel has the
same light, so dark charge and reads are paid for every one of them.
