# Architecture

`PublishedCoronagraph` is an optic in the contract of optixstuff that makes no image.
So a published design sits where an imaging optic sits: in an `Instrument` of an
`Observatory`, and `coronagraphoto.exposure.prepare` looks up what an exposure names.

`jaxedith.counts` turns the curves at one separation into electrons per pixel by
component (star, disk, local sky, warm surfaces) and hands them to
`coronagraphoto.ideal_aperture.ideal_counts`. That function runs the noise law of the
image path on the detector of chargedup. The result is a
`coronagraphoto.aperture_counts.Counts`, the same record that an image gives.

The core takes `core area / pixel area` pixels, each with the same light, so dark
charge and reads are paid for every one of them.
