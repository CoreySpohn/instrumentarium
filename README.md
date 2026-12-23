# instrumentarium

<p align="center">
  <a href="https://github.com/CoreySpohn/instrumentarium/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square" alt="License"/></a>
  <a href="https://github.com/CoreySpohn/instrumentarium/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/python-3.12%2B-blue.svg?style=flat-square&logo=python" alt="Python 3.12+"/></a>
</p>

NIRCam and Roman Coronagraph optical-path models for the HWO direct-imaging
simulation suite, built on [physicaloptix](https://github.com/CoreySpohn/physicaloptix).

## What instrumentarium is

Each model reproduces the plane sequence of one reference calculation, so it can
be compared with that calculation plane by plane:

- **NIRCam.** `build_nircam` assembles an
  `OpticalPath` for JWST NIRCam imaging and round-mask coronagraphy from an
  exported prescription bundle, matched to STPSF, and returns the path and its
  entrance field. For observations, `nircam_optics` builds the optic of a channel
  over a band, `nircam_detector` and `nircam_zero_point` its detector and zero
  point, and `read_nircam_frame` reads the files of the JWST pipeline.
- **Roman Coronagraph.** `RomanCompact` is the compact train and `RomanFull`
  runs a PROPER-style full train compiled by `compile_train`, both matched to
  the Roman preflight PROPER prescription.

The generic optics these models use (the round band-limited mask, the
coordinate inversion, detector-pixel integration and the PROPER-style
operations) belong to physicaloptix, in `physicaloptix.elements`,
`physicaloptix.sources` and `physicaloptix.proper`.

## Installation

```bash
pip install instrumentarium
```

## Reference data

The package ships no prescription data. The NIRCam builders read an exported
prescription bundle that you supply, and the Roman models take the masks, maps
and DM data of the public preflight prescription as arrays. The STPSF benchmark
in `tests/benchmark/` reads two directories named by
`INSTRUMENTARIUM_NIRCAM_BUNDLE` and `INSTRUMENTARIUM_NIRCAM_REFERENCE`; without
them each case skips with a reason, and `INSTRUMENTARIUM_REQUIRE_REFERENCES=1`
turns an absent reference into a failure.

## Documentation

The `docs/` tree builds with Sphinx (`pip install "instrumentarium[docs]"`,
then `sphinx-build docs docs/_build/html`). Start with `docs/index.md`.

## License

MIT, with the third-party notices in `NOTICE`.
