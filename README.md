# instrumentarium

<p align="center">
  <a href="https://github.com/CoreySpohn/instrumentarium/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square" alt="License"/></a>
  <a href="https://github.com/CoreySpohn/instrumentarium/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/python-3.12%2B-blue.svg?style=flat-square&logo=python" alt="Python 3.12+"/></a>
</p>

NIRCam, NIRISS and Roman Coronagraph optical-path models for the HWO direct-imaging
simulation suite, built on [physicaloptix](https://github.com/CoreySpohn/physicaloptix).

## What instrumentarium is

Each model follows the plane sequence of one reference calculation, so it can
be compared with that calculation:

- **NIRCam.** `nircam_optics` builds the optic of one JWST NIRCam channel over a
  band, for imaging and round-mask coronagraphy, from an exported prescription
  bundle. It is compared with STPSF. `nircam_detector` and `nircam_zero_point`
  give its detector and zero point, and `read_nircam_frame` reads the files of the
  JWST pipeline.
- **NIRISS.** `niriss_optics` builds the optic for imaging and for the mask with seven
  holes, from the public data of STPSF, and is compared with STPSF. `niriss_detector`
  gives the slope of a simulated ramp.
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

The package ships no prescription data. The NIRCam camera reads an exported
prescription bundle that you supply, and the Roman models take the masks, maps
and DM data of the public preflight prescription as arrays. NIRISS reads the
public data folder of STPSF (`jwst_pupil_RevW_npix<n>.fits.gz`,
`si_zernikes_isim_cv3.fits` and the filter tables in `NIRISS/filters`). The
wavefront of a date (`read_wss_wavefront`) needs a wavefront file of MAST and
two data files of STPSF, or three for a camera other than NIRCam. The STPSF
benchmark in `tests/benchmark/` reads two directories named by
`INSTRUMENTARIUM_NIRCAM_BUNDLE` and `INSTRUMENTARIUM_NIRCAM_REFERENCE`; without
them each case skips with a reason, and `INSTRUMENTARIUM_REQUIRE_REFERENCES=1`
turns an absent reference into a failure.

## Documentation

The `docs/` tree builds with Sphinx (`pip install -e ".[docs]"` in the checkout,
then `sphinx-build docs docs/_build/html`). The build runs the code cells of
`docs/layout.md` against the installed package. Start with `docs/index.md`.

## License

MIT, with the third-party notices in `NOTICE`.
