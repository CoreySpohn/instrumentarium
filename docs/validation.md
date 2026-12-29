# Validation

The models here are checked at two levels. The synthetic suite needs no data and
runs everywhere: closed-form statements of the prescription's transforms,
property tests of the DM map and voltage conversion, working-precision closure
of the public propagation paths, and the construction-time rules of the
containers. The benchmark compares the NIRCam camera with STPSF references
and needs external data. There is no such benchmark for NIRISS. The
propagation core the cameras share is validated in physicaloptix.

## The NIRCam benchmark

`tests/benchmark/test_nircam_stpsf.py` compares
[the camera](instruments.md) (`nircam_optics`) with STPSF 2.2.0 references for the
same optical prescription. instrumentarium reads the exported prescription bundle
(pupil, OTE OPD, round-mask parameters, Lyot stop, SI wavefront error) and never
calls STPSF. `tests/benchmark/make_stpsf_references.py` writes the references, from
the bundle and STPSF's public data, and says how to run it. Two products are
compared: the ideal optical `OVERSAMP` image and the matched `DET_SAMP` image (a
4 x 4 block sum in both codes), each normalized once to unit entrance-pupil energy.
These references precede STPSF's rotation, so the benchmark explicitly uses
`v3_idl_y_angle_deg=0.0`. A separate synthetic test checks the direction of a
strut spike against the exposure's sky coordinates.
Every reference array is checked against the SHA-256 recorded in its manifest
before use.

- **No-mask cases** (unocculted pupil, with and without the fixed OTE OPD, on
  axis, off axis and at two small pointing offsets, and through the F335M band).
  The two codes share the pupil raster, the output samples and the finite sums, so
  they must agree to a floating-point floor of $10^{-12}$ of the unocculted peak
  $U$.
- **MASK335R cases** at 3350 nm (with and without the OTE OPD and the SI wavefront
  error) and through the F335M band at 9 wavelength nodes. The two codes sample the
  focal-plane mask differently, and the camera takes the Lyot stop as the outline
  of its raster. Each case is compared twice: with the raster as the stop, where the
  bound is that of the mask sampling of each side (measured by refining it), and as
  built, where the bound adds the measured effect of the outline. These checks are
  regression gates whose containment holds by construction, not independent
  evidence of agreement. Cases without their own refinement take the bound of the
  refined case with the same leakage source.
- **Negative controls.** The entrance pupil flipped top to bottom, the source
  displaced by half an `OVERSAMP` sample and the mask attenuation applied twice
  must each exceed the bound of their case, so the comparison can see the errors it
  is meant to catch.

As built, the camera differs from STPSF by up to 0.2 percent of the total and 0.35
percent of the peak of the leaked light, against 0.02 percent with the raster as the
stop: the difference is that of the outline drawn from the stop raster.

The bounds come from refinement studies and are not frozen. No band case with the
OTE and SI wavefront errors is compared.

Environment variables:

| Variable | Meaning |
|----------|---------|
| `INSTRUMENTARIUM_NIRCAM_BUNDLE` | Directory of the exported prescription bundle (contains `manifest.json`; format on the [instruments](instruments.md) page) |
| `INSTRUMENTARIUM_NIRCAM_REFERENCE` | Directory of the STPSF references: `manifest.json` and one `<case>.fits` per case (extensions `OVERSAMP`, `DET_SAMP`), as `tests/benchmark/make_stpsf_references.py` writes them |
| `INSTRUMENTARIUM_REQUIRE_REFERENCES` | `1` makes an absent bundle or reference a failure (not a skip) and makes a run in which no benchmark case executed a failure |

Whenever benchmark cases are collected, the terminal summary reports how many
executed and lists them, so a green run that compared nothing is visible.
**Scope of the gate:** `INSTRUMENTARIUM_REQUIRE_REFERENCES` is implemented in
`tests/conftest.py` and governs only tests collected under `tests/benchmark/`.

## Limits of the validation

- The NIRCam benchmark is a cross-code comparison of ideal optical products,
  not a comparison with measured JWST images: detector effects, the
  field-dependent OTE term and the measured wavefront are outside it.
- The [Roman compact train](instruments.md) and its DM model are checked in
  this suite only by data-free tests (`tests/test_roman.py`): NumPy statements of the
  prescription's transforms, and property tests of the DM map and voltage
  conversion. Their comparison with PROPER and the compact prescription runs
  outside this suite.
- The [Roman full train](instruments.md) is anchored in this suite only by
  data-free tests of its planner, array operations and helpers
  (`tests/test_roman_full.py`, with the planner and array operations of
  `physicaloptix.proper` covered by physicaloptix's own tests). Its comparison with the Roman preflight PROPER
  prescription needs the prescription package and runs outside this suite. When
  run for the hybrid-Lyot Band 1 and wide-field shaped-pupil Band 4 modes with
  an on-axis source at the design wavelength, each of the 27 recorded fields
  agrees with the prescription to at most 1.5e-14 of the unit entrance field, with
  and without pupil defocus, surface error maps, the flight DM model from
  delivered voltages and the averaged polarization aberrations, and the
  pilot-beam state is bit-identical. Final detector images (off-axis sources, the
  four single polarization conditions, and three wavelengths per band in the
  detector sampling of the Roman simulation package corgisim) agree to 1e-15 of
  the unit entrance field. Agreement to rounding reproduces the prescription's
  schedule and conventions, including its own approximations (paraxial
  propagation, thin masks and DMs, finite grids, the preflight rather than
  as-built optical design); it is not an independent model of the instrument.

  For polarization aberrations, condition 10 reproduces the reference convention
  in which the arithmetic mean of the four pair amplitude maps and the
  arithmetic mean of the four pair phase maps drive a single scalar propagation.
  That single run is the mean-aberration approximation rather than an
  unpolarized detector image. The unpolarized image is the incoherent sum of the
  four single-pair intensities, available through `unpolarized_intensity` with
  default equal weights of one fourth for normalized runs. Pointwise, the
  difference between the unpolarized intensity and the mean-aberration intensity
  equals the mean squared deviation of the four pair fields from their coherent
  mean, plus twice the real part of the conjugate mean-aberration field times
  the difference between the coherent mean field and the mean-aberration field,
  plus the squared magnitude of that field difference. The magnitude of this
  difference on the Roman reference prescription has not been measured here.

## Reproducing

The synthetic suite runs anywhere:

```bash
pytest tests/ -m "not slow"
```

The NIRCam benchmark runs when its two data directories are set; add the gate
variable to require them:

```bash
INSTRUMENTARIUM_NIRCAM_BUNDLE=/path/to/bundle \
INSTRUMENTARIUM_NIRCAM_REFERENCE=/path/to/reference \
INSTRUMENTARIUM_REQUIRE_REFERENCES=1 \
pytest tests/benchmark/ -rs
```
