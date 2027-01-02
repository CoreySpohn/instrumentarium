# NIRISS imaging and aperture masking

The light of a star meets the mirror of JWST, the reimaged pupil with a wheel in it, and
the surfaces of the camera. Between them is no mask in a focal plane, unlike in the
[coronagraph of NIRCam](instruments.md). The wheel holds one of three things:

| `PUPIL` | Open | Filters |
|---|---|---|
| `"NRM"` | seven hexagons of 0.80 m, on the segments B4, C2, B5, B2, C1, B6 and C6 | F277W, F380M, F430M, F480M |
| `"CLEARP"` | the mirror, but for the disk and three vanes of the alignment reference | these four, F356W, F444W |
| the name of a filter | the mirror | F090W, F115W, F140M, F150W, F158M, F200W |

## A star through seven holes

The example reads the public data of STPSF 2.2.0 from the folder `STPSF_PATH`. STPSF
itself is not needed.

```python notest
import os

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
from astropy.io import fits
from instrumentarium import (
    NIS_AMI1,
    niriss_detector,
    niriss_response,
    read_niriss_inputs,
)
from instrumentarium.jwst_files import read_ote_opd_nm
from instrumentarium.niriss_optics import niriss_optics
from optixstuff import Band, FramePlan

root = os.environ["STPSF_PATH"]
with fits.open(f"{root}/NIRISS/filters/F430M_throughput.fits") as file:
    response = niriss_response(file[1], "NRM")
with (
    fits.open(f"{root}/JWST_OTE_OPD_cycle1_example_2022-07-30.fits") as file,
    fits.open(f"{root}/NIRISS/OPD/field_dep_table_niriss.fits") as table,
):
    telescope = read_ote_opd_nm(
        file[0], field_table=table, v2v3_arcsec=NIS_AMI1.v2v3_arcsec
    )
inputs = read_niriss_inputs(root, "NRM", NIS_AMI1, ote_opd_nm=telescope, outside="edge")
detector = niriss_detector(NIS_AMI1, n_groups=3, origin_yx=(30, 35), shape=(21, 21))
optic = niriss_optics(
    inputs, Band(response.low_nm, response.high_nm), detector.grid.basis
)

# One wavelength, from a star that sends 10000 electrons/s to the whole mirror.
light = optic.columns(jnp.zeros(2), None, jnp.array([4300.0]), detector.cells())
ramp = detector.hardware.readout.frames_per_ramp
plan = FramePlan(detector.hardware.read_time_s * ramp, 1)
charge = detector.gather(light).data[0] * (10000 * plan.live_time_s)
electrons, variance = detector.read_out(charge, plan), detector.variance(charge, plan)
```

`FramePlan` takes the time of one frame in seconds and the number of frames. A frame of
this detector is one ramp, which lasts `read_time_s` times `frames_per_ramp`. Its reading
is the slope of the ramp times the time from the middle of the first group to that of the
last, in electrons.

The stamp is the 21 by 21 pixels around the star. The star stands at `NIS_AMI1.crpix`,
(46, 41) as (column, row) from one, in SUB80, the read window of `NIS_AMI1`. A stamp has
to lie on pixels with light. The first four rows of SUB80 are reference pixels, and a
stamp that reaches them is refused.

The spectrum of the star times `response` gives the weight of each wavelength. The table
of a filter holds the telescope, the camera and the detector, and not the mask in the
wheel. That share is `optic.passed_share(optic.path.stage("pupil_wheel").placement)`.
The image already holds that share, because it is normalized to the light on the mirror.
Do not multiply the image by it again.

## Pipeline slopes or individual reads?

For pipeline slopes, use `planes, header = open_slope_file(path)` from
`instrumentarium.jwst_files`. In a faint pixel the median of the group
differences can be negative. [The ramp fitter](https://stcal.readthedocs.io/en/1.17.x/stcal/ramp_fitting/description.html)
then writes **exactly zero** to `VAR_POISSON`. The source, sky and dark still
contribute shot noise. Weighting by read noise alone can give that pixel
too much influence, especially on a long ramp.

For NIRISS the reader sets DO_NOT_USE in `planes["dq"]` and returns infinite
`var_poisson` wherever the photon variance is nonpositive or nonfinite.
The recorded slope stays in `sci`. Always exclude DO_NOT_USE. Cutting on
the estimated variance can bias faint measurements, so use the individual
reads when those pixels matter.

For one NISRAPID integration use a detector with the same group count as
the file. Use double precision and an array of calibrated
electrons in (group, row, column) order. Correct bias, reference levels,
nonlinearity and dark first. Exclude ramps with jumps, saturation or missing
reads. Supply the expected charge per group including sky and dark, even
when their means have been subtracted. Subtract column offsets before
dividing by the flat.

```python notest
from instrumentarium.niriss_slopes import column_offsets, rapid_slopes

slope, variance = rapid_slopes(
    detector.hardware.readout,
    reads_e,
    group_time_s=header["TGROUP"],
    expected_e_per_group=expected_e_per_group,
    read_noise_e_rms=read_noise_e_rms,
)
side = slope[sky_rows] - sky_e_per_s[sky_rows]
precision = jnp.where(good[sky_rows], 1 / variance[sky_rows], 0.0)
offset, offset_variance = column_offsets(side, precision, width_e_per_s=column_rms)
corrected = slope[source_rows] - offset
```

`rapid_slopes` applies the detector's fixed weights to read differences.
It returns electrons/s and an independent variance in (electrons/s)$^2$.
Choose disjoint sky and source rows and supply the prior rms of a column
offset in electrons/s from independent calibration. A column without usable
sky retains that prior and a zero mean. Each remaining offset error is
common to all source rows in its column, so add its variance to **every**
entry of that column's covariance block. Do not also fit the same offset
with `priorities.ReadOffsets`.

## From counts to Jy

The pipeline multiplies counts/s by `PHOTMJSR` and by the solid angle `PIXAR_SR` to get Jy.
{func}`~instrumentarium.niriss_readout.niriss_zero_point` turns the same two numbers into
the gain of an `Instrument`, so a star in Jy becomes electrons in an exposure:

```python notest
from coronagraphoto.observatory import Instrument
from instrumentarium.niriss_readout import niriss_zero_point
from optixstuff.light import BandRule

gain = niriss_zero_point(
    header["PHOTMJSR"],
    header["PIXAR_SR"],
    detector,
    response,
    stop_at_calibration=0.15,  # NRM
)
rule = BandRule.from_band(Band(response.low_nm, response.high_nm), order=5)
instrument = Instrument(optic, "niriss", rule, gain)
```

The rate belongs to all the light of the star, on any number of pixels. For the light in
an aperture, add up the pixels of the drawn star in there: the image already has the share.
The standard stars were seen through the wheel, and the optics count that loss too, so
`stop_at_calibration` takes it out of the rate once:

| `PUPIL` | `stop_at_calibration` |
|---|---|
| `"CLEARP"` | `optic.path.stage("pupil_wheel").placement` of a new optic |
| `"NRM"` | 0.15 |
| the name of a filter | None |

The calibration behind the seven holes was not measured. The reference file scales that of
`"CLEARP"` by 0.84 / 0.15, the shares of the light that the two let through, so 0.15 is the
number that undoes it, whatever the drawn holes pass.

## The wheel

{func}`~instrumentarium.niriss_optics.wheel_outline` gives the open part as an outline, on
which light and shadow are right to a fraction of a sample. It is drawn as the parts were
made: the holes from Sivaramakrishnan et al. (2023), and the alignment reference, a disk
of 12 mm and vanes of 2 mm where the mirror is 39 mm wide. The opening around the
reference is 4 percent larger than the mirror, so the mirror stays the edge of the pupil.

The wheel starts where the tests on the ground found it, 0.160 m along V2 and 0.093 m
along V3 from the middle of the mirror. It comes back to a place only to about 0.17
degrees. Leave the `placement` of the stage free in a fit, once for each setting.

## The path of the light

For an observation, take the wavefront that NIRCam measured nearest to its date:

```python notest
from instrumentarium import read_wss_wavefront

wavefront = read_wss_wavefront(
    fits.open(wss_path),
    camera_at_sensing=fits.open(target_phase_path),
    field_table=fits.open(f"{root}/NIRISS/OPD/field_dep_table_niriss.fits"),
    sensing_field_table=fits.open(f"{root}/NIRCam/OPD/field_dep_table_nircam.fits"),
    v2v3_arcsec=NIS_AMI1.v2v3_arcsec,
    n_pupil=1024,
    pixel_m=6.603464 / 1024,
)
```

`wss_path` is the wavefront file of MAST nearest to the date, such as
`R<date>-NRCA3_FP1-<n>.fits`.
`target_phase_path` is the target phase map that STPSF ships for the sensing point that
this file names in `APERNAME`. The maps cover a square of 6.603464 m, the circle around
the primary mirror, on 1024 samples, as the pupil of `read_niriss_inputs` does. The
wavefront goes into the optic as `read_niriss_inputs(..., ote_opd_nm=wavefront.opd_nm)`,
in place of `telescope` above.

Each camera is taken as set at the mean focus of its own field. How well that is true is
not known from these files, so leave the focus free (`ote_z4`).

The camera has its own path, which was measured on the ground at ten points of the field.
**The star of SUB80 stands 6.5 arcsec outside of them.** The reader stops there until
`outside="edge"` takes the path on the edge of the measured part, or you give a path of
your own. Inside, a point that is left out is predicted from its neighbors to 25 nm rms
over the modes from focus on. Expect no less at SUB80. The path is taken as the same at
all wavelengths.

## The detector

The numbers are those that STScI gives from commissioning (JDox, NIRISS Detector
Performance): 11.9 electrons for one read, 0.515 electrons of dark signal in a frame, a
coupling of 0.44 percent to each neighbor and a gain of 1.61.
{func}`~instrumentarium.niriss_readout.niriss_ipc_kernel` reads the measured coupling of
one quarter of the detector, which differs from up to down by a quarter of itself.

A pixel is 1.3 times wavelength over diameter in F158M. Give `oversample=3` there, and 2
from F277W on.

From about 23000 electrons in a pixel, charge moves to its neighbors, which widens the
image of a bright star. The model does not follow that. It marks a pixel with more
electrons as unknown. Low-frequency noise, persistence, nonlinearity and the differences
between pixels are not in it either.

The pixel basis is the SIAF at one point, so it holds for a stamp around the star. For a
source elsewhere in the full array, build another
{class}`~instrumentarium.NIRISSAperture` and another path.
