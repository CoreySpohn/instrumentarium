# Instrument models

`instrumentarium` holds narrow models of one real instrument each, built from an
exported optical prescription. There is no generic instrument registry: each model
follows the plane sequence of one reference calculation, so the two codes can be
compared. There are three: JWST NIRCam imaging and round-mask coronagraphy and
[JWST NIRISS](niriss.md), compared with STPSF, and the Roman Coronagraph trains, built to
match the Roman preflight PROPER prescription.

## The NIRCam camera

{func}`~instrumentarium.nircam_optics.nircam_optics` takes a
{class}`~instrumentarium.NIRCamInputs` (the prescription arrays and the aperture angle
`v3_idl_y_angle_deg`, which "Frames and the y inversion" below explains), the band, and
the pixel axes of the detector, and returns the optic of the channel
({ref}`nircam-live-optic`). The stages of its path, each there if the inputs or
`si_map` have its array, with the exceptions below the table:

| Stage | Plane | What it applies |
|-------|-------|-----------------|
| `ote_opd` | pupil | fixed telescope (OTE) OPD, before the mask |
| `inversion` | pupil | reflection in y (`CoordinateInversion`) |
| `focal_mask` | pupil to pupil | focal-plane mask, sampled again at every wavelength |
| `lyot_stop` | pupil | Lyot stop, as an outline that can be moved |
| `si_support` | pupil | support of the instrument (SI) surface |
| `si_opd` | pupil | instrument (SI) OPD, after the Lyot stop |
| `si_modes` | pupil | changes of that OPD, as named modes |

A stage is there when its array is in the inputs, with these exceptions. `inversion` is
always there. `si_modes` is there unless `n_si_modes` is 3 or less. `lyot_stop` is also
there when `stop` is given, and `si_opd` when `si_map` is given. To drop an array stage,
build the inputs without its array (`dataclasses.replace(inputs, focal_mask=None)`).

The OTE OPD acts before the focal mask and the SI wavefront error after the
Lyot stop. They are separate optics: folding them into one entrance screen
changes the coronagraphic image, because the occulter redistributes only the
light that reaches the mask plane with the OTE error.

Requires a user-supplied NIRCam prescription bundle.

```python notest
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
from instrumentarium import NIRCamInputs, SUB320A335R
from instrumentarium.nircam_optics import nircam_optics
from optixstuff.grids import PixelGrid
from optixstuff.spectral import Band

inputs = NIRCamInputs.from_bundle(
    "path/to/bundle", v3_idl_y_angle_deg=SUB320A335R.v3_idl_y_angle_deg
)
# The wavelength of the bundle's instrument path has to lie in the band.
optic = nircam_optics(
    inputs,
    Band(3000.0, 3700.0),
    SUB320A335R.pixel_basis_arcsec,  # the published pixel behind the mask 335R
    si_tilt_reference_nm=None,
)
grid = PixelGrid.regular((64, 64), 0.0312, "arcsec")
images = optic.columns(jnp.array([1.0, 0.5]), None, jnp.array([3350.0]), grid)
```

## NIRCam frames and their noise

{mod}`instrumentarium.nircam_frames` turns a slope image of the JWST pipeline into
electrons, with the detector that a camera reads and the noise that a fit needs.

```python notest
from instrumentarium import (
    NRCALONG_F444W_MASK335R_HEADER,
    SUB320A335R,
    nircam_dither_offset,
)
from instrumentarium.nircam_frames import (
    nircam_detector,
    nircam_pixel_basis,
    open_nircam_file,
    read_nircam_frame,
)

planes, header = open_nircam_file("roll1_calints.fits")
detector = nircam_detector(
    NRCALONG_F444W_MASK335R_HEADER,
    SUB320A335R,
    flat=flat,
    crpix=(header["CRPIX1"], header["CRPIX2"]),
    basis_arcsec=nircam_pixel_basis(header),
    # 110 pixels with the mask in the middle. CRPIX counts from one.
    origin_yx=tuple(round(header[key] - 1 - 109 / 2) for key in ("CRPIX2", "CRPIX1")),
    shape=(110, 110),
)
exposure, frame = read_nircam_frame(
    planes,
    header,
    detector,
    NRCALONG_F444W_MASK335R_HEADER,
    SUB320A335R,
    identity="roll 1",
    target="science star",
    instrument="F444W",
    noise_calibration=read_noise,  # from estimate_read_offsets, or "file"
    pointing_offset_mas=nircam_dither_offset(header),  # (x, y) of the star, in mas
)
grid_noise = exposure.noise(detector, charge_e, exposure.plan)
```

`flat` is the flat of the pipeline on the subarray, from the flat field reference file
that the header names. `read_noise` is the calibration that `estimate_read_offsets`
measures from dark differences of the files, with the arguments shown on the page
[A whole visit](real_visit.md).
`charge_e` is the light at which the photon noise is held, for example that of the last
fit: electrons per pixel before the coupling, as `detector.gather` returns them. The gain,
the flat and the dark current are not in the file. The caller gives them. A file whose
XOFFSET or YOFFSET is not zero, a dither, is refused unless `pointing_offset_mas` is given.

A file has to be one of the detector and its subarray, or it is refused. Its SUBARRAY,
DETECTOR, SUBSTRT1 and SUBSTRT2, where it has them, are those of the subarray. Its
NFRAMES and GROUPGAP are those of its READPATT, and its TFRAME and TGROUP are those of the
subarray to 0.1 percent. Its CRPIX1 and CRPIX2 lie within 0.01 pixel of the detector's.
It has at least two groups and VPARITY -1. A file that was not divided by a flat needs a
detector with a flat. A measured `noise_calibration` has to be of the same READPATT,
NGROUPS, subarray and detector, and then FASTAXIS is +1 or -1. Only `SUB320A335R` is
defined. For another subarray, build a `NIRCamSubarray`.

### Where the mask is

The mask is not in the middle of the subarray. Behind the mask 335R it is 17 pixels, or
1.1 arcsec, from there. The optical axis of the detector is at CRPIX1 and CRPIX2 of the
file, which count from one and are (column, row). A file without them is refused, and so
is one that differs by more than 0.35 pixels from the published place
(`nircam_readout.NIRCAM_MASK_CRPIX`). Without `crpix`, as for synthetic data, the
detector takes the published one. A file that was made with an older version of the
published geometry can have another place. Read it with a subarray that has the place and
the pixel of that version, `dataclasses.replace(subarray, mask_crpix=...,
pixel_basis_arcsec=...)`.

The published geometry has two places for the reference point that do not agree: the
`XSciRef` and `YSciRef` of an aperture, its place in pixels of the science frame, and its
`V2Ref` and `V3Ref`, its place on the axes V2 and V3 of the telescope in arcsec, carried
back through the distortion. They differ by 0.45 pixels in y for the masks 335R and 430R
and the wide bar, and by 0.7 for 210R. CRPIX is the first. Neither is a measurement of the mask to
better than that, so a fit leaves the place of the star free.

The pipeline writes CRPIX from the
[science instrument aperture file](https://pysiaf.readthedocs.io/) (SIAF; the
[keyword dictionary](https://archive.stsci.edu/jwst/keyword/build9.2/meta_wcsinfo_crpix1.html)
and `set_telescope_pointing` of the
[pipeline](https://jwst-pipeline.readthedocs.io/en/latest/_modules/jwst/lib/set_telescope_pointing.html)).
It is the reference point of the aperture and not a measurement of the exposure.

| What happens | CRPIX | What moves | In a fit |
|--------------|-------|------------|----------|
| dither on a [small grid](https://jwst-docs.stsci.edu/jwst-near-infrared-camera/nircam-operations/nircam-dithers-and-mosaics/nircam-subpixel-dithers/nircam-small-grid-dithers) | stays | the star, over the mask | `Pointing.offset_mas`, started at the commanded step |
| [target acquisition](https://jwst-docs.stsci.edu/jwst-near-infrared-camera/nircam-operations/nircam-target-acquisition/nircam-coronagraphic-target-acquisition), its [commanded offset](https://jwst-docs.stsci.edu/jppom/nircam-templates/nircam-coronagraphic-imaging-template-parameters) and its error of some mas | stays | the star, over the mask | `Pointing.offset_mas` |
| update of the geometry, or a [measurement of the mask](https://spaceklip.readthedocs.io/en/latest/tutorials/tutorial_NIRCam_reductions.html) that differs from it by some tenths of a pixel | changes in files that are processed again | the mask and all that comes through it | `Pose`, small |

The width of the charge diffusion can be raised by a fit to 1.5 times that of the calibration.
That takes a margin of 4 pixels of light around a window where 3 did.

The long-wavelength bar puts a target at
[another place along the bar for each filter](https://jwst-docs.stsci.edu/jwst-near-infrared-camera/nircam-instrumentation/nircam-filters-for-coronagraphy),
and the angle between the pixel axes changes along the bar: some 40 pixels from the
published place it differs by more than is accepted. So give both that place and the pixel
there, as for an older geometry.

### The filter

A filter moves where the mask appears on the detector, and CRPIX does not hold that.
`nircam_filter_pose` gives the shift as the `pose` of the instrument of that filter:

```python notest
from coronagraphoto.observatory import Instrument
from instrumentarium.nircam_frames import nircam_filter_pose

pose = nircam_filter_pose("F444W", SUB320A335R)
# Use the F444W optic, band rule and gain for this exposure.
instrument = Instrument(optic, "long", rule, gain, pose=pose)
```

A pose moves the finished image, the star, the mask and the sky together. The star keeps
its place on the mask, so the light that leaks past the mask is the same. The detector is
that of CRPIX for every filter. The shifts are from the place in F335M, or in F210M in the
short channel. For F444W the shift is (0.177, -0.205) pixels in (column, row), 17 mas,
and for F480M (0.226, -0.899).

The numbers stand in the HISTORY of the in-flight PSFMASK files of
[CRDS](https://jwst-crds.stsci.edu), such as `jwst_nircam_psfmask_0211.fits`, and with the
same digits in a table of [spaceKLIP](https://github.com/spacetelescope/spaceKLIP). That is
one measurement, without errors. Its sign is the one of the mask in those files: the hole
of F250M lies 2.038 rows below that of F335M. That the sky moves with the mask is how this
library reads them. Leave the pose free in a fit, or leave it out.

### The pixel

A NIRCam pixel is not square. Its sides differ by 1 percent and its axes are up to 0.4
degrees from a right angle. The detector holds the two by two matrix of the reference
point, `nircam_readout.NIRCAM_MASK_BASIS_ARCSEC`, in the frame with the second pixel
axis on +y.
Behind the mask 335R it is 0.062016 by 0.062832 arcsec. A square pixel of the mean area
puts a source at 5 arcsec up to 53 mas from where it is. Build the optic
with `detector.grid.basis`.

`nircam_pixel_basis` reads the two sides and the angle from the `CD` matrix, or from
`PC` and `CDELT`, of a file whose distortion was fitted. Before that, in `rateints`, the
pipeline writes a rotation as `PC` and the scales of the two pixel axes as `CDELT`. Such a
header gives None, and the detector takes the published matrix. A `basis_arcsec` that
differs from the published pixel, or a file that differs from the pixel of the detector,
is refused if a side differs by more than a thousandth or the cosine of the angle between
the axes by more than 5e-4 (0.03 degrees).

The rotation of the file has to be the roll that ROLL_REF and V3I_YANG give, to half a
degree, with east left of north. An image that another tool has turned or mirrored often
keeps these keywords, and is refused.

The ideal frame of the SIAF is that of an aperture without its distortion, in arcsec
about its reference point. The second pixel axis gives ideal y. The first is 0.06 to
0.43 degrees from ideal x.
The mask follows the instrument axes. The telescope turns relative to them.

The matrix is that of one point. The distortion that is left out moves a source by less
than 0.01 pixel at 1 arcsec from the mask. At 5 arcsec it is 0.06 pixel behind 335R and
430R, 0.07 behind the wide bar and 0.16 in the short channel.

`PIXAR_SR` is not the area of this pixel. It is the mean area that the calibration uses,
and `PHOTMJSR` with `PIXAR_SR` turn counts into flux, as `nircam_zero_point` does. The
light of an even sky in one pixel is that of its own area, 0.55 percent less behind 335R.

A calibrated image is a surface brightness, in which an even sky is even, and photometry of
a point source on it needs the
[map of pixel areas](https://jwst-pipeline.readthedocs.io/en/latest/jwst/photom/main.html).
So the flat that the pipeline divides by holds the area of a pixel over `PIXAR_SR` as well
as its yield. That is inferred from what the image is, and was not checked on a reference
file. The detector has the area in its pixels, so `nircam_detector` takes it out of the
flat, and `read_nircam_frame` puts it back in the counts, also for a detector without a
flat. The area is that of one point, as the matrix is.

### Units

Each factor enters once, and in one place.

| From | To | Multiply by | Where |
|------|----|-------------|-------|
| MJy/sr in the file | counts/s, flat-fielded | 1 / PHOTMJSR | `read_nircam_frame` |
| counts/s, flat-fielded | counts/s as recorded | flat, or without one the area of a pixel over PIXAR_SR, if the file was divided by a flat | `read_nircam_frame` |
| counts/s as recorded | electrons/s | gain | `read_nircam_frame` |
| electrons/s | electrons in the frame | time | `read_nircam_frame` |
| Jy of a star | electrons/s, all pixels | gain of the detector / (PHOTMJSR 1e6 PIXAR_SR) | `nircam_frames.nircam_zero_point` |
| Jy of a star | photons/s/m^2/nm | 1 / (h wavelength) | `hwoutils.conversions` |

- The time is that from the reset to the last read, summed over the integrations. So the
  frame holds what the detector gives for the light of the whole exposure.
- The flat of the file is undone, because photon noise counts recorded electrons, and
  because the detector applies the yield and the area of a pixel to the light.

### The noise of a slope

The pipeline [fits a line](https://stcal.readthedocs.io/en/latest/stcal/ramp_fitting/description.html)
to the groups of a ramp. A jump or saturation breaks the ramp into pieces, and each piece is
fitted by itself. The weights grow toward the ends of a piece as the signal to noise does.
The variance of a slope is linear in the light:

    variance = rate * photon + read

Both terms follow from how many groups each piece has. The file does not hold these numbers,
but its two variances name them. For pieces of `m` groups, VAR_RNOISE goes as one over the sum
of `m^3 - m`, and VAR_POISSON as one over the sum of `m - 1`. What stands above the sums is
the same in all integrations of a pixel, so one integration that kept its groups gives the
pieces of the others. That needs a file with one plane per integration (`rateints` or
`calints`). A file that holds their average is refused.

**A pixel that fills up** loses the groups after that to the pipeline, and keeps the slope of
those before it. So the detector of a file has no `full_well_e`, which would throw the whole
pixel away, and `read_nircam_frame` refuses one that has. Simulated frames have nothing that
leaves groups out. Give their detector `full_well_e=NIRCAM_FULL_WELL_E["long"]` of
`nircam_readout`, 83,300 electrons in the long channel and 105,750 in the short one
([detector performance](https://jwst-docs.stsci.edu/jwst-near-infrared-camera/nircam-instrumentation/nircam-detector-overview/nircam-detector-performance)),
and a pixel that a ramp fills is unknown.

A pixel that lost groups in every integration, such as one that saturates, needs
`read_noise_dn`: the read noise reference file that the header names in R_READNO. Without it
its pieces are a guess, and the pixel is marked `SUSPECT`. So is one whose two variances fit
two sets of pieces, as 5 and 5 groups or 6, 3 and 2 of 11, or none with up to three pieces.

- **The version of the pipeline.** Up to 2.0.1 the pieces of a ramp were also weighted by their
  photon noise. The fit without it came with stcal 1.19.0
  ([change log](https://github.com/spacetelescope/stcal/blob/main/CHANGES.rst)), and the first
  pipeline that requires that one is 3.0.0
  ([change log](https://github.com/spacetelescope/jwst/blob/main/CHANGES.rst),
  [requirements](https://github.com/spacetelescope/jwst/blob/3.0.0/pyproject.toml)). CAL_VER
  selects the rule. Pipeline 2.0 also runs with a later stcal, and its files do not say so: after
  a jump the wrong rule errs by up to 22 percent in variance.
- **The variances of the file are not the noise.** They belong to other weights than those of
  the slopes. In unbroken ramps of 3 groups or more their sum is up to 15 percent too large or
  9 percent too small, and 12 percent too small for 20 groups.
- **Lines of pixels share offsets.** Each row, each column and the alternating columns have
  their own in every integration: a rate, which a slope takes up in full whatever the weights
  of its groups. An offset drawn anew in every group would add to the variance of each pixel
  whose weights are not even, which differences of flight integrations do not show.
  VAR_RNOISE holds the offsets too, so a measured calibration carries both
  the offsets and the factor `rnoise_scale` on VAR_RNOISE, and `read_nircam_frame` has no
  default for it: the word `"file"` takes VAR_RNOISE as it is. The factor is what the
  variance of empty pixels leaves after the photon noise of the empty sky, which the caller
  names (`sky_e_per_s`), because the model of the fit adds that noise again.
- **Near pixels of a row share more than far ones.** Slow noise of the amplifier changes
  along a row, so each 16 pixels of a row have one more offset (`offsets.part_rms`),
  measured from products of pixels 2 to 8 columns apart. It makes the law of a fit
  (`visit.law` of coronagraphoto, see [A whole visit](real_visit.md)) slower, because
  80 by 80 pixels then have 562 offsets in place of 162. Without it the quoted error of a
  planet is 4 to 6 percent too small: its image is wide. To leave it out, replace
  `part_rms` by zero.
- **A part of the read noise arises before pixels couple.** With `read_noise_couples` in the
  header values, the read noise passes the coupling as charge does, and next pixels share
  1.2 percent of it. That was measured on the long-wavelength detector in F444W, with two
  stars, and is set in `NRCALONG_F444W_MASK335R_HEADER`. Anywhere else the read noise is
  taken as independent from pixel to pixel, because it was not measured there.
- **A frame has a level of its own.** Each integration has its own offset of all pixels
  beyond rows and columns, and the calibration carries its width (`level_rms`), measured
  from differences of integrations. The pipeline divides this offset by the flat, like
  light, so that the structure of the flat is left in every frame. The detector therefore
  needs the flat of the pipeline, and `estimate_read_offsets` too: both take it out again,
  and the offset is even. What all integrations of a frame have in common, such as a
  background, leaves no trace in a difference: it belongs to the model of the scene, or to a
  free offset of the fit.
- **Flags.** {data}`~instrumentarium.nircam_flags.NIRCAM_UNKNOWN_FLAGS` lists those that make a
  value unknown. The meaning of each is in the
  [documentation of the pipeline](https://jwst-pipeline.readthedocs.io/en/latest/jwst/references_general/references_general.html).
  Every other flag of an integration that is used marks the pixel `SUSPECT`, except the
  four that lose groups (`SATURATED`, `JUMP_DET`, `AD_FLOOR`, `CHARGELOSS`). A pixel that
  lost groups or an integration is marked `GROUPS_LEFT_OUT`, and one without a slope in
  any integration `REJECTED`.

## Bad pixels over several exposures

A pixel with a cosmic ray is bad in one exposure. A dead or hot one is bad in all of them,
and can leave charge in good pixels beside it that no flag names. Put the exposures of one
detector on one window, by their detector addresses, with NaN where one of them saw
nothing. Any mix of stars, rolls and dithers will do.

```python notest
from instrumentarium.bad_pixels import lasting_bad_pixels, spoiled_neighbors

# (exposure, row, column): unusable pixels, data less the model, and its error
lasting = lasting_bad_pixels(bad, seen)
spoiled = spoiled_neighbors(leftover, sigma, bad, lasting, false_rate=1e-3)
good = seen & ~(bad | lasting | spoiled)
```

`spoiled_neighbors` takes the four sides of a bad pixel together, and its four corners. It
asks whether their mean leftover stands out from the pixels around in the average of all
exposures, and still does without any one of them. The same number around the pixels that
have no bad one near says how far clean ones scatter, so an error of the model that is
alike everywhere moves the line and is not called a spoiled pixel. Put an error of the
model that grows with the light into `sigma`. Otherwise the brightest pixels set the line
for all. If the model was fitted to some of these stars, name the star of each exposure in
`source`, because the same pixel can then be left too bright in one and too faint in the
next. A pixel that leaks to one side only is diluted by the three others, and a mean of
the four that stands out masks all four.

## Frames and the y inversion

For a visit use `NIRCamInputs.from_bundle(bundle, header=header)` with the header
from `open_nircam_file`. It reads `V3I_YANG` from that exposure. Without a file,
pass `v3_idl_y_angle_deg` to `NIRCamInputs` or `from_bundle`. Published values in
`nircam_readout.NIRCAM_MASK_V3_IDL_Y_ANGLE_DEG` use the same aperture names and
SIAF version as the pixel bases. An optic requires an angle, including an explicit
zero for aligned axes.

- The SIAF `V3IdlYAngle` runs from V3 to ideal y. For NIRCam the second pixel
  axis points `ROLL_REF + V3I_YANG` degrees east of north. With east left and
  rows up, the telescope pattern turns clockwise from the instrument axes by
  0.078 degrees at MASK335R and 0.177 degrees at MASK430R.
- The input pupil and telescope path use +x along V2 and +y along V3. The
  optic turns them counterclockwise by the aperture angle before the
  `inversion` stage reflects y. It places the mirror outline geometrically and
  evaluates the modes in telescope coordinates. For sampled maps it uses
  bilinear interpolation of amplitude and cubic interpolation of path. Use an
  outline to preserve narrow gaps and struts.
- The mask, Lyot stop, wedge, SI path, and support stay on the instrument axes.
  This assumes that the stop is aligned with the instrument. The field angle
  alone does not measure the alignment of the pupil wheel. At 0.18 degrees
  the mirror rim at 3.3 m moves 10.4 mm relative to that stop.
- Source positions are in the detector-oriented output frame (x right, y up),
  like STPSF's `source_offset_x` / `source_offset_y`. The tilt is applied at
  the entrance pupil with its y component reflected, so the image lands at
  `+position`. The focal mask is centered at its own `center_arcsec` in the
  same frame, independent of the source.
- For comparison with STPSF's undistorted `OVERSAMP` image, use
  `v3_idl_y_angle_deg=0.0`. In that frame the sky axes are -V2 and +V3
  (`VIdlParity = -1`). STPSF's `apply_rotation` turns the finished image,
  including the mask and stop. Here the relative angle acts before propagation.
  Ideal and science frames have the same parity.
  The raw detector ("det") frame is a different frame: for NRCA5 its x axis
  is reversed relative to sci (`DetSciParity = -1`).

This stage is the one explicit exception to the library's rule that no plane
in a chain is parity-flipped; see the physicaloptix conventions page.

## OPD sign mapping

`NIRCamInputs` holds OPDs in this library's convention: nanometers of
accumulated optical path (a positive OPD is a delayed wavefront), phasor
$\exp(+2\pi i\,\mathrm{OPD}/\lambda)$ and forward kernel
$\exp(-2\pi i\,u x)$. STPSF (POPPY) writes OPDs in the Wyant-Creath sense, a
positive OPD being an advanced wavefront, with forward kernel
$\exp(+2\pi i\,u x)$ and the same phasor. The same physical surface error
therefore has opposite OPD signs in the two codes, and the same physical field
is represented by complex-conjugate amplitudes; intensities agree sample by
sample. The bundle readers convert each OPD once, at the import boundary:

$$
\mathrm{OPD}_\mathrm{nm} = -10^{9}\,\mathrm{OPD}_\mathrm{m}.
$$

Real amplitude transmissions (pupil, mask, Lyot stop, SI support) are
conjugation-invariant and are used as given.

## Normalization

The light of a source into the entrance pupil is one, the normalization STPSF
applies with `normalize='first'`. No later renormalization happens, so an image of
`columns` is the share of that light per arcsec$^2$, and finite-field, mask and Lyot
losses are kept.

## The focal-plane mask

{class}`~physicaloptix.elements.BandLimitedRoundMask` is the round
band-limited occulter (MASK210R, MASK335R, MASK430R): amplitude transmission
$t(r) = 1 - (2 J_1(s)/s)^2$ with $s = \sigma r$ truncated at the second zero
of $J_1$, followed by rectangular override regions (the ND squares, the opaque
holder edge and the glass edge). It is evaluated analytically at each
wavelength.

The `focal_mask` stage ({class}`physicaloptix.elements.AngularMask`) samples the
mask `mask_oversample` times per $\lambda/D$ over the whole band of the pupil
samples, with the $\lambda/D$ of each wavelength. The NIRCam masks are not
compactly supported (the holder and glass edges run across any window), so no
narrower window is offered.

## The prescription bundle

`NIRCamInputs.from_bundle(path)` reads a self-describing directory. The package reads a
bundle and does not write one. A bundle holds the arrays of an STPSF model of NIRCam,
written by the user in this layout:

| File | Content |
|------|---------|
| `manifest.json` | bundle name, each file's name and SHA-256, and the analytic focal-mask record |
| `pupil_amplitude.fits` | pupil amplitude transmission (required) |
| `ote_opd.fits` | OTE OPD in meters, entrance frame |
| `lyot_stop.fits` | Lyot-stop amplitude transmission, exit frame |
| `si_wfe_opd.fits` | SI OPD in meters, exit frame, at header `WAVELEN`; extension `SUPPORT` holds its amplitude support |
| `focal_mask.fits` | the mask as STPSF sampled it, checked against the analytic record |

Every file carries `CONTENT`, `BUNIT`, `PIXUNIT` and `NPIX`. Pupil-grid files
carry `PIXSCALE` in m/pix (`PIXUNIT = 'm/pix'`), the optical axis
at `CENTERX = CENTERY = (NPIX - 1) / 2` and `PHASECNV` (the STPSF phasor).
Every file is checked against its manifest hash before use, and a unit, grid,
convention or checksum mismatch raises. The full layout is in the
`from_bundle` docstrings.

Only round masks are read. A focal-mask record whose kind is not `nircamcircular`,
or that has a rotation, is refused, so there is no optic for a bar mask.

## Band integration

{func}`~instrumentarium.nircam_optics.nircam_optics` accepts every wavelength of its band, and a
camera draws its images at the nodes of an `optixstuff.light.BandRule`. Each node has
its own $\lambda/D$ scale, OPD phase, mask sampling and SI path, and all of them land
on the grid of the detector.

**The curve of the filter is not read at the nodes.** The observatory places them where
{func}`~instrumentarium.nircam_response` passes light, and the light of a band is the
integral of spectrum and curve over all wavelengths, with any number of nodes. So the
knots of the response need no breaks. A path that bends sharply in wavelength does:
give the wavelengths of the maps of `si_map` as `breaks_nm` of `BandRule.from_band`
where they differ by much. A rule is made as `BandRule.from_band(band, order=3)`, as on
the page [A whole visit](real_visit.md). How it places its nodes, and what `breaks_nm`
does there, is defined in optixstuff.

## Detector pixels

{func}`~physicaloptix.sources.integrate_detector_pixels` integrates an
oversampled energy image over detector pixels once, by summing the
`oversample x oversample` samples inside each pixel: the composite midpoint
rule, and STPSF's `DET_SAMP` rule. Its error falls as `oversample**-2`; no
further pixel kernel may be applied afterwards. It returns a block sum of
energies, whereas {func}`physicaloptix.ifs.pixel_integrate` returns the window
mean of an intensity: on aligned windows the first is `oversample**2` times
the second. The detector of the camera,
{func}`~instrumentarium.nircam_detector`, does not call it. It is an
`IntegratingDetector` of chargedup, which also applies charge diffusion and
inter-pixel coupling.

(nircam-live-optic)=
## NIRCam as a live optic

{func}`~instrumentarium.nircam_optics.nircam_optics` puts the same prescription into a
`physicaloptix.live.LiveOptics`, which every camera and fit reads. It gives the images of
the path above at any wavelength of a band.

```python notest
from instrumentarium.nircam_optics import nircam_optics
from optixstuff.light import Pose, Wavefront
from optixstuff.spectral import Band

optic = nircam_optics(
    inputs,
    Band(3880.0, 4986.0),
    detector.grid.basis,
    si_map=si_map,
    si_tilt_reference_nm=3350.0,  # or None for maps without the tilt
    response=response,
)
star = optic.columns(
    [0.01, 0.0],  # the star on the mask, in arcsec
    None,
    nodes_nm,
    detector.cells(),
    Wavefront(("ote_z5",), [12.0]),  # nm
    Pose([0.0, 0.02]),  # where the detector sits, in arcsec
)
```

`optic.columns` takes, in order: the place of the source in arcsec on the axes of the
detector, the diameter of a star in arcsec or None for a point, the wavelengths in nm,
the grid of the image, and, if given, a `Wavefront` of named modes and the `Pose` of the
detector. A star of up to `point_star_arcsec`, 1 mas by default, is drawn as a point. A
larger one is refused: build the optic with a larger value, or with None to draw the disk
of every star. Here `inputs` and
`detector` are those of the sections above, `response` is that of `nircam_response`, and
`nodes_nm` are the nodes of a `BandRule`. The package does not make `si_map`. The caller
gives the path of the instrument as `(wavelengths_nm, maps_nm)`, at wavelengths that span
the band, in nm on the pupil grid of `inputs` and positive where the light is late.

| What moves by a positive amount | The image | The star on the mask | The same as |
|---------------------------------|-----------|----------------------|-------------|
| pointing, `offset_arcsec` | moves with it | moves, and leaks another amount of light | a tilt of the path in front of the mask |
| detector, `Pose` | moves with it | stays | a tilt of the path behind the mask |

The pointing `offset_arcsec` is the place of the source that the optic takes, in arcsec.
An exposure holds the pointing in mas, as `Pointing.offset_mas` of optixstuff, which
`read_nircam_frame` sets from `pointing_offset_mas`.

A path that rises toward +x or +y of the detector moves the image that way. The maps of
the telescope are in the frame of V2 and V3, which the relay turns over in y. The path of
the instrument is measured at some wavelengths and linear between them. It is not
extended beyond them.

The substrate of the coronagraph's Lyot stop is a wedge, which tilts the path of the
instrument by an amount that depends on wavelength. The maps are referred to the mean of the band with the
curve of STPSF for the long channel (reference 3350 nm, 2500 to 5000 nm, fitted up to
4500 nm) or the short one (reference 2100 nm, 1700 to 2300 nm). A mean outside these is
refused, and an optic without a stop gets no such tilt. The mean is that of `response`,
which is then required. `si_tilt_reference_nm` has no default: a table whose
mean tilt was taken out and one that still has it look alike, so the caller says which.
For the maps of STPSF, and so for those of a bundle, it is 3350 nm in the long channel
and 2100 nm in the short one: there the wedge leaves no tilt in them. A wrong choice
moves the image by the tilt of the wedge, and nothing reports it.

The pixel basis needs a positive determinant. On which side of north the detector shows
east is the parity of the pointing.

Two exposures at different rolls that share an unknown image of the star tell the change
of the pointing from the change of the detector's place. They do not tell a pointing that
both share from a shift that both share: on a planet away from the mask the two look the
same.

## The camera

The pieces of one NIRCam configuration are all built from public files and the
calibration values of one exposure ({class}`~instrumentarium.NIRCamHeader`).
[A whole visit](real_visit.md) puts them together.

| Piece | Built from |
|-------|------------|
| optic | {func}`~instrumentarium.nircam_optics.nircam_optics`: the prescription over a band, with the wavefronts as named modes |
| stop outline | the level-one-half contour of the Lyot raster of the bundle ({func}`~instrumentarium.lyot_outline`), a declared reconstruction: its edge is within a small fraction of a sample for a graded raster and within half a sample for a binary one; its place and the offset of its edge can be free in a fit |
| mirror outline | optional: the segments, gaps and struts of a pupil raster as straight edges ({func}`~instrumentarium.mirror_outline`), with an offset each for gaps, struts and rim that a fit can free |
| wavefront modes | Noll Zernike modes made tilt free under the entrance amplitude (telescope) and under the stop and SI support (instrument) |
| detector | {func}`~instrumentarium.nircam_detector`: pixel box, charge diffusion, inter-pixel coupling from `ALPHA` and `BETA` of the IPC reference file, gain |
| zero point | {func}`~instrumentarium.nircam_zero_point`: `PHOTMJSR` and `PIXAR_SR` of the calibration and the gain of the detector, on the infinite aperture. With a flat, that gain is the calibration gain times the mean of the flat, over the area of a pixel divided by `PIXAR_SR` |
| frames | {func}`~instrumentarium.read_nircam_frame`: a slope image in electrons, with its noise |

The charge-diffusion width is a field of
{class}`~instrumentarium.NIRCamHeader`; the width of
`NRCALONG_F444W_MASK335R_HEADER` is the STPSF default, a heuristic prior and not a
measured sensor constant. Its `PHOTMJSR` was measured behind the mask 335R and its
Lyot stop, and is not that of the clear pupil. The fields `read_noise_e_rms`,
`dark_current_e_per_pixel_s` and `bunit` are not used. The read noise comes from
VAR_RNOISE of the file and `noise_calibration`, the dark current from `dark_e_per_s` of
`read_nircam_frame`, and the unit from BUNIT of the file.

## Validation

Data-free tests pin the conventions (signed tilt and OPD anchors on even and
odd grids, the y inversion, the unity-mask identity, band nodes propagated
independently, second-order pixel convergence). The cross-code comparison
with STPSF references is the instrument benchmark in `tests/benchmark/`,
described with its environment variables and gate on the
[validation](validation.md) page.

## The Roman compact train

{class}`~instrumentarium.RomanCompact` is the monochromatic compact
model of the Roman Coronagraph: the same plane sequence as the compact
prescription distributed with the Roman preflight PROPER models, on the
prescription's own grids. It holds the arrays read from that prescription
(entrance pupil, shaped-pupil mask, focal-plane mask, Lyot stop, and optional
DM surface maps) and the grid sizes that go with them;
`RomanCompact.propagate` returns every stage as an array. Three lengths have defaults, in
meters: `primary_diameter_m=2.4`, the circumscribed primary that sets lambda/D,
`beam_diameter_m=0.0463`, the beam at DM1, and `dm_separation_m=1.0`, from DM1 to DM2.

| Stage | Plane | What it applies |
|-------|-------|-----------------|
| `entrance` | pupil | pupil amplitude normalized to unit total intensity, source tilt |
| `dm1` | pupil | DM1 surface as twice-surface phase |
| `dm2` | pupil | Fresnel relay to DM2, DM2 surface |
| `back_to_dm1` | pupil | Fresnel relay back to DM1, trimmed to `n_big` |
| `pupil_mask` | pupil | shaped-pupil mask (when present) |
| `fpm` | focal | field at the focal-plane mask, before the mask (when present) |
| `fpm_exit` | pupil | field after the mask, trimmed to `n_small` |
| `lyot` | pupil | Lyot-stop amplitude |
| `image` | focal | Fraunhofer transform to `output_dim` samples (an odd number, `pupil_diam_pix / n_small` lambda/D apart, with D the `primary_diameter_m`), transposed |

Two mask forms are supported. A shaped-pupil design (`kind="spc"`) applies a
real mask directly between a forward and a backward matrix Fourier transform,
returning onto a grid `pupil_diam_pix` samples wide. A hybrid-Lyot design
(`kind="hlc"`) applies its complex mask in Babinet form: the field times the
mask's clear transmission, plus the backward transform of the forward field
times the mask minus that transmission. The prescription subtracts one instead,
which is the same for its masks, whose clear transmission is one.

### Conventions

Every stage array is in prescription units (the physicaloptix field times the
plane's sample spacing, so the sum of squared magnitudes is the fraction of
entrance energy) and in prescription orientation. Arrays are centered at the
integer sample `n // 2`; {func}`~physicaloptix.proper.proper_trim`
crops and pads about that center. Three differences between the two codes are
handled inside the model rather than left to the caller:

- **Half-pixel grids.** On even grids physicaloptix samples sit half a sample
  from the prescription's. The source tilt is re-referenced by a constant
  phase and the image by the resulting linear phase, so complex fields match,
  not only intensities. The shaped-pupil return grid must therefore be an
  integer number of samples with the parity of `n_big`, or the forward and
  backward half-sample phases do not cancel; the constructor rejects any other
  combination.
- **Transform sign.** The prescription's transform to the mask plane uses a
  `+i` kernel and physicaloptix uses `-i`, so masks are applied rotated by
  180 degrees. Masks must be square with an odd side, for which the rotation
  is exact.
- **Output transpose.** The prescription transposes its final image, so the
  source offset `source_x_lod` lands on output columns and `source_y_lod` on
  output rows. Offsets are in lambda0/D at `lam0_nm` and scale as
  `lam0_nm / wavelength_nm` at other wavelengths.

DM surfaces enter as surface-height maps on the `n_small` grid. A positive
height is a displacement of the facesheet into the DM, which delays the
reflected wavefront by twice the height (the prescription's convention, which
neglects the cosine of the DM's incidence angle); maps measured positive away
from the DM must be negated first.

{func}`~instrumentarium.roman.dm_surface` makes those maps from
actuator heights the way the prescription does: the heights are placed on a grid
sampled like the influence function, convolved with it, and projected onto the
wavefront grid through the DM tilts with cubic-convolution interpolation
(Keys, $a = -0.5$). The DM2 left-right flip applies to the actuator array and the
influence function, while the tilts stay in wavefront coordinates and the
actuator center indexes the flipped array. The map equals PROPER's `prop_dm`,
run with PROPER's compiled cubic-convolution library, to rounding for every
Roman DM geometry (a tilt about one axis) and equals PROPER's single-threaded
interpolation for any tilt; this comparison is run against PROPER outside the
test suite. PROPER's default threaded interpolation differs for a rotation about
the optical axis or tilts about two axes: it takes every output sample's x
weights from the first row of samples, which is exact only when the x sample
coordinate varies along columns alone, while this function interpolates each
sample at its own coordinate.

{func}`~instrumentarium.roman.dm_strokes_from_volts` turns commanded
voltages into the heights {func}`~instrumentarium.roman.dm_surface`
takes, as the prescription's DM model does: voltages are quantized down to the
driver step, {func}`~instrumentarium.roman.volts_to_stroke` converts
them with each actuator's measured stroke table and its voltage-dependent 3 x 3
coupling to the neighbors, and the result is referenced to zero median over the
live actuators and negated. The quantization passes gradients straight through,
so a Jacobian with respect to voltages is that of the unquantized conversion.
The calibration tables are inputs (their temperature interpolation belongs to
the caller), and the voltages are assumed to satisfy the neighbor rule already.
The flight DM model adds three wavefront terms after each DM surface: the DM's
static surface-figure map and its bias-proportional map (scaled by
{func}`~instrumentarium.roman.dm_median_volts`, the median of the
quantized voltages over live actuators), both reflected at -2x, and 50 nm of
Noll Z6 over the beam radius. `RomanCompact` takes their sum as `dm1_wfe_m` and
`dm2_wfe_m`; the caller resamples the maps, whose sampling and orientation come
with the calibration data. The measured influence function is an input to
{func}`~instrumentarium.roman.dm_surface` like any other.

### Validation

Data-free tests state the prescription's matrix Fourier transform and its
final focusing step directly in NumPy and require the model's mask-plane,
mask-exit and image fields to match them to $10^{-12}$ of their peak, for an
asymmetric shaped-pupil mask and a patterned complex hybrid-Lyot mask. Further
tests pin the DM map (a poke on a commensurate grid reproduces the influence
function sample for sample, also at a scaled actuator pitch; a half-sample
offset interpolates with the Keys weights; the left-right flip with an
asymmetric center and influence function; cosine foreshortening under x and y
tilts; the left-handed rotation about the axis; the Jacobian with respect to the
heights; input validation), the voltage conversion (each actuator's own table,
clamping at the table ends, rectangular arrays, coupling onto the neighbors with
the array edge dropped, coupling interpolated in voltage, quantization and the
live-actuator median, gradients through the quantization), the
integer-centered trim, entrance normalization, energy
conservation on an odd grid, the tilt phase and its direction on output rows
and columns, the Fresnel round trip, the twice-surface DM phase at each DM
plane, and the grid checks above. A cross-code comparison with the PROPER
compact prescription itself needs the prescription package and is not part of
the test suite; see the [validation](validation.md) page.

## The Roman full train

{class}`~instrumentarium.RomanFull` runs a PROPER-style optical train
given as an ordered list of steps: propagations, thin lenses, element
multiplications, wavefront terms, normalizations of the field to unit total
intensity (`("normalize",)`), DM surfaces, and the two focal-mask blocks (see
{mod}`instrumentarium.roman_full`). It was built to run the full Roman
Coronagraph preflight train (telescope, relay optics, both DMs, masks and
imaging lens) on the propagation grids of the PROPER library. The Roman step list
and its data are not distributed with instrumentarium: a caller transcribes the
steps from the `roman_preflight_proper` package and loads its pupil, mask, map
and DM calibration files.

Requires user-supplied Roman steps and calibration arrays.

```python notest
from instrumentarium.roman_full import RomanFull, compile_train

plan = compile_train(
    steps, lam_m=575e-9, n=1024, beam_diameter_m=2.363114, pupil_diam_pix=309.0
)
# build the element arrays, using plan.beams[i].dx for any array that step i
# applies on the propagation grid
model = RomanFull(
    arrays=arrays,
    program=plan.program,
    n=1024,
    lam_m=575e-9,
    pupil_diam_pix=309.0,
    final_dx_m=plan.final.dx,
)
fields = model(taps=("FPM", "LYOT STOP"))  # fields["end"] is the last plane
```

In `compile_train`, `lam_m` is the wavelength in meters, `n` the size of the grid (even),
`beam_diameter_m` the diameter of the entrance beam in meters and `pupil_diam_pix` that
diameter in samples. The numbers above stand for those of the prescription whose steps
are transcribed.

Propagation follows PROPER (Krist 2007). A Gaussian pilot beam travels with the
field. A propagation whose ends both lie within one Rayleigh distance of the
pilot waist uses the paraxial Fresnel transfer function on a fixed grid. Any
other propagation is split at the waist: a leg inside the Rayleigh distance uses
the transfer function, and a leg outside it uses a single-FFT Fresnel transform
between a planar reference surface at the waist and a spherical one centered on
it, which sets the sample spacing to $\lambda |dz| / (n\, dx)$ with $dz$ the
leg length. A lens moves the pilot waist and applies only the part of its phase
that the change of reference surface does not absorb. None of this reads the
field, so `compile_train` resolves the whole schedule (every plane's sample
spacing and every propagation's operations) in NumPy when the model is built,
and JAX runs only FFTs, the matrix Fourier transforms at the focal masks, quadratic
phases, element multiplications, the normalizations and the DM surfaces (a convolution
with the influence function and a cubic interpolation). Fields are held in PROPER's
layout internally and returned integer-centered at `n // 2`.

Arrays that depend on a plane's sample spacing are built by the caller from the
beam `compile_train` reports for their step:

- surface error maps, resampled with
  {func}`~physicaloptix.proper.resample_map`, which reproduces
  PROPER's cubic-convolution edge rule (the integer sample index is clamped to
  $[2, n-2]$ and the fractional offset kept, so samples beyond a map continue its
  edge);
- the field stop, from
  {func}`~physicaloptix.proper.ellipse_mask` (PROPER's
  antialiased circle, 11 x 11 subsamples on edge pixels);
- each DM's wavefront terms (above), with the Z6
  ({func}`~physicaloptix.proper.noll_z6`) normalized to the radius
  of the {class}`~physicaloptix.proper.PilotBeam` at the DM. The
  bias-proportional term is fixed when the arrays are built, so it does not follow
  later changes to the DM heights.

{func}`~instrumentarium.roman_full.detector_image` applies the
prescription's last steps: the residual quadratic phase of a pupil not at the
lens front focus, a constant factor $\exp(-0.1 i)$, the detector orientation, and
either a crop to `output_dim` (the default, `mag=None`) or a damped-sinc zoom by
`mag` to the detector sampling that conserves amplitude.
{func}`~instrumentarium.roman_full.polarization_maps` builds the
primary-plane amplitude and phase for one polarization condition from the
tabulated Zernike coefficients, as scalar maps (one run per condition), where
condition 10 averages the four pair maps to drive a single mean-aberration run.
To form an unpolarized detector image as the incoherent sum of the four pair
intensities, stack the four maps in `POLARIZATION_PAIRS` order
`(-2, -1, 1, 2)` with
{func}`~instrumentarium.roman_full.polarization_pair_maps`, resample or trim
them to the model grid, and pass the stacked arrays to
{func}`~instrumentarium.roman_full.unpolarized_intensity`. By default each pair
receives weight `1/4`, which assumes each pair run is normalized to unit beam
energy, for example by a `("normalize",)` step. Passing
`weights=(0.0, 0.5, 0.5, 0.0)` or `weights=(0.5, 0.0, 0.0, 0.5)` selects a single output polarization channel by
combining the two matching input pairs for that output direction.

The schedule is fixed per wavelength, so the model is differentiable with
respect to array values (DM heights, maps, mask transmissions) but not with
respect to wavelength, distances, or the region a focal mask treats as
patterned. Enable `jax_enable_x64` before building the model for agreement with
PROPER at double precision.

### Validation

Data-free tests pin the planner (regime selection, the sampling change through a
focus, a relay's return to a planar reference, the `to_plane` override, the
rejection of odd grids), the array operations (the transfer-function hop equals
the same-grid {class}`~physicaloptix.transforms.Fresnel` hop, energy
conservation, a planned focus reproduces the Gaussian-beam amplitude from the
complex beam parameter, stacked fields match single ones), a DM-height
Jacobian against central finite differences, and the helpers (the edge rule
against values measured from PROPER's interpolation, the zoom, the mask, the Z6
normalization). The plane-by-plane comparison with the full prescription needs
the prescription package and is not part of the test suite. See the
[validation](validation.md) page.
