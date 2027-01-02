# Two lines through the NIRSpec image slicer

A point illuminates several slices. At a given wavelength the grating
adds their complex fields. Independent points and wavelengths add in
power. This scalar model uses a rectangular pupil mirror per slice,
clear slits and equal initial beam delays. Mirror and grating widths
project to 16.6 by 7.9 m on the primary by assumption. The example uses a uniform square test pupil.

## Coordinates and units

Source positions are offsets in V2 and V3, in arcsec, from the IFU
reference at the middle of the calibrated band. Add a companion's
offset to the star's position. The camera subtracts the pointing,
so positive pointing moves the source in the negative direction.
`camera.sky_to_slicer(offset_arcsec, nm)` maps that difference to
rectified coordinates across and along the slices. The reference
moves by up to 12.32 mas from midband in the calibration below.
The projection follows it at every optical wavelength. Give the
telescope amplitude and path with +x toward V2 and +y toward V3.
The builder pads the pupil, turns it by -41.026 degrees and reflects
its y axis. It derives the angle from the along-slice direction at
midband. The across and along axes have negative parity in V2,V3.
For a source direction $s$ in radians, a path $-r \cdot s$ across
the entrance pupil moves the image in the same direction as the
source. The pupil follows the slit direction. The sky projection
also includes the small shear between the two rectified axes.

To use a measured mirror map, follow the [NIRISS example](niriss.md)
with `field_dep_table_nirspec.fits` as `field_table` and the IFU
reference in `v2v3_arcsec`. Keep the NIRCam `sensing_field_table`.
The reader subtracts each instrument's mean field focus in the
[STPSF convention](https://stpsf.readthedocs.io/en/latest/_modules/stpsf/opds.html)
(-31.469 nm for NIRSpec and -11.400 nm for NIRCam). Pass
`wavefront.opd_nm` to `instrument.telescope` on the same pupil grid.

The slit plane uses the collimated beam direction, measured in
sky-equivalent arcsec. Subtract the mean incident tangent and divide
by the mean change in tangent per rectified arcsec on each axis.
Grating pitch, slit offsets and diffraction distances use that plane.

Each science image has 2048 rows and columns numbered from zero.
Columns increase with wavelength on both chips. The reference reader
reverses both axes on NRS2 once. Detector coordinates in arcsec measure
length with the camera's plate scale. They carry no sky orientation.

The product of `PointSource.flux` and each entry of `spectral_weights`
is **expected electrons per bin before the modeled openings**.
For a continuum, multiply photons per second per square meter per nm
by collecting area, exposure duration, throughput, quantum efficiency
and the quadrature weight in nm. Exclude losses traced here. Use
`hwoutils.conversions.mag_to_flux_jy` for AB magnitudes and
`jy_to_photons_per_nm_per_m2` for flux densities. An unresolved line
supplies its integrated count once. The result is expected electrons.
Apply gain and duration separately for DN/s. Pass the images to a
detector for background, bad pixels and noise.

### Comparing native rates

Use the charge from one exposure, before pixel coupling, and its
duration. Apply the detector response before masking or cropping.
For a cutout include a margin of half the kernel size. Use a unit-sum
kernel in detector row and column order, or `[[1.0]]` if the prediction
already includes the response.

```python notest
from instrumentarium.nirspec_rates import predicted_rate, rate_pixels

rate, weight, header = rate_pixels(rate_path)
charge = images[header["DETECTOR"]]
model = predicted_rate(charge, exposure_s, gain_e_per_dn, kernel)
```

Both images are in DN/s. The weights use the sum of the photon and
read variances and ignore covariance between pixels. A zero photon
variance can come from a negative estimate. Such pixels and invalid
measurements have zero weight and zero returned rate.

An early slope can survive a later saturation or jump. The default
`RATE_REJECT` excludes DO_NOT_USE, NON_SCIENCE, DEAD, HOT, LOW_QE,
NO_SAT_CHECK, UNRELIABLE_DARK, UNRELIABLE_SLOPE and REFERENCE_PIXEL.
Set `reject_bits` to your own [JWST pixel mask](https://jwst-pipeline.readthedocs.io/en/latest/jwst/references_general/references_general.html#data-quality-flags).
DO_NOT_USE always applies. To exclude saturation too, pass
`reject_bits=RATE_REJECT | 2`.

### The error of a row mean

NIRSpec reads its pixels along the columns of these images, one after the other, and the
level of the amplifier drifts meanwhile. So the read noise of neighboring rows is partly
the same. Measure how much on pixels without light, such as those between the slices, in
the difference of two exposures. Then get the covariance of the mean over some columns in
each row of a slice:

```python notest
from instrumentarium.row_noise import row_mean_covariance, shared_read_noise

# (pair of exposures, row, column), with variance 0 where a pixel is lit or bad
shared = shared_read_noise(first - second, variance_of_both, reach=(16, 63))
# (row, column) of one slice: weights of the mean, and VAR_RNOISE
weights = good / good.sum(axis=1, keepdims=True)
covariance = row_mean_covariance(weights, read, shared)
covariance += np.diag((weights**2 * photons).sum(axis=1))
```

A gap between two slices may be narrower than a slice. The distances in rows then end at
the height of the gap, and `shared_read_noise` refuses a longer `reach`. Take a wider dark
part of the detector for the rest. A level that a whole exposure shares makes all rows
alike. Leave it in for a fit that has no free level. One that has is not hurt by it.

`shared[0, 63]` is the variance of a dark pixel over the one in the files. It has the
photon noise of the sky and the dark current in it. The table is a mean of products, with
noise of its own, so use enough pixels that its far entries are not larger than what they
measure: the scatter of an entry is about one over the root of the number of pairs.

## A star and a line companion

Set `NIRSPEC_CRDS_DIR` to a directory containing the eleven public
[CRDS reference files](https://jwst-crds.stsci.edu/unchecked_get/references/jwst/)
listed by `nirspec_files()`. The default selection is G395H and F290LP in
`jwst_1584.pmap`, science branch from July 24, 2023. This example
requires those files and the JWST extensions of ASDF.

For an exposure, pass `gwa_tilts=(header["GWA_XTIL"], header["GWA_YTIL"])`
to `NIRSpec.from_calibration` or `read_nirspec_geometry`. As in the
[JWST pipeline](https://jwst-pipeline.readthedocs.io/en/stable/_modules/jwst/assign_wcs/nirspec.html#correct_tilt),
the calibrated X reading sets the rotation about Y and vice versa.
Omit the pair to use the reference angles on both chips.

G235H with F170LP needs `nirspec_files("G235H")`, `grating="G235H"` and a
`band` from 2870 nm up, since the default sampling does not resolve shorter
waves. Source offsets count from the sky reference at the middle of the
band, so both gratings share them when they read the same band.

```python notest
import os
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from hwoutils.files import save
from hwoutils.precision import enable_x64
from instrumentarium.nirspec import NIRSpec
from instrumentarium.nirspec_files import nirspec_files
from physicaloptix import PointSource
from stdatamodels.jwst import datamodels

enable_x64()
root = Path(os.environ["NIRSPEC_CRDS_DIR"])
with ExitStack() as stack:
    files = {
        name: stack.enter_context(datamodels.open(str(root / name)))
        for name in nirspec_files().values()
    }
    instrument = NIRSpec.from_calibration(files, work_bytes=384 << 20)

camera = instrument.camera
save("g395h.hwo", camera.geometry)
pupil = np.ones((128, 128))
optics = instrument.telescope(pupil, 6.5, n_ote_modes=13)
star = PointSource([0.0, 0.0], spectral_weights=[1e6, 8e5])
planet = PointSource([-0.328, 0.377], spectral_weights=[0.0, 4e4])
images, budget = instrument.expose(
    optics,
    [star, planet],
    np.array([3440.0, 4630.0]),
    pointing_arcsec=(0.004, -0.003),
    lines=True,
)
print({name: float(image.sum()) for name, image in images.items()}, budget)
```

![Detector cutouts around the two lines. The companion emits on NRS2 only.](_static/nirspec.png)

## Where a point's line falls

A line from a point off the middle of a slice is not centered on the slit.
`line_moments` gives the light, the middle in columns from the middle of
the slit and the variance in square columns, for every slice and detector.
It uses the slices, mirrors and grating that draw the images. This example
compares the two gratings at 3 um, where they overlap:

```python notest
from optixstuff.spectral import Band

band = Band(2950.0, 3100.0)
for grating, chip in (("G395H", "NRS1"), ("G235H", "NRS2")):
    with ExitStack() as stack:
        files = {
            name: stack.enter_context(datamodels.open(str(root / name)))
            for name in nirspec_files(grating).values()
        }
        part = NIRSpec.from_calibration(files, grating=grating, band=band)
    optics = part.telescope(pupil, 6.5)
    lines = part.line_moments(optics, [0.02, 0.0], 3025.0, half_width_px=5.0)
    light, middle_px, variance_px2 = lines[chip]
```

The wings of a diffracted line make the variance grow with
`half_width_px`. Compare only values of the same width, and add 1/12 for
the pixels. For nm divide by the slope of `geometry.slit_to_pixel` in
wavelength, 1.47 columns per nm for G395H and 2.54 for G235H here.

Behind each slice the path can bend the wave over both pupil axes. Pass
`slice_path_nm`, Legendre terms in nm of shape (30, terms in x, terms in y),
to `from_calibration`. The path belongs to the mirrors, so both gratings
take the same array. Entry `[i, 1, 1]` couples the two axes behind slice i.

## Sampling and losses

For continuous spectra, use `rule = camera.rule(band)` and pass
`rule` with counts at `rule.nodes_nm`, including `rule.weights_nm`
once. This prevents beads along a continuum. In this geometry the
largest spectral gap rises from 0.125 nm at 2900 nm to 0.223 nm at
5200 nm. The discrete-line option makes no claim about a continuum.

For a fit, the camera needs a second grid for interpolating the
moving optical response. Take the plan once, outside the fit. In
the following example the pointing is a telescope displacement.
Keep the light fixed on the sky when changing it.

```python notest
positions = np.array([[0.0, 0.0], [-0.328, 0.377]]) - [0.004, -0.003]
delay = instrument.pupil_delay_nm(optics[1], positions)
print(camera.design(delay))
plan = camera.plan(np.array([3440.0, 4630.0]), delay)
print(plan)
```

The pupil delay includes the illuminated extent of a field or a placed stop,
the entrance modes and each screen along the path. A tabulated phase or
dispersion contributes its steepest differential phase slope in reciprocal
wavelength. Use a scalar pupil relay with no extra magnification. A stage
whose delay cannot be bounded stops the calculation.

The plan lists the active chips, exclusive end bin and interval
count per region. Pass it as `plan=plan` to `expose`. The camera
tests the traces on **both** chips for every bin. A change of
illumination outside the plan or a larger delay than it supports
requires a fresh plan. The camera recomputes the openings and
projection from the current geometry. Rebuild the telescope if
the calibration changes its orientation.

### Meshes

The settings are in `camera.sampling`. Override them as keywords
to `NIRSpec.from_calibration`. Shapes count rows then columns.
A field has half the bandwidth of its intensity.

| Mesh and default | Unit | Cutoff or integration rule | Refusal |
| --- | --- | --- | --- |
| Entrance, 226 by 226 | 0.025 rectified arcsec | 0.2 cycles per field sample, 14 weights, margin 9 | Excess cutoff, uncovered opening, missing power over 5 percent or inconsistent normalization |
| Slice and slit, 276 by 40 and 128 by 40 | Local rectified arcsec | Tensor Gauss, mirror and grating bandwidths | Unresolved coordinates, Fourier Gram bound above roundoff or folded slits |
| Grating, 5376 by 240 | Pitch (0.02, 0.04) beam arcsec in x,y | Deposit 112 by 40, read 224 by 160, 0.29 cycles per field sample, margin 8 | Either stencil too coarse or out of room |
| Inverse detector map | Detector pixels | Six Chebyshev nodes on each axis | Nonfinite ray or unsupported projected cutoff |
| Camera field | Three samples per pixel | 0.29 cycles per field sample, 12 weights, margin 8 | Projected field bandwidth too high |
| Intensity | Five samples per pixel | 0.34 cycles per sample, 14 weights, margin 9 | Projected intensity bandwidth too high |
| Pixel and window | Detector pixels | Eight Gauss nodes per axis, 51 by 29 pixels, one-pixel taper | Triple overlap in row or one window reaching two chips |
| Optical interpolation | Inverse nm | Six consecutive colors, `spectral_tolerance=0.001` | Excess delay, insufficient work space or a short inexact stencil |
| Spectral counts | nm | Half a cycle of motion and path difference | Continuum gaps above the local limit |

### What sets the optical spacing

For reciprocal wavelength step $h$ and differential path $D$ in nm,
the sixth derivative of a unit sinusoid has magnitude at most
$(2\pi D)^6$. The product of distances to six unit-spaced nodes is
below 17 throughout the stencil, including both ends. Thus the camera
takes enough intervals to make $17(2\pi D h)^6/720$ at most
`spectral_tolerance`. A region with fewer than six lines uses their exact
colors. The number of colors falls as the sixth root of the tolerance:
`spectral_tolerance=0.064` halves the colors. On the least favorable
detector column of the validation run the largest error then rises from
0.00001 to 0.0005 of the local starlight, or from 0.0008 to 0.0024 of
the photon noise.

The pupil contribution uses the illuminated support in the directions
of the field corners relative to the source, including chromatic motion.
The mirror contributes its full width times the possible distance between
input and output, plus the effects of off-center pupils, walk, slice paths
and relative pistons. The grating sees the whole curved slit. At fixed
pixel offset from the moving trace, a beam displacement $p(\lambda)$
contributes $p-\lambda\,dp/d\lambda$ to the phase slope, projected
onto the rectangular grating. This includes the motion of the inverse
camera map. The model samples the extrema, including the extra half pixel of
quadrature reach, and adds one percent to the moving window term.

The normal plan resolves tails from slit centers up to two slit lengths
away. All slits interfere in the propagated field, including the more
distant ones. Use `all_slits=True` to include every end of every slit
in the delay calculation. The default is an effective delay. Even
the full delay controls the error of a single sinusoid. In a dark
pixel the relative error can be much larger. Compare with direct
`disperse` at selected wavelengths. Its `offset_px` locates a
quadrature point inside the pixel while retaining the pixel's taper.

### Light and slopes

Entrance-grid loss is measured against an independent propagation
of the exit pupil on a larger focal grid. The opening loss extends
from the entrance grid through the pupil mirrors to the exit slits.
The grating projector gives the transmitted power including its
diffracted tails. Its difference from the sampled grating power
is the grating-grid loss. Compare that sampled power with the
integrated patches **before** the window. Their signed difference
is the balance. It must stay within the fraction `power_tolerance`.
A source near an end of a slit at the red edge may need more room.
For example, at 5198 nm a square test pupil required
`box=(55, 37)` and `read=ShortRead(0.29, (224, 192), points=8, margin=8)`.
The taper loss and the light beside the chips are separate.
Overlapping patches read the same coherent sum, so each pixel
has just one owner. The camera adds signed contributions and
clips the final image once. Subtract the booked gain when adding
losses and balance to the recorded light. Gain above one part
in a hundred million of the incident charge is refused.

## Fitting the detector images

`NIRSpec` supplies the pupil orientation, source positions and fit
coordinates to `coronachrome.SlicerFit`. At each color it calls
`LiveOptics.slicer_field` for the wave and the light beyond the grid.
The fit integrates all sources before applying the loss. It differentiates
both the field and its projection onto the moving pixel windows. For a
different instrument, see the coronachrome tutorial *Fit an image slicer*.
The methods below name the two frames `NRS1` and `NRS2`.

Use a fixed spectral grid and a fixed plan for one optimization. Allow
for the largest pupil delay over the intended offsets and path range.
The plan check still runs at each new optical state. An error about
coverage or spacing means the plan needs rebuilding. Keep one reflected
piston fixed or impose a zero mean. Adding the same path to all mirrors
changes no image. Fit angles in radians and path lengths in nm.

### Change all parameters

The loss takes a dictionary of the two complete, clipped images and
returns one scalar. In this example the first pointing supplies synthetic
data with a variance equal to the expected counts plus 25 electrons
squared. The spectra are independent incident electron counts, even
for a bin whose initial count is zero.

```python notest
import jax
import jax.numpy as jnp

nm = np.array([3440.0, 4630.0])
points = [star, planet]
offset = jnp.array([0.004, -0.003])
options = dict(lines=True, plan=plan, pointing_arcsec=offset)
data, _ = instrument.expose(optics, points, nm, lines=True)


def chi(prediction):
    return sum(
        jnp.sum((im - data[k]) ** 2 / (data[k] + 25.0)) for k, im in prediction.items()
    )


(value, prediction, losses), slopes = instrument.value_and_grad(
    chi, optics, points, nm, **options
)
pointing, modes, wheel, pistons, electrons = slopes
```

The five slopes follow the two pointing components, the coefficients
in `optics[1].modes.coeffs` (or None without modes), the four angles in
`camera.geometry.wheel_rad`, the 30 paths in
`camera.relay.slice_piston_nm` and a (bins, points) count array.
Use `eqx.tree_at` on the corresponding optical leaves for a new point.
For a source flux scale, contract its count column with its spectral
weights. A new loss gets one detector derivative, shared by all sources
and wavelengths. The reverse pass holds five preceding profiles and
five outstanding profile derivatives per active chip for one source.
Use this method for a long band. Differentiating an entire `expose`
call directly can retain the history of the band.

### Change spectra only

```python notest
import equinox as eqx

response = instrument.response(optics, points, nm, **options)
counts = jnp.stack([p.flux * p.spectral_weights for p in points], axis=1)


def spectral_loss(e):
    trial = [
        eqx.tree_at(
            lambda p: (p.flux, p.spectral_weights), p, (jnp.ones_like(p.flux), e[:, j])
        )
        for j, p in enumerate(points)
    ]
    frames, _ = instrument.expose(optics, trial, nm, response=response, **options)
    return chi(frames)


value, gradient = jax.value_and_grad(spectral_loss)(counts)
```

The returned `coronachrome.SlicerResponse` stores signed patches per
incident electron after pixel integration. A new spectrum weights those
patches, accumulates the light on both chips and checks the same losses
as a fresh propagation.
The instrument, aligned optics, relative positions in source order,
spectral rule and plan must agree. A changed pointing with fixed sources
therefore requires a new response. Keep the response immutable and pass
the current model and sources on each call.

For 8050 bins including 131 in the overlap, one source requires about
2.91 GB in float64, or 1.45 GB with `storage="float32"`. The latter
rounds the projected patches once. It leaves optical calculations, power
sums and image accumulation in float64. Use double storage for precise
derivatives. Set `max_bytes` explicitly for large responses. It defaults
to 2 GiB and excludes build workspace and the model. The independent
`work_bytes` setting limits simultaneous transforms and rolling tables.
For four points and both chips try `work_bytes=1536 << 20` when building
the instrument. Leave extra memory for compilation, gradients and frames.

### Try a small optical displacement

One direction has the units and shapes of the first four slopes. For
example, use a one milliarcsecond change in the first pointing axis.
Zero entries below can be replaced by correlated path or angle changes.

```python notest
direction = (
    jnp.array([0.001, 0.0]),
    jnp.zeros_like(modes),
    jnp.zeros_like(wheel),
    jnp.zeros_like(pistons),
)
local = instrument.response(optics, points, nm, directions=(direction,), **options)
trial, diagnostics = instrument.expose(
    optics, points, nm, response=local, steps=jnp.array([0.1]), **options
)
print(diagnostics["trial_sigma"])
```

Use the base optics and base pointing here. The order of
`local.directions` fixes the order of the coefficients. Each coefficient multiplies
a direction. You can change the spectra at the same time. Each direction
adds two sets of patches, the first and second directional derivatives.
The trial uses the first derivative. The reported `trial_sigma` sums the
absolute half-curvature corrections by direction, region and source in
each pixel, then takes the largest ratio to the square root of the
predicted electrons with a one-electron floor. It omits mixed derivatives
and higher orders. A change of patch ownership or of the illuminated
chips can invalidate a linear prediction. Treat 0.1 as a reason to shorten
the step or rebuild. Check an accepted point with a fresh propagation,
including the actual wheel and piston values, before using its likelihood.
