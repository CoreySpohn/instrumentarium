# Two lines through the NIRSpec image slicer

A point illuminates several slices. At a given wavelength the grating
adds their complex fields. Independent points and wavelengths add in
power. This scalar model uses a rectangular pupil mirror per slice,
clear slits and equal initial beam delays. Mirror and grating widths
project to 16.6 by 7.9 m on the primary by assumption. Supply the
telescope separately. The example uses a uniform test pupil.

## Coordinates and units

Source positions are offsets in V2 and V3, in arcsec, from the IFU
reference at the middle of the calibrated band. Add a companion's
offset to the star's position. The camera subtracts the pointing,
so positive pointing moves the source in the negative direction.
`camera.sky_to_slicer(offset_arcsec, nm)` maps that difference to
rectified coordinates across and along the slices. The reference
moves by up to 12.32 mas from midband in the calibration below.
The projection follows it at every optical wavelength. Give the
telescope on the rectified axes.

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

## A star and a line companion

Set `NIRSPEC_CRDS_DIR` to a directory containing the eleven public
[CRDS reference files](https://jwst-crds.stsci.edu/unchecked_get/references/jwst/)
listed by `nirspec_files()`. The selection is G395H and F290LP in
`jwst_1584.pmap`, science branch from July 24, 2023. This example
requires those files and the JWST extensions of ASDF.

```python notest
import os
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from hwoutils.files import save
from hwoutils.precision import enable_x64
from instrumentarium.jwst_optics import relay, telescope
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
    instrument = NIRSpec.from_calibration(files, table_bytes=145 << 20)

camera = instrument.camera
save("g395h.hwo", camera.geometry)
pupil = np.ones((128, 128))
primary = telescope(pupil, 6.5, None, 0., np.eye(2))
optics = relay(primary, [], pupil, camera.geometry.band,
               n_ote_modes=13, n_si_modes=0, si_prefix="ifu",
               point_star_arcsec=0.)
star = PointSource([0., 0.], spectral_weights=[1e6, 8e5])
planet = PointSource([-.328, .377], spectral_weights=[0., 4e4])
images, budget = instrument.expose(
    optics, [star, planet], np.array([3440., 4630.]),
    pointing_arcsec=(.004, -.003), lines=True,
)
print({name: float(image.sum()) for name, image in images.items()}, budget)
```

![Detector cutouts around the two lines. The companion emits on NRS2 only.](_static/nirspec.png)

## Sampling and losses

For continuous spectra, use `rule = camera.rule(band)` and pass
`rule` with counts at `rule.nodes_nm`, including `rule.weights_nm`
once. This prevents beads along a continuum. In this geometry the
largest spectral gap rises from 0.125 nm at 2900 nm to 0.223 nm at
5200 nm. The discrete-line option makes no claim about a continuum.

The independent optical sampling follows relative phase on a patch
that moves with each central ray. The camera estimates the longest
effective delay and chooses the number of intervals in reciprocal
wavelength. The default `tolerance=0.001` targets one part in a
thousand of local light. Check convergence with a smaller tolerance
for different pupils, large paths or deep minima.
The separate dimensionless `midpoint_fraction` in the budget estimates
the first half-step error for a unit sinusoid at that delay.
Include sharp spectral structure in the counts.

The budget records loss through the openings, rejection at the
grating, light on the finite grating image outside the tapered
windows, and light beside the silicon. A window tapers as a squared
sine over one pixel. Neighboring windows pass their union only once.
The positive `clipped` term measures the gain from clipping negative
unit responses. Subtract it when adding the losses to recorded light.
The signed `balance` includes the diffraction tail beyond the grating
grid. Increase `grating_shape` for those wings and `box` for the recorded
wings. The default detector mesh has five samples per pixel. Set
`samples` at construction. A telescope field must retain at least
95 percent of its unit power on the finite entrance grid.

## Fitting

Fit one wheel angle with `eqx.tree_at(lambda c: c.geometry.wheel_rad, ...)`
using a new four-vector of radians. The relay's `slice_ramp_nm` stores
path increments on equal mirror intervals. Its mean path is zero.
Fit `camera.relay.slice_piston_nm` with one slice fixed. The grating
widths are `camera.geometry.grating_width_m`. Rebuild after a change
that requires finer sampling. The optics must be recomputed when
the pointing or paths move.

For fixed optics use `jax.linearize` on counts and
`jax.linear_transpose` to obtain every bin derivative. In reverse
mode form one residual after all sections have contributed to both
chips. Apply that residual to each section and sum the resulting
gradients. Keep the same optical rule and disjoint bins, with five
neighboring samples retained across each optical batch.
`table_bytes` budgets the optical tables alone. Allow additional
memory for Fourier transforms, the detector and differentiation.

## Execution time

A four-thread Mac CPU took 1,027 s after a change of pointing for
four synthetic points, 8,050 discrete bins over 2900 to 5200 nm and
two 2048 by 2048 frames, at the default optical tolerance. This is
the sum of 24 synchronized sections including any compilation on
that run. The peak resident size was 1,550 MiB. The benchmark used
analytical fields from a split square pupil at fixed rectified offsets,
with the sources displaced by (+4, -3) mas. Telescope propagation and
fitting the calibration are separate costs. For one wavelength in the
overlap, the median over four changes of pointing was 0.55 s jointly
and 0.65 s if each chip recomputed the grating.
