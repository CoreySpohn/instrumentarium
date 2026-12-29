# Two lines through the NIRSpec image slicer

A star and a companion illuminate the same facet. The companion emits
only at 4630 nm. A detector pixel receives the squared modulus of the
sum of all thirty strip fields from one source at one wavelength.
Independent sources and different wavelengths add in power.

Use versions of `physicaloptix` and `coronachrome` that provide
`SlicerRelay` and `slicer_image`. This example requires `stdatamodels`
with its JWST ASDF extensions.
Set `NIRSPEC_CRDS_DIR` to the directory containing the public
[CRDS files](https://jwst-crds.stsci.edu/unchecked_get/references/jwst/)
named by `nirspec_files("G395H")`. The files supply the F290LP geometry
for context 1584. The square 6.5 m pupil, projected 16.6 by 7.9 m stops,
geometric slits and equal delays are assumptions.

```python notest
import os
from contextlib import ExitStack
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from hwoutils.precision import enable_x64
from instrumentarium.nirspec import NIRSpec, nirspec_files
from stdatamodels.jwst import datamodels

enable_x64()
root = Path(os.environ["NIRSPEC_CRDS_DIR"])
with ExitStack() as stack:
    files = {
        name: stack.enter_context(datamodels.open(str(root / name)))
        for name in nirspec_files("G395H").values()
    }
    camera = NIRSpec.from_calibration(files, "G395H")

center = camera.train.slicer.facets.centers_arcsec[0]
places = center + jnp.array([[0., 0.], [0., .55]])
lines_nm = np.array([3440., 4630.])
counts_e = jnp.array([[1e6, 0.], [8e5, 4e4]])
images, lost = camera.expose(places, lines_nm, counts_e, nodes_nm=lines_nm)
print({name: float(image.sum()) for name, image in images.items()}, lost)
```

![Two slices of the detector images. The companion is visible only on NRS2.](_static/nirspec.png)

The panels show the same facet in science coordinates. Each full image has
2048 rows and 2048 columns. The input counts already include area, throughput,
exposure and bin width. For an unresolved line use its entire count once.
In a continuum pass the actual fine-bin centers and counts. The independent
`nodes_nm` describe only the optics. Use at least six increasing nodes around
a spectral interval. A starting grid for the square pupil is 305 nodes
uniform in reciprocal wavelength per detector, spanning 2900 to 4120 nm
for NRS1 and 4060 to 5200 nm for NRS2. Select one chip with
`detectors=("NRS1",)` at construction. Check convergence by doubling the
node density, especially with large relative delays. When computing a
joint loss budget, pass all bins to both chips in one call so a photon
in the overlap enters the budget only once.

For a fit, hold the wavelength grids fixed. Use `jax.linearize` on the
counts to reuse the optical response, then `jax.linear_transpose` on that
linear map to project a detector residual back onto every bin. Work in
sections with overlapping six-node stencils and disjoint bins to bound
memory. Rebuild the response whenever the pointing or optics change.

Coordinates are rectified angles across and along the facets. Add samples
of an extended source as extra positions with independent spectra.
Use `field_at` for a calibrated complex wavefront, and a `glow_e` map
per detector for a measured background. A uniform sky needs spatial
integration through the optics. A flat detector offset alone represents
only a uniform background on the detector.

The loss budget separates the entrance and relay apertures, light beyond
the selected detector windows after the slits, and masked pixels. The middle
term includes the grating, the gap and numerical error. Increase `box` from
51 rows by 29 columns to carry more of the wings. The outer half pixel
tapers as a squared sine. Overlapping patches pass their union once.
The simulation never scales the result back up to replace missing light.
