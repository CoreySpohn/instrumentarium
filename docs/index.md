# instrumentarium

NIRCam and Roman Coronagraph optical-path models built on
{mod}`physicaloptix`. The package holds the instrument-specific optical
prescriptions that physicaloptix, the propagation engine, does not: it owns the
NIRCam and Roman constants, and physicaloptix owns the generic optics they
share.

| Model | Entry points | Reference |
|-------|--------------|-----------|
| JWST NIRCam imaging and round-mask coronagraphy | {func}`~instrumentarium.nircam_optics.nircam_optics` | STPSF |
| Roman Coronagraph compact train | {class}`~instrumentarium.RomanCompact` | Roman preflight PROPER, compact prescription |
| Roman Coronagraph full train | {class}`~instrumentarium.RomanFull`, {func}`~instrumentarium.compile_train` | Roman preflight PROPER |

## A running example

The example builds a NIRCam optic and a Roman compact model from small
synthetic arrays; a real run reads the prescription bundle with
`NIRCamInputs.from_bundle` and the Roman arrays from the public prescription.
Both models propagate natively. The last lines wrap a complete entrance-to-Lyot
path with {meth}`physicaloptix.PathCoronagraph.from_path` and install it in an
optixstuff `Observatory`: with no declared pupil identifier the pupil match is
reported as unverified.

```python
import jax

jax.config.update("jax_enable_x64", True)  # the NIRCam optic reads in float64

import jax.numpy as jnp
import numpy as np
from instrumentarium import NIRCamInputs, RomanCompact
from instrumentarium.nircam_optics import nircam_optics
from optixstuff import IdealDetector, Instrument, Observatory, SimplePupil, Telescope
from optixstuff.grids import PixelGrid
from optixstuff.spectral import Band
from physicaloptix import PathCoronagraph
from physicaloptix.core import Field, PlaneKind
from physicaloptix.elements import BandLimitedRoundMask, SampledOptic
from physicaloptix.path import OpticalPath, Stage

# A NIRCam optic from synthetic arrays (the real prescription is a bundle).
npup = 32
x = (np.arange(npup) - (npup - 1) / 2) / npup
radius = np.hypot(*np.meshgrid(x, x))
inputs = NIRCamInputs(
    pupil_amplitude=jnp.asarray(radius <= 0.5, dtype=float),
    pupil_diameter_m=6.5,
    focal_mask=BandLimitedRoundMask(sigma_per_arcsec=11.7),
    lyot_amplitude=jnp.asarray(radius <= 0.42, dtype=float),
)
square_pixels = ((0.0624, 0.0), (0.0, 0.0624))  # arcsec per (column, row)
optic = nircam_optics(
    inputs,
    Band(3000.0, 3600.0),
    square_pixels,
    si_tilt_reference_nm=None,  # no instrument path, so no wedge to take out
    mask_oversample=2,
)
# A source at (0.3, 0) arcsec, at two wavelengths, per arcsec^2.
grid = PixelGrid.regular((18, 18), 0.0312, "arcsec")
nodes = jnp.array([3000.0, 3600.0])
print(optic.columns(jnp.array([0.3, 0.0]), None, nodes, grid).data.shape)

# A Roman compact model from synthetic arrays; propagate returns every stage.
n = 64
idx = np.arange(n) - n // 2
disk = (np.hypot(*np.meshgrid(idx, idx)) <= 16).astype(float)
roman = RomanCompact(
    pupil=disk,
    lyot=np.ones((n, n)),
    pupil_mask=None,
    fpm=None,
    kind="spc",
    n_small=n,
    n_big=n,
    pupil_diam_pix=32.0,
    fpm_sampling_lod=0.1,
    fpm_lam0_nm=825.0,
    lam0_nm=825.0,
)
stages = roman.propagate(825.0, 0.0, 0.0, output_dim=33)
print(sorted(stages))

pupil = SimplePupil(circumscribed_diameter_m=6.0, collecting_area_m2=np.pi * 9.0)
grid = PixelGrid.pupil(16)
stop = SampledOptic(jnp.ones(grid.shape), grid, PlaneKind.PUPIL)
field = Field(jnp.ones(grid.shape, dtype=complex), grid, PlaneKind.PUPIL)
coronagraph = PathCoronagraph.from_path(
    OpticalPath((Stage("stop", stop),)),
    field,
    pupil=pupil,
    reference_wavelength_nm=600.0,
    max_separation_lod=2.5,
    pixel_scale_lod=0.25,
)
observatory = Observatory(
    Telescope(pupil),
    (
        Instrument(
            "imager",
            coronagraph=coronagraph,
            detector=IdealDetector(pixel_scale_arcsec=0.01, shape=(8, 8)),
        ),
    ),
)
print(observatory.select("imager").pupil_match)
```

`PathCoronagraph.from_path` needs a core path that ends in the Lyot pupil plane, and
the NIRCam and Roman models are not of that kind. A camera of optixstuff reads the
NIRCam optic directly, as described on the [instruments](instruments.md) page.

```{toctree}
:maxdepth: 1
:hidden:

instruments
real_visit
validation
```
