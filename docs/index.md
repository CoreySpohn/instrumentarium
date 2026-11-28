# instrumentarium

NIRCam and Roman Coronagraph optical-path models built on
{mod}`physicaloptix`. The package holds the instrument-specific optical
prescriptions that physicaloptix, the propagation engine, does not: it owns the
NIRCam and Roman constants, and physicaloptix owns the generic optics they
share.

| Model | Entry points | Reference |
|-------|--------------|-----------|
| JWST NIRCam imaging and round-mask coronagraphy | {func}`~instrumentarium.build_nircam`, {func}`~instrumentarium.build_nircam_band`, {func}`~instrumentarium.nircam_band_image` | STPSF |
| Roman Coronagraph compact train | {class}`~instrumentarium.RomanCompact` | Roman preflight PROPER, compact prescription |
| Roman Coronagraph full train | {class}`~instrumentarium.RomanFull`, {func}`~instrumentarium.compile_train` | Roman preflight PROPER |

## A running example

The example builds a NIRCam band path and a Roman compact model from small
synthetic arrays; a real run reads the prescription bundle with
`NIRCamInputs.from_bundle` and the Roman arrays from the public prescription.
Both models propagate natively. The last lines wrap a complete entrance-to-Lyot
path with {meth}`physicaloptix.PathCoronagraph.from_path` and install it in an
optixstuff `Observatory`: with no declared pupil identifier the pupil match is
reported as unverified.

```python
import jax.numpy as jnp
import numpy as np
from instrumentarium import (
    NIRCamBand,
    NIRCamConfig,
    NIRCamInputs,
    RomanCompact,
    build_nircam_band,
)
from optixstuff import IdealDetector, Instrument, Observatory, SimplePupil, Telescope
from optixstuff.grids import PixelGrid
from physicaloptix import PathCoronagraph
from physicaloptix.core import Field, PlaneKind
from physicaloptix.elements import BandLimitedRoundMask, SampledOptic
from physicaloptix.path import OpticalPath, Stage

# A NIRCam band path from synthetic arrays (the real prescription is a bundle).
npup = 32
x = (np.arange(npup) - (npup - 1) / 2) / npup
radius = np.hypot(*np.meshgrid(x, x))
inputs = NIRCamInputs(
    pupil_amplitude=jnp.asarray(radius <= 0.5, dtype=float),
    pupil_diameter_m=6.5,
    focal_mask=BandLimitedRoundMask(sigma_per_arcsec=11.7),
    lyot_amplitude=jnp.asarray(radius <= 0.42, dtype=float),
)
config = NIRCamConfig(
    wavelength_nm=3000.0,
    pixel_scale_arcsec=0.0624,
    detector_npix=9,
    oversample=2,
    focal_mask=True,
    lyot_stop=True,
    mask_oversample=2,
)
band = NIRCamBand(wavelengths_nm=(3000.0, 3600.0), weights=(1.0, 1.0))
path, source = build_nircam_band(config, inputs, band)
image = path.image((source,))
print(image.data.shape)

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

The delivered instruments do not themselves satisfy `PathCoronagraph.from_path`:
that wrapper needs a core path that ends in the Lyot pupil plane, and
`build_nircam_band` returns a `PolychromaticPath` and a `PointSource`. Adapters
that wrap NIRCam and Roman paths as coronagraphs, with their optical boundary,
normalization and wavelength contracts, are a later addition.

```{toctree}
:maxdepth: 1
:hidden:

instruments
validation
```
