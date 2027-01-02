# instrumentarium

NIRCam, NIRISS and Roman Coronagraph optical-path models built on
{mod}`physicaloptix`. The package holds the instrument-specific optical
prescriptions that physicaloptix, the propagation engine, does not: it owns the
constants of each instrument, and physicaloptix owns the generic optics they
share.

| Model | Entry points | Reference |
|-------|--------------|-----------|
| JWST NIRCam imaging and round-mask coronagraphy | {func}`~instrumentarium.nircam_optics.nircam_optics` | STPSF |
| JWST NIRSpec IFU, G235H and G395H | {class}`~instrumentarium.nirspec.NIRSpec` | CRDS |
| JWST NIRISS imaging and aperture masking | {func}`~instrumentarium.niriss_optics.niriss_optics` | STPSF |
| Roman Coronagraph compact train | {class}`~instrumentarium.RomanCompact` | Roman preflight PROPER, compact prescription |
| Roman Coronagraph full train | {class}`~instrumentarium.RomanFull`, {func}`~instrumentarium.compile_train` | Roman preflight PROPER |

## A running example

The example builds a NIRCam optic and a Roman compact model from small
synthetic arrays; a real run reads the prescription bundle with
`NIRCamInputs.from_bundle` and the Roman arrays from the public prescription.
Both models propagate natively.

```python
import jax

jax.config.update("jax_enable_x64", True)  # the NIRCam optic reads in float64

import jax.numpy as jnp
import numpy as np
from instrumentarium import NIRCamInputs, RomanCompact
from instrumentarium.nircam_optics import nircam_optics
from optixstuff.grids import PixelGrid
from optixstuff.spectral import Band
from physicaloptix.elements import BandLimitedRoundMask

# A NIRCam optic from synthetic arrays (the real prescription is a bundle).
npup = 32
x = (np.arange(npup) - (npup - 1) / 2) / npup
radius = np.hypot(*np.meshgrid(x, x))
inputs = NIRCamInputs(
    pupil_amplitude=jnp.asarray(radius <= 0.5, dtype=float),
    pupil_diameter_m=6.5,
    v3_idl_y_angle_deg=0.0,  # aligned axes for this synthetic pupil
    # A synthetic mask. A real one takes its sigma from the analytic record of a bundle.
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
```

An `Instrument` of `coronagraphoto.observatory` takes the NIRCam optic as it is, with a
band rule and a gain, as on the [instruments](instruments.md) page.

```{toctree}
:maxdepth: 1
:hidden:

instruments
niriss
nirspec
layout
real_visit
validation
```
