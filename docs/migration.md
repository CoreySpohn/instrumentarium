# Migration notes

The latest release changes the NIRCam band API in two breaking ways and changes
what `NIRCamBand` accepts and how it words its refusals.

## nircam_band_image is removed

`instrumentarium.nircam_band_image` is no longer exported. Building a band image
and building a band path were two routes to the same result, so only the path
route remains. Build the `PolychromaticPath` and the source with
`build_nircam_band`, then read the image from the path.

What to change:

- Replace `nircam_band_image(config, inputs, band)` with
  `build_nircam_band(config, inputs, band)` followed by `model.image(source)`.
- The result is the same photon-weighted, cell-integrated fraction of
  entrance-pupil energy on the same angular output grid.

```python notest
from instrumentarium import build_nircam_band

# The call needs a prescription bundle and a built configuration.
# Previous release: image = nircam_band_image(config, inputs, band)
# Now:
model, source = build_nircam_band(config, inputs, band)
image = model.image(source)
```

## NIRCamBand.quadrature is removed

`NIRCamBand.quadrature` is gone. The band's weights are relative and
dimensionless, not the integration weights in nm that an
`optixstuff.spectral.Quadrature` carries, so the property built a rule whose
weights meant something different from its type. The band owns its node table
and reads it directly.

What to change:

- Read `band.wavelengths_nm` and `band.weights`, which are plain tuples of
  Python floats.
- Do not pass the band's weights to code that expects integration weights in nm.
  Normalize them yourself when you need relative weights.

## What a band accepts and how it refuses

`NIRCamBand` checks its node table itself at construction, before any path is built.
It raises `ValueError` in each of these cases:

- no wavelength node, or a weight count that differs from the node count;
- a wavelength or a weight that is not finite, at any position;
- a wavelength that is not positive, or a weight that is negative;
- a weight sum that is not positive.

Each message begins `NIRCamBand`, names the field, and gives the index and value
of the first offending entry, for example
`NIRCamBand wavelengths_nm must be positive; wavelengths_nm[0] is 0.0`. Code that
matched the earlier wording, such as `0 < lo` or `nonnegative`, needs the new
text. The entries are checked as Python floats, so a finite value outside the
float32 range, such as a weight of `1e-50`, is accepted.

## NIRCamConfig stages default to use-if-present

`NIRCamConfig.ote_opd`, `focal_mask`, `lyot_stop` and `si_wfe` now default to
`"auto"`, which applies a stage when the `NIRCamInputs` carry its array and skips
it when they do not. They defaulted to `False` before, so a full prescription
bundle built only the pupil, the inversion and the focal plane unless the four
flags were set. `True` still applies the stage and raises when the array is
missing. `False` still skips the stage even when the array is present, which is
the setting for an ablation. Any other value, including `None`, is refused when the
config is built, the same way `mask_transform` refuses an unknown string.

What to change:

- Code that relied on the `False` default and passes inputs that carry a stage
  now gets that stage. Pass `False` for each stage to keep the old result.
- Code that set `True` for every stage the bundle holds can drop the flags.
- The choice is made on the host when the path is built, so the flags stay
  static and nothing changes under `jit`.

```python notest
from instrumentarium import NIRCamConfig

# Previous release: all four stages off unless set, whatever `inputs` held.
config = NIRCamConfig(wavelength_nm=3000.0, pixel_scale_arcsec=0.0624)
# Now: every stage that `inputs` carries is applied. To keep the old behavior:
config = NIRCamConfig(
    wavelength_nm=3000.0,
    pixel_scale_arcsec=0.0624,
    ote_opd=False,
    focal_mask=False,
    lyot_stop=False,
    si_wfe=False,
)
```
