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
