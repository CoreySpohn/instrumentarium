# From the files of a visit to a law

The whole way for a long-wavelength coronagraph visit. The inputs are public files: the
prescription bundle, the rate images of the visit (`calints`), the wavefront file of
MAST for its date, three throughput tables, and two data files of STPSF (the target phase
map of the sensing point and `field_dep_table_nircam.fits`).

## Check the files before building the exposure

`NIRCamInputs.from_bundle` checks the sampled mask in tiles with the
original angular origin. The file digest and maximum absolute amplitude
error cover the whole grid. The rate scale applies to each (row, column)
before multiplying by live time. The step includes the gap between groups.

```python
import instrumentarium as nircam

def inspect_inputs(bundle, header, detector, calibration, subarray):
    inputs = nircam.NIRCamInputs.from_bundle(bundle, header=header)
    check = inputs.provenance["focal_mask_check"]
    scale = nircam.nircam_electron_rate_scale(header, detector, calibration)
    frames, step, group_s, frame_s = nircam.nircam_timing(header, detector, subarray)
    return check, scale, frames, step, group_s, frame_s
```

Use `read_wss_wavefront` for a dated telescope map. To separate the sensing
camera contribution, supply the same open files to `wss_components`.
Here each segment extends independently. Both returned paths are positive
for a delay and in nm. A custom continuation takes and returns the measured
grid in microns and treats original zeros as gaps.

```python
def paths_at(wss, camera, table, v2v3_arcsec, side, pixel_m):
    parts = nircam.wss_components(
        wss, camera_at_sensing=camera, field_table=table,
        v2v3_arcsec=v2v3_arcsec, n_pupil=side, pixel_m=pixel_m, continuation=None,
    )
    return parts.opd_nm, parts.with_camera_nm, parts.support
```

## Build the visit

```python notest
import jax

jax.config.update("jax_enable_x64", True)

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from astropy.io import fits
from coronagraphoto import visit
from coronagraphoto.observatory import Instrument, Observatory, Telescope
from optixstuff.light import BandRule
from physicaloptix import ModeBasis

import instrumentarium as nircam
from instrumentarium.nircam_frames import (
    nircam_detector,
    nircam_filter_pose,
    nircam_pixel_basis,
    nircam_zero_point,
    open_nircam_file,
    read_nircam_frame,
)
from instrumentarium.nircam_optics import nircam_optics

calibration, subarray = nircam.NRCALONG_F444W_MASK335R_HEADER, nircam.SUB320A335R
files = [open_nircam_file(path) for path in paths]  # (planes, header) per file
header = files[0][1]

# The optic: prescription, wavefront of the date, response.
inputs = nircam.NIRCamInputs.from_bundle(bundle, header=header)
side = inputs.pupil_amplitude.shape[0]
wavefront = nircam.read_wss_wavefront(
    fits.open(wss_path),
    camera_at_sensing=fits.open(target_phase_path),
    field_table=fits.open(field_table_path),
    v2v3_arcsec=(107.370063, -405.069029),  # V2Ref, V3Ref of NRCA5_MASK335R, SIAF
    n_pupil=side,
    pixel_m=inputs.pupil_diameter_m / side,
)
inputs = eqx.tree_at(
    lambda i: i.ote_opd_nm,
    inputs,
    jnp.asarray(wavefront.opd_nm),
    is_leaf=lambda x: x is None,
)
response, sources = nircam.nircam_response(tables, band, [band.low_nm, band.high_nm])
detector = nircam_detector(
    calibration,
    subarray,
    flat=flat,
    crpix=(header["CRPIX1"], header["CRPIX2"]),
    basis_arcsec=nircam_pixel_basis(header),
    origin_yx=origin_yx,
    shape=(80, 80),
    oversample=2,
    max_diffusion_sigma_um=1.5 * calibration.diffusion_sigma_um,
)
optic = nircam_optics(
    inputs,
    band,
    detector.grid.basis,
    si_map=si_map,  # or None if the bundle's WAVELEN lies in the band
    response=response,
    si_tilt_reference_nm=None,  # for maps without the tilt; 3350.0 for maps of STPSF
)
# Unknowns of the pupil amplitude, without unit, on the grid of the entrance pupil.
optic = eqx.tree_at(
    lambda o: o.amplitude_modes,
    optic,
    ModeBasis(B=maps, coeffs=jnp.zeros(len(maps)), names=names, kind="amplitude"),
    is_leaf=lambda x: x is None,
)
rule = BandRule.from_band(band, order=3)
# The standard star saw the same mirror, and the stop where it is drawn.
drawn = optic.path.stage("lyot_stop").placement
gain = nircam_zero_point(calibration, detector, response, stop_at_calibration=drawn)
observatory = Observatory(
    Telescope(25.4),  # collecting area of JWST, in m^2
    {"array": detector},
    {
        "F444W": Instrument(
            optic, "array", rule, gain, pose=nircam_filter_pose("F444W", subarray)
        )
    },
)

# The read noise, from dark differences of the same files, then the frames.
units = {"bunit": "BUNIT", "photmjsr": "PHOTMJSR", "s_flat": "S_FLAT"}
noise, report = nircam.estimate_read_offsets(
    [planes | {name: h[key] for name, key in units.items()} for planes, h in files],
    gain_e_per_dn=calibration.gain_e_per_dn,
    subarray=subarray,
    read_pattern=header["READPATT"],
    n_groups=header["NGROUPS"],
    exclude=source_mask,
    flat=flat,
    sky_e_per_s=sky_e_per_s,
    kernel=calibration.coupling_kernel(),
)
pairs = [
    read_nircam_frame(
        planes,
        h,
        detector,
        calibration,
        subarray,
        identity=f"file {k}",
        target="star",
        instrument="F444W",
        noise_calibration=noise,
        pointing_offset_mas=nircam.nircam_dither_offset(h),
    )
    for k, (planes, h) in enumerate(files)
]
exposures, frames = zip(*pairs)

# What is known to some width only.
shared = [
    visit.Shared(
        "amplitude",
        lambda sky, o: o.instruments["F444W"].optics.amplitude_modes.coeffs,
        sd=amplitude_sd,
    ),
    visit.Shared(
        "stop",
        lambda sky, o: (
            o.instruments["F444W"].optics.path.stage("lyot_stop").placement.shift_m
        ),
        sd=stop_sd_m,
    ),
]
state = visit.settled(sky, observatory, shared)
scored, _ = visit.law(sky, observatory, exposures, state).given(frames)
```

What the caller still has to say, because no public file says it:

- `paths`, `bundle`, `wss_path`, `target_phase_path`, `field_table_path`: the paths of
  the files named at the top.
- `tables`, `band`: the three throughput tables, as a mapping from a name to
  (wavelengths in nm, throughput), as `nircam_response` takes them, and the edges of the
  filter as an `optixstuff.spectral.Band`.
- `flat`, `origin_yx`: the flat field reference file of the header and where the window of
  80 pixels lies in the subarray.
- `si_map`: the path of the instrument at wavelengths that span the band, as
  `(wavelengths_nm, maps_nm)`. It can be None when the `WAVELEN` of the bundle's
  instrument path lies in the band. Otherwise `nircam_optics` refuses the bundle.
- `source_mask`: pixels with a source, left out of the read noise.
- `sky_e_per_s`: the light that the scene `sky` has in an empty pixel, zodiacal light and
  thermal background together. The read noise is what the variance of the frames leaves
  after the photon noise of this light, so the two have to say the same. The frames
  cannot say it, because the electronic offset of each integration hides it.
- `maps`, `names`: the amplitude modes, for example the `B` of
  `physicaloptix.zernike_basis` of the entrance grid.
- The scene `sky`, and the widths `amplitude_sd` and `stop_sd_m` with the other
  unknowns: pointing, pose, wavefront modes and the flux of the star. Modes of single
  segments are named modes like any other, with maps of the caller.
- Widths of the wavefront modes, in nm. The package has priors for them: `AlignmentTerm`
  for the error of the wavefront map on the telescope modes (Noll 4 to 11, 5 nm rms each
  by default), `build_si_mode_prior` for the instrument path (from STPSF's
  `si_zernikes_coron_wfe.fits`), and `LagModelRecord` for the drift of the telescope from
  the nearest map. Their mean is the map of the date, `WssWavefrontPrior`.
- Start values of the stop, if it is known not to sit where the prescription has it, go in
  with `eqx.tree_at` on `optic.path.stage("lyot_stop").placement`.

Two things the law does not have. The image does not grow with wavelength by more than
diffraction, and the loop that holds the noise at the charge of the last accepted step
is the fit's. Pass the charge images by exposure identity as `noise_charge` to `visit.law`.
