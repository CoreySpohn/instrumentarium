# From the files of a visit to a law

The whole way for a long-wavelength coronagraph visit. The inputs are public files: the
prescription bundle, the rate images of the visit (`calints`), the wavefront file of
MAST for its date, three throughput tables, and two data files of STPSF (the target phase
map of the sensing point and `field_dep_table_nircam.fits`).

```python notest
import equinox as eqx
import jax.numpy as jnp
import numpy as np
from astropy.io import fits
from coronagraphoto import visit
from coronagraphoto.observatory import Instrument, Observatory, Telescope
from optixstuff.light import BandRule
from physicaloptix import ModeBasis
from physicaloptix.path import reference_node_fractions

import instrumentarium as nircam
from instrumentarium.nircam_frames import (
    nircam_detector,
    nircam_filter_pose,
    nircam_pixel_basis,
    open_nircam_file,
    read_nircam_frame,
)
from instrumentarium.nircam_observation import nircam_zero_point
from instrumentarium.nircam_optics import nircam_optics

calibration, subarray = nircam.NRCALONG_F444W_MASK335R_HEADER, nircam.SUB320A335R
files = [open_nircam_file(path) for path in paths]  # (planes, header) per file
header = files[0][1]

# The optic: prescription, wavefront of the date, response.
inputs = nircam.NIRCamInputs.from_bundle(bundle)
side = inputs.pupil_amplitude.shape[0]
wavefront = nircam.read_wss_wavefront(
    fits.open(wss_path),
    camera_at_sensing=fits.open(target_phase_path),
    field_table=fits.open(field_table_path),
    v2v3_arcsec=(107.370063, -405.069029),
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
    response=response,
    si_tilt_reference_nm=None,  # or the wavelength of the wedge of the bundle
)
# Unknowns of the pupil amplitude, without unit, on the grid of the entrance pupil.
optic = eqx.tree_at(
    lambda o: o.amplitude_modes,
    optic,
    ModeBasis(B=maps, coeffs=jnp.zeros(len(maps)), names=names, kind="amplitude"),
    is_leaf=lambda x: x is None,
)
rule = BandRule.from_band(band, order=3)
passed = reference_node_fractions(
    optic.path,
    optic.entrance,
    rule.nodes_nm[:1],
    through="si_support",
    without=("focal_mask",),
)
gain = nircam_zero_point(calibration, detector, response, fraction_passed=passed[0])
observatory = Observatory(
    Telescope(25.4),
    {"array": detector},
    {
        "F444W": Instrument(
            optic, "array", rule, gain, pose=nircam_filter_pose("F444W", subarray)
        )
    },
)

# The read noise, from dark differences of the same files, then the frames.
noise, report = nircam.estimate_read_offsets(
    [planes | {"bunit": h["BUNIT"], "photmjsr": h["PHOTMJSR"]} for planes, h in files],
    gain_e_per_dn=calibration.gain_e_per_dn,
    subarray=subarray,
    read_pattern=header["READPATT"],
    n_groups=header["NGROUPS"],
    exclude=source_mask,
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

- `flat`, `origin_yx`: the flat field reference file of the header and where the window of
  80 pixels lies in the subarray.
- `source_mask`: pixels with a source, left out of the read noise.
- `maps`, `names`: the amplitude modes, for example the `B` of
  `physicaloptix.zernike_basis` of the entrance grid.
- The scene `sky`, and the widths `amplitude_sd` and `stop_sd_m` with the other
  unknowns: pointing, pose, wavefront modes and the flux of the star. Modes of single
  segments are named modes like any other, with maps of the caller.
- Start values of the stop, if it is known not to sit where the prescription has it, go in
  with `eqx.tree_at` on `optic.path.stage("lyot_stop").placement`.

Two things the law does not have. The image does not grow with wavelength by more than
diffraction, and the loop that holds the noise at the charge of the last accepted step
is the fit's (`noise_charge` of `visit.law`).
