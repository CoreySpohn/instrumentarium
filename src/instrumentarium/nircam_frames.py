"""NIRCam frames of the JWST pipeline: electrons, the detector and the noise.

A slope image of the pipeline (``rateints`` or ``calints``) becomes what a fit compares:
an ``Exposure`` that says how it was read, and a ``Frame`` in electrons. The page
*Instrument models* of the documentation has the chain of units, the law of the noise
and the sources of both.
"""

import dataclasses
from collections.abc import Iterable, Mapping
from itertools import combinations_with_replacement
from typing import Any

import jax.numpy as jnp
import numpy as np
from chargedup import CoaddedReadout
from chargedup.integration import IntegratingDetector
from coronagraphoto.exposure import Exposure, Frame
from coronagraphoto.observatory import ZeroPoint
from hwoutils.constants import rad2arcsec
from hwoutils.conversions import mjy_per_sr_to_jy
from hwoutils.leaves import as_float_leaf
from hwoutils.status import GROUPS_LEFT_OUT, REJECTED, SUSPECT
from jaxtyping import ArrayLike
from optixstuff import FramePlan, Placement, Pointing
from optixstuff.light import Pose
from optixstuff.spectral import Transmission
from packaging.version import Version

from instrumentarium.h2rg import PIXEL_PITCH_UM, h2rg_detector
from instrumentarium.jwst_files import _NO_SHEAR, _sides, _sky_matrix
from instrumentarium.jwst_files import open_slope_file as open_nircam_file
from instrumentarium.jwst_files import pixel_basis as nircam_pixel_basis
from instrumentarium.jwst_files import roll_deg as _roll_deg
from instrumentarium.jwst_slopes import SlopeNoise, _slope_factors
from instrumentarium.nircam_flags import NIRCAM_FLAGS, NIRCAM_UNKNOWN_FLAGS
from instrumentarium.nircam_readout import (
    NIRCAM_FILTER_SHIFTS_PX,
    NIRCAM_READ_PATTERNS,
    PART_COLUMNS,
    NIRCamSubarray,
    ReadNoiseCalibration,
    _dn_scale,
    _relative_flat,
)

__all__ = [
    "NRCALONG_F444W_MASK335R_HEADER",
    "NIRCamHeader",
    "SlopeNoise",
    "nircam_detector",
    "nircam_electron_rate_scale",
    "nircam_filter_pose",
    "nircam_pixel_basis",
    "nircam_timing",
    "nircam_zero_point",
    "open_nircam_file",
    "read_nircam_frame",
]

# STPSF 2.2.0 long-wavelength charge-diffusion width and plate scale, in arcseconds
# (stpsf/constants.py, INSTRUMENT_DETECTOR_CHARGE_DIFFUSION_DEFAULT_PARAMETERS).
STPSF_DIFFUSION_ARCSEC_LW = 0.018
PLATE_SCALE_ARCSEC_LW = 0.063

_LOSES_GROUPS = ("SATURATED", "JUMP_DET", "AD_FLOOR", "CHARGELOSS")

# A ramp in more pieces than this is matched to the nearest one with fewer.
_MAX_PIECES = 3
_READ_NOISE_SPREAD = 0.2  # tol: statistical, relative spread of read variance by pixel
_SAME = 1e-3  # tol: algorithm, relative, two variances of one pixel in 32 bits
# A file and the published geometry may differ by an update of the geometry, which has
# been up to 0.3 pixels, and a count from zero is off by a whole one.
_MASK_AGREES_PX = 0.35  # tol: geometry, pixels, under the half pixel to be caught
_ONE_ARRAY_PX = 0.01  # tol: algorithm, pixels, files of one array and one aperture
# A square pixel of the mean area is off by 4e-3 to 9e-3 in a side.
_SIDE_AGREES = 1e-3  # tol: geometry, relative, a side of a pixel
_SHEAR_AGREES = 5e-4  # tol: geometry, cosine of the angle between the pixel axes
_ROLL_AGREES_DEG = 0.5  # tol: geometry, degrees, 0.7 pixel at 5 arcsec from the mask


@dataclasses.dataclass(frozen=True)
class NIRCamHeader:
    """The calibration values of one exposure, with their sources.

    PHOTMJSR and PIXAR_SR are keywords of the exposure header. The gain and the
    inter-pixel coupling come from CRDS reference files, and the charge-diffusion width
    from STPSF. ``provenance`` names each source.

    Attributes:
        photmjsr: Header ``PHOTMJSR``, MJy per steradian per data number per second.
        pixar_sr: Header ``PIXAR_SR``, the nominal pixel solid angle in steradians.
        gain_e_per_dn: Detector gain in electrons per data number.
        ipc_alpha: Nearest-neighbour inter-pixel coupling fraction (CRDS ``ALPHA``).
        ipc_beta: Diagonal-neighbour coupling fraction (CRDS ``BETA``).
        diffusion_sigma_um: Charge-diffusion width in micrometres.
        pixel_pitch_um: Physical pixel pitch in micrometres.
        read_noise_couples: Whether the read noise passes the coupling of the pixels as
            their charge does, so that neighbors share a part of it.
        bunit: Unit of the data, ``"MJy/sr"`` for a calibrated image. Not used: the
            unit is BUNIT of the file.
        provenance: ``(key, source)`` pairs naming where each value came from.
    """

    photmjsr: float
    pixar_sr: float
    gain_e_per_dn: float
    ipc_alpha: float
    ipc_beta: float
    diffusion_sigma_um: float
    pixel_pitch_um: float = PIXEL_PITCH_UM
    read_noise_couples: bool = False
    bunit: str = "MJy/sr"
    provenance: tuple = ()

    def coupling_kernel(self):
        """The forward 3 by 3 coupling kernel, summing to one.

        Returns:
            Host array: ``alpha`` on the four edge neighbours, ``beta`` on the four
            corner neighbours, the rest on the centre tap.
        """
        a, b = self.ipc_alpha, self.ipc_beta
        return np.array([[b, a, b], [a, 1.0 - 4.0 * a - 4.0 * b, a], [b, a, b]])


# Public header and reference-file values of filter F444W on detector NRCALONG, for the
# subarray SUB320A335R behind the mask 335R and its Lyot stop. The reference files are
# named by their CRDS id. PHOTMJSR was measured through that stop. The clear pupil has
# another value, and with this one an optic without a stop makes a source too faint.
NRCALONG_F444W_MASK335R_HEADER = NIRCamHeader(
    photmjsr=2.486000061,
    pixar_sr=9.20944023299612e-14,
    gain_e_per_dn=1.82,
    ipc_alpha=0.0062037,
    ipc_beta=0.0003619,
    diffusion_sigma_um=STPSF_DIFFUSION_ARCSEC_LW
    / PLATE_SCALE_ARCSEC_LW
    * PIXEL_PITCH_UM,
    read_noise_couples=True,
    provenance=(
        ("photmjsr", "jwst_nircam_photom_0168"),
        ("pixar_sr", "exposure header PIXAR_SR"),
        ("gain_e_per_dn", "jwst_nircam_gain_0097"),
        ("ipc_alpha", "jwst_nircam_ipc_0028 ALPHA"),
        ("ipc_beta", "jwst_nircam_ipc_0028 BETA"),
        (
            "diffusion_sigma_um",
            "STPSF 2.2.0 long-wavelength default, 0.018 arcsec over the 0.063 arcsec "
            "plate scale times the pitch; a placeholder STPSF fitted to preliminary "
            "empirical PSFs, a heuristic prior and not a measured sensor constant",
        ),
        ("pixel_pitch_um", "NIRCam H2RG sensor chip assembly pitch"),
        (
            "read_noise_couples",
            "differences of integrations of HIP 68245 and P330-E (programmes 1386 and "
            "1538): a pixel and the next one in its column share 0.6 +- 0.1 electron^2 "
            "more than those further on, where the light alone would give 0.3 and 0.1, "
            "and all the noise 0.8 and 0.7",
        ),
    ),
)


def nircam_detector(
    calibration: NIRCamHeader,
    subarray: NIRCamSubarray,
    *,
    flat: ArrayLike | None = None,
    crpix: tuple[float, float] | None = None,
    basis_arcsec: tuple[tuple[float, float], tuple[float, float]] | None = None,
    origin_yx: tuple[int, int] = (0, 0),
    shape: tuple[int, int] | None = None,
    oversample: int = 1,
    max_diffusion_sigma_um: float | None = None,
    full_well_e: ArrayLike | None = None,
) -> IntegratingDetector:
    """Build the detector whose reading is the mean of a frame.

    It holds what the array has whatever is observed. Read noise and lost groups differ
    between frames, so the exposure has the noise, and ``variance`` of this detector is
    photon noise alone. The dark current is zero, because the pipeline subtracted it.

    The optical axis, with the mask and a star on it, is where ``crpix`` says, not in
    the middle of the array. The pixels have the two sides and the angle of
    ``basis_arcsec``. The optic of this detector is built with ``detector.grid.basis``.
    One detector serves every filter: how a filter moves the image is the pose of its
    instrument, ``nircam_filter_pose``.

    Args:
        calibration: Mean pixel area of the calibration (PIXAR_SR), gain, coupling and
            diffusion. The area turns MJy/sr into flux; the area of a pixel on the
            sky is that of ``basis_arcsec``.
        subarray: Size of the array, the time of one frame and the published place
            and pixel of the mask.
        flat: The flat of the pipeline, on the subarray. Pixels where it is zero or not
            finite count as one, as they do there. It evens out the brightness of the
            sky, so it holds the area of a pixel over that of PIXAR_SR, which is taken
            out of it here because the light on a pixel has it. Without a flat, a file
            that was divided by one gives the right light, but its photon noise is that
            of pixels that are all alike.
        crpix: ``(CRPIX1, CRPIX2)`` of the files, one-based (column, row) in the
            subarray. None takes ``subarray.mask_crpix``, for synthetic data.
        basis_arcsec: Steps on the sky of one pixel, as ``nircam_pixel_basis`` reads
            them from a file. None takes ``subarray.pixel_basis_arcsec``.
        origin_yx: First row and column of a window in the subarray, from zero.
        shape: Shape of the window, or None for the whole subarray.
        oversample: Light samples per pixel side.
        max_diffusion_sigma_um: The largest width of the charge diffusion that a fit
            may try. It sets how much light around the window is computed, so a
            larger one costs a larger array. None allows half more than the width
            of the calibration.
        full_well_e: For simulated frames, the electrons that a pixel holds in one
            ramp, such as ``NIRCAM_FULL_WELL_E["long"]``: a pixel that fills up
            before the last read is then unknown. Leave it None for frames of the
            pipeline, which leaves out the full groups of a ramp and keeps the rest.

    Returns:
        The detector. The instruments of all filters on this array name it.

    Raises:
        ValueError: If neither ``crpix`` nor the subarray places the mask, or if the
            two are more than 0.35 pixels apart. The same for the pixel, whose two
            values may differ by a thousandth in a side and by 5e-4 in the cosine of
            the angle between the axes.
    """
    crpix = _mask_place(crpix, subarray)
    basis = _pixel_basis(basis_arcsec, subarray)
    support, gain = None, calibration.gain_e_per_dn
    if flat is not None:
        flat, support, mean = _relative_flat(flat, subarray.shape)
        gain = gain * mean / _relative_area(basis, calibration)
    return h2rg_detector(
        array_shape=subarray.shape,
        scale_arcsec=rad2arcsec * np.sqrt(calibration.pixar_sr),
        basis_arcsec=basis,
        crpix=crpix,
        oversample=oversample,
        origin_yx=origin_yx,
        shape=shape,
        diffusion_sigma_um=calibration.diffusion_sigma_um,
        max_diffusion_sigma_um=max_diffusion_sigma_um,
        pixel_pitch_um=calibration.pixel_pitch_um,
        coupling=calibration.coupling_kernel(),
        gain_e_per_dn=gain,
        readout=CoaddedReadout(),
        read_time_s=subarray.frame_time_s,
        full_well_e=full_well_e,
        flat=flat,
        flat_support=support,
    )


def nircam_zero_point(
    calibration: NIRCamHeader,
    detector: IntegratingDetector,
    relative_response: Transmission,
    *,
    stop_at_calibration: Placement | ArrayLike | None,
) -> ZeroPoint:
    """Return the electrons per second of a source of 1 Jy, all pixels together.

    Args:
        calibration: PHOTMJSR and PIXAR_SR. PHOTMJSR may be newer than the one in a
            frame, which only undoes what was done to that file.
        detector: From ``nircam_frames.nircam_detector``. It holds the gain.
        relative_response: Relative electrons per photon against wavelength.
        stop_at_calibration: Where the pupil stop stood when PHOTMJSR was measured,
            usually where the prescription draws it, which is
            ``optic.path.stage("lyot_stop").placement`` of a new ``nircam_optics``. The
            share of the light that it passed is then that of the mirror as the optics
            have it. Or that share as a number, or None if PHOTMJSR is corrected for the
            stop.

    Returns:
        The gain of a ``coronagraphoto.observatory.Instrument``.
    """
    jy_per_dn = mjy_per_sr_to_jy(calibration.photmjsr, calibration.pixar_sr)
    rate = detector.hardware.gain_e_per_dn / jy_per_dn
    return ZeroPoint(rate, relative_response, stop_at_calibration)


def nircam_filter_pose(filter_name: str, subarray: NIRCamSubarray) -> Pose:
    """Return how far a filter moves the image on the detector.

    CRPIX does not hold this shift. It is taken here to move everything behind the
    filter together, the mask with the star on it and the sky, so the star keeps its
    place on the mask. Give it as the ``pose`` of the ``Instrument`` of this filter.

    The shifts are one measurement in flight, of the mask alone, without errors. Their
    sign is that of the PSFMASK files in CRDS. A fit should leave the pose free.

    Args:
        filter_name: Name in ``NIRCAM_FILTER_SHIFTS_PX``.
        subarray: The array, which names the channel, and its published pixel.

    Returns:
        The pose, in arcsec along the axes of the detector.

    Raises:
        ValueError: If the table has no such filter in the channel of the array, or if
            the array has no published pixel.
    """
    channel = "long" if subarray.detector.endswith("LONG") else "short"
    shifts = NIRCAM_FILTER_SHIFTS_PX[channel]
    if filter_name not in shifts:
        raise ValueError(
            f"no shift is known for {filter_name} on {subarray.detector}, only for "
            f"{', '.join(shifts)}"
        )
    return Pose(np.asarray(_pixel_basis(None, subarray)) @ shifts[filter_name])


def _relative_area(basis, calibration):
    """Return the area of a pixel over the one that PIXAR_SR turns into flux."""
    return abs(np.linalg.det(basis)) / (rad2arcsec**2 * calibration.pixar_sr)


def _pixel_basis(basis, subarray):
    """Return the pixel of the detector, checked against the published one."""
    published = subarray.pixel_basis_arcsec
    if basis is None:
        basis = published
    if basis is None:
        raise ValueError(
            f"nothing says what a pixel of {subarray.name} covers: give basis_arcsec "
            "or subarray.pixel_basis_arcsec"
        )
    if published is not None:
        ours, theirs = _sides(basis), _sides(published)
        if not _same_pixel(ours, theirs):
            raise ValueError(
                f"basis_arcsec {basis} is not the published {published} of "
                f"{subarray.name}"
            )
    return basis


def _same_pixel(one, other):
    """Whether two pixels, each as two sides and a cosine, are the same."""
    sides = np.abs(np.divide(one[:2], other[:2]) - 1)
    return bool(
        np.all(sides <= _SIDE_AGREES) and abs(one[2] - other[2]) <= _SHEAR_AGREES
    )


def _mask_place(crpix, subarray):
    """Return CRPIX of the mask, checked against the published one."""
    published = subarray.mask_crpix
    if crpix is None:
        crpix = published
    if crpix is None:
        raise ValueError(
            f"nothing says where the mask is in {subarray.name}: give crpix"
        )
    x, y = map(float, crpix)
    if published is not None:
        apart = np.hypot(x - published[0], y - published[1])
        if not apart <= _MASK_AGREES_PX:
            raise ValueError(
                f"crpix {(x, y)} is {apart:.2f} pixels from the published "
                f"{published} of {subarray.name}. It is (column, row) counted from "
                "one. A bar mask has another place for each filter, and an older "
                "version of the published geometry can have another one too: give "
                "that place in subarray.mask_crpix, and the pixel there in "
                "subarray.pixel_basis_arcsec"
            )
    return x, y


def _check_place(header, detector):
    """Refuse a file that is not on the axis, the pixels or the sky of the detector."""
    if "CRPIX1" not in header or "CRPIX2" not in header:
        raise ValueError(
            "the header has no CRPIX1 and CRPIX2, so nothing says where the mask is"
        )
    if detector.axis_xy is None or detector.basis_arcsec is None:
        raise ValueError(
            "the detector has no optical axis or no pixel of its own: build it by "
            "nircam_detector"
        )
    theirs = float(header["CRPIX1"]), float(header["CRPIX2"])
    ours = tuple(v + 1 for v in detector.axis_xy)
    if not np.hypot(theirs[0] - ours[0], theirs[1] - ours[1]) <= _ONE_ARRAY_PX:
        raise ValueError(
            f"CRPIX1 and CRPIX2 are {theirs} and the detector has its mask at {ours}: "
            f"build it with crpix={theirs}"
        )
    matrix = _sky_matrix(header)
    if matrix is None:
        return
    if not np.linalg.det(matrix) < 0:
        raise ValueError(
            "the file shows east to the right of north, and the camera to the left"
        )
    roll, found = _roll_deg(header), np.degrees(np.arctan2(matrix[0, 1], matrix[1, 1]))
    if not abs((found - roll + 180) % 360 - 180) <= _ROLL_AGREES_DEG:
        raise ValueError(
            f"the rows of the file point {found % 360:.2f} degrees east of north, and "
            f"ROLL_REF and V3I_YANG say {roll % 360:.2f}: it was rotated after it was "
            "taken"
        )
    sides, held = _sides(matrix), _sides(detector.basis_arcsec)
    if abs(sides[2]) < _NO_SHEAR:
        sides = (*sides[:2], held[2])
    if not _same_pixel(sides, held):
        raise ValueError(
            f"a pixel of the file is {sides[0]:.6f} by {sides[1]:.6f} arcsec with "
            f"{sides[2]:.5f} between the axes, and of the detector {held[0]:.6f} by "
            f"{held[1]:.6f} with {held[2]:.5f}"
        )


def read_nircam_frame(
    planes: Mapping[str, ArrayLike],
    header: Mapping[str, Any],
    detector: IntegratingDetector,
    calibration: NIRCamHeader,
    subarray: NIRCamSubarray,
    *,
    identity: str,
    target: str,
    instrument: str,
    noise_calibration: ReadNoiseCalibration | str,
    read_noise_dn: ArrayLike | None = None,
    dark_e_per_s: float = 0.0,
    pointing_offset_mas: ArrayLike | None = None,
    settings: Iterable[str] = (),
    unknown_flags: Iterable[str] = NIRCAM_UNKNOWN_FLAGS,
) -> tuple[Exposure, Frame]:
    """Turn a slope image of the pipeline into electrons with their noise.

    The integrations are averaged with the weights that the pipeline gives them, one
    over VAR_RNOISE. A file is refused if it holds only their average, which does not
    say which of them lost groups, or if its header is not that of the detector.

    Args:
        planes: ``sci``, ``dq``, ``var_poisson`` and ``var_rnoise`` of the whole
            subarray, of shape (integration, ny, nx), or (ny, nx) if there is only one.
        header: Values by FITS keyword, of both the primary and the SCI header. Its
            CRPIX1 and CRPIX2 have to be those the detector was built with. Its world
            coordinates, if it has them, have to show the pixel of the detector, east
            left of north, at the roll that ROLL_REF and V3I_YANG give.
        detector: From ``nircam_detector``. A file that was not divided by a flat needs
            a detector that has one.
        calibration: What the detector was built from: the gain without its flat.
        subarray: What the detector was built from: the names in the header.
        identity: Name of the exposure.
        target: Name of the target in the sky.
        instrument: Name of the instrument in the observatory.
        noise_calibration: What is known of the read noise, which has no default. A
            ``ReadNoiseCalibration`` of this subarray, read pattern and number of
            groups, from ``estimate_read_offsets``: its ``rnoise_scale`` multiplies
            VAR_RNOISE, and its offsets of rows and columns and its level of each
            integration enter the noise. With a level the detector needs the flat that
            the file was divided by. Or the
            word ``"file"``: VAR_RNOISE is taken as it is and nothing is shared
            between pixels of a line.
        read_noise_dn: Image of the reference file that the header names in R_READNO,
            cut to the subarray: the noise between two reads, in counts. Without it, a
            pixel that lost groups in every integration is marked ``SUSPECT``.
        dark_e_per_s: Dark current that was subtracted. Its photon noise remains, and is
            added to the measured read noise: name it in the ``sky_e_per_s`` of
            ``estimate_read_offsets`` too.
        pointing_offset_mas: Where the star was placed relative to the mask, (x, y).
            None is the center, and is refused if the header has a dither. A dither
            and the error of the target acquisition move the star and not CRPIX, so
            a fit should leave this free.
        settings: Settings of the observatory that hold during the exposure.
        unknown_flags: Names in ``NIRCAM_FLAGS`` that make a value unknown.

    Returns:
        The exposure and the frame. ``exposure.noise(detector, charge_e, plan)`` is the
        noise of the frame for a given light.
    """
    from astropy.time import Time

    n_groups, n_integrations = int(header["NGROUPS"]), int(header["NINTS"])
    n_frames, step, group_time_s, frame_time_s = nircam_timing(
        header, detector, subarray
    )
    _check_place(header, detector)
    calibration_of_noise, scale = _read_noise_choice(noise_calibration)
    if n_groups < 2:
        raise ValueError("a ramp of one group has no slope")
    divided = header.get("S_FLAT") == "COMPLETE" and detector.hardware.flat is None
    if divided and calibration_of_noise is not None and calibration_of_noise.level_rms:
        raise ValueError(
            "the file was divided by a flat, and so was the offset that each frame got "
            "before: build the detector with the flat of the pipeline, or the flat's "
            "structure is left as noise that neighboring pixels share"
        )
    if detector.hardware.full_well_e is not None:
        raise ValueError(
            "the pipeline has left out the groups of a ramp that were full, and a "
            "detector with full_well_e would drop the whole pixel: build it without"
        )
    if int(header["VPARITY"]) != -1:
        raise ValueError("the camera needs an image with north up and east left")
    if pointing_offset_mas is None:
        dither = [float(header.get(key, 0.0)) for key in ("XOFFSET", "YOFFSET")]
        if any(dither):
            raise ValueError(
                f"the telescope was dithered by {dither} arcsec: give the place of the "
                "star behind the mask as pointing_offset_mas"
            )
        pointing_offset_mas = (0.0, 0.0)
    plan = FramePlan(
        (n_groups - 1) * group_time_s + n_frames * frame_time_s, n_integrations
    )

    slope, dq, var_photon, var_read = _in_electrons(
        planes, header, detector, calibration
    )
    if len(slope) != n_integrations:
        raise ValueError(
            f"{len(slope)} planes for {n_integrations} integrations; read the rateints "
            "or calints file, which holds one for each"
        )
    lost = _has_any(dq, unknown_flags) | ~np.isfinite(slope)
    good = ~lost & np.isfinite(var_read) & (var_read > 0)
    read_e2 = None
    if read_noise_dn is not None:
        read_e2 = np.square(np.asarray(read_noise_dn) * calibration.gain_e_per_dn)
        read_e2 = np.broadcast_to(read_e2 / (2 * n_frames), slope.shape[1:])
    pieces, read, unsure = _count_groups(
        slope,
        var_photon,
        var_read,
        good,
        good & _has_any(dq, _LOSES_GROUPS),
        n_groups,
        group_time_s,
        read_e2,
    )

    recorded = good.any(axis=0)
    share = 1 / np.where(good, var_read, np.inf)
    share /= np.where(recorded, np.sum(share, axis=0), 1)
    data = np.sum(share * np.where(good, slope, 0.0), axis=0) * float(plan.live_time_s)
    steps = np.sum(np.maximum(pieces - 1, 0), axis=(0, 1))
    whole = steps == n_integrations * (n_groups - 1)
    reported = set(NIRCAM_FLAGS) - set(unknown_flags) - set(_LOSES_GROUPS)
    doubtful = unsure | np.any(good & _has_any(dq, reported), axis=0)
    words = np.where(whole, 0, GROUPS_LEFT_OUT) | np.where(doubtful, SUSPECT, 0)
    words = np.where(recorded, words, REJECTED)
    flat_error = _flat_error(planes, good)
    if flat_error is not None:
        words = np.where(np.isfinite(flat_error), words, REJECTED)
        flat_error = np.nan_to_num(flat_error)
    photon_factors, read_factors = _slope_factors(n_groups, n_frames, step)
    noise = SlopeNoise(
        part_columns=PART_COLUMNS,
        pieces=jnp.asarray(_cut(pieces, detector)),
        read_variance_e2=as_float_leaf(scale * _cut(read, detector)),
        dark_e_per_s=as_float_leaf(dark_e_per_s),
        offsets_e_per_s=None
        if calibration_of_noise is None
        else _widths(
            calibration_of_noise, header, subarray, _flat_gain(detector, calibration)
        ),
        group_time_s=as_float_leaf(group_time_s),
        photon_factors=as_float_leaf(photon_factors),
        read_factors=as_float_leaf(read_factors),
        photons_share_pieces=Version(str(header["CAL_VER"])).release < (3,),
        read_couples=calibration.read_noise_couples,
        flat_error=None
        if flat_error is None
        else as_float_leaf(_cut(flat_error, detector)),
    )
    exposure = Exposure(
        identity,
        target=target,
        instrument=instrument,
        start=Time(float(header["EXPSTART"]), format="mjd", scale="utc"),
        start_rounded_to_s=1e-3,
        pointing=Pointing(_roll_deg(header), pointing_offset_mas),
        plan=plan,
        settings=settings,
        noise=noise,
    )
    frame = Frame(
        identity,
        detector.recorded(_cut(np.where(recorded, data, np.nan), detector)),
        detector.recorded(_cut(words, detector)),
    )
    return exposure, frame


def _read_noise_choice(choice):
    """Return the measured calibration, or None, and the factor on VAR_RNOISE."""
    if isinstance(choice, str):
        if choice != "file":
            raise ValueError(f'expected a calibration or "file", not {choice!r}')
        return None, 1.0
    if not 0 < choice.rnoise_scale < np.inf:
        raise ValueError(f"rnoise_scale must be positive, not {choice.rnoise_scale}")
    return choice, choice.rnoise_scale


def nircam_timing(
    header: Mapping[str, Any], detector: IntegratingDetector, subarray: NIRCamSubarray
) -> tuple[int, int, float, float]:
    """Check a slope header and return frames per group, step, group s, frame s.

    Step counts frames including the skipped gap. Check the subarray name,
    detector and 1-based (x, y) origin when recorded. Reject invalid counts,
    disagreement with a known read pattern or times inconsistent with the
    hardware. For an unknown pattern the header must give both counts.
    """
    for key, ours in (
        ("SUBARRAY", subarray.name),
        ("DETECTOR", subarray.detector),
        ("SUBSTRT1", subarray.origin[0]),
        ("SUBSTRT2", subarray.origin[1]),
    ):
        if header.get(key, ours) != ours:
            raise ValueError(f"{key} is {header[key]} and the detector is {ours}")
    n_frames, gap = pattern = int(header["NFRAMES"]), int(header["GROUPGAP"])
    known = NIRCAM_READ_PATTERNS.get(header["READPATT"], pattern)
    if n_frames < 1 or gap < 0 or pattern != known:
        raise ValueError(f"{header['READPATT']} cannot be {pattern} frames and gap")
    step, ours = n_frames + gap, float(detector.hardware.read_time_s)
    for key, seconds in (("TFRAME", ours), ("TGROUP", step * ours)):
        if not np.isclose(float(header[key]), seconds, rtol=1e-3, atol=0):
            raise ValueError(f"{key} is {header[key]} s and the detector's {seconds} s")
    return n_frames, step, float(header["TGROUP"]), float(header["TFRAME"])


def nircam_electron_rate_scale(
    header: Mapping[str, Any], detector: IntegratingDetector, calibration: NIRCamHeader
) -> np.ndarray:
    """Return the multiplier from SCI to electrons/s on the full (y, x) subarray.

    Supply the merged header, detector and its gain and area calibration.
    Apply once to a slope or squared to a variance, before multiplying by
    live time. A completed flat correction is undone with the detector flat
    and pixel area. Otherwise the detector must include its flat.

    Rejects units other than DN/s or MJy/sr. The latter requires a finite,
    positive PHOTMJSR. A uniform scale still returns one value per pixel.
    """
    hardware = detector.hardware
    unit = {"bunit": header["BUNIT"], "photmjsr": header.get("PHOTMJSR")}
    if header.get("S_FLAT") != "COMPLETE":
        # The detector applies its flat to the light, and here the file already has it.
        if hardware.flat is None:
            raise ValueError("the file still has its flat: give the detector one too")
        scale = calibration.gain_e_per_dn / _dn_scale(unit)
    else:
        flat = 1.0 if hardware.flat is None else np.asarray(hardware.flat)
        scale = _flat_gain(detector, calibration) * flat / _dn_scale(unit)
    return np.broadcast_to(scale, hardware.shape)


def _in_electrons(planes, header, detector, calibration):
    """Return slope, flags and variances of the subarray in electrons and seconds."""
    hardware = detector.hardware
    slope, var_photon, var_read = (
        np.asarray(planes[name], dtype=np.float64)
        for name in ("sci", "var_poisson", "var_rnoise")
    )
    dq = np.asarray(planes["dq"])
    shapes = {plane.shape for plane in (slope, dq, var_photon, var_read)}
    if len(shapes) > 1 or slope.shape[-2:] != hardware.shape or slope.ndim > 3:
        raise ValueError(f"expected planes of {hardware.shape}, got {sorted(shapes)}")
    scale = nircam_electron_rate_scale(header, detector, calibration)
    arrays = (slope * scale, dq, var_photon * scale**2, var_read * scale**2)
    return tuple(array.reshape(-1, *hardware.shape) for array in arrays)


def _flat_error(planes, good):
    """The relative error of the flat that VAR_FLAT holds, on the subarray.

    The pipeline writes VAR_FLAT as the slope squared times the square of this ratio.
    """
    if "var_flat" not in planes:
        return None
    slope, var_flat = (
        np.asarray(planes[name], dtype=np.float64).reshape(good.shape)
        for name in ("sci", "var_flat")
    )
    known = good & np.isfinite(var_flat) & (var_flat >= 0) & (slope != 0)
    ratio = np.sqrt(np.where(known, var_flat, 0.0)) / np.abs(
        np.where(known, slope, 1.0)
    )
    count = known.sum(axis=0)
    return np.where(count > 0, ratio.sum(axis=0) / np.maximum(count, 1), np.nan)


def _flat_gain(detector, calibration):
    """Electrons per count that was divided by the flat of the pipeline, at its mean."""
    area = _relative_area(detector.basis_arcsec, calibration)
    return float(detector.hardware.gain_e_per_dn) * area


def _has_any(dq, names):
    mask = sum(1 << bit for bit in {NIRCAM_FLAGS[name] for name in names})
    return (dq.astype(np.int64) & mask) != 0


def _cut(array, detector):
    """Cut the pixels of the charge grid out of the subarray, with zero around it."""
    ny, nx = detector.charge_grid.shape
    y, x = detector.origin_yx
    reach = (ny - detector.grid.shape[0]) // 2
    margin = ((0, 0),) * (array.ndim - 2) + ((reach, reach),) * 2
    return np.pad(array, margin)[..., y : y + ny, x : x + nx]


def _widths(calibration, header, subarray, flat_gain):
    """Offsets of one integration in electrons/s, for a frame like the calibration's."""
    theirs = calibration.subarray
    made_for = (calibration.read_pattern, calibration.n_groups)
    made_for += (theirs.name, theirs.detector)
    used_for = (header["READPATT"], int(header["NGROUPS"]))
    if made_for != (*used_for, subarray.name, subarray.detector):
        raise ValueError(f"the offsets were measured with {made_for}")
    offsets = calibration.offsets
    if offsets.fast_axis % 2 != 1 or abs(int(header["FASTAXIS"])) != 1:
        raise ValueError("offsets need rows along the last axis")
    # Measured in counts times the flat over its mean, as the data here are.
    widths = {
        "row": offsets.row_rms,
        "column": offsets.column_rms,
        "alternating": offsets.alternating_rms,
    }
    if calibration.level_rms is not None:
        widths["level"] = calibration.level_rms
    if offsets.part_rms:
        widths["part"] = offsets.part_rms
    scale = flat_gain / calibration.gain_e_per_dn
    return {name: as_float_leaf(rms * scale) for name, rms in widths.items()}


def _ways_to_lose_groups(n_groups):
    """Return the lengths of the pieces of each way to cut a ramp, fewest pieces first.

    With them come the sums of m^3 - m and of m - 1 that the two variances show.
    """
    lengths = (0, *range(n_groups, 1, -1))
    ways = combinations_with_replacement(lengths, _MAX_PIECES)
    ways = sorted(
        (way for way in ways if 0 < sum(way) <= n_groups), key=np.count_nonzero
    )
    table = np.array(ways)
    return table, np.sum(table**3 - table, 1), np.sum(np.maximum(table - 1, 0), 1)


def _count_groups(
    slope, var_photon, var_read, good, lossy, n_groups, group_time_s, read_e2
):
    """Find the pieces of every ramp from the two variances of the file.

    VAR_RNOISE is 12 r^2 / T^2 over the sum of m^3 - m, with r the read noise of one
    group and T the group time. VAR_POISSON is the median rate over T times the sum of
    m - 1. What stands above the sums is the same in all integrations of a pixel, so one
    integration that kept its groups makes both sums of the others exact. A pixel
    without one is compared with ``read_e2`` or, less surely, with the median of the
    array, and its slope takes the place of the median rate, over the gain of the
    pipeline. That gain is the one that relates slope and VAR_POISSON of bright pixels.

    Planes have the axes (integration, y, x) and are in electrons and seconds. ``good``
    says where there is a slope, and ``lossy`` where one lost groups.

    Returns:
        The pieces, (integration, piece, y, x), the read variance of one group, (y, x),
        and where not exactly one way to lose groups explains the file.
    """
    whole = good & ~lossy
    if read_e2 is None and not whole.any():
        raise ValueError("no pixel kept all its groups, so nothing says what one loses")
    table, cubes, steps = _ways_to_lose_groups(n_groups)
    all_cubes, all_steps = n_groups**3 - n_groups, n_groups - 1
    count = whole.sum(axis=0)
    known = count > 0

    def of_whole(plane, otherwise):
        mean = np.where(whole, plane, 0).sum(axis=0) / np.maximum(count, 1)
        return np.where(known, mean, otherwise)

    if read_e2 is None:
        above_cubes = np.median(var_read[whole]) * all_cubes
    else:
        above_cubes = 12 * read_e2 / group_time_s**2
    above_cubes = of_whole(var_read * all_cubes, above_cubes)
    pieces = np.zeros((len(slope), _MAX_PIECES, *slope.shape[1:]), dtype=np.int64)
    pieces[:, 0] = np.where(good | ~good.any(axis=0), n_groups, 0)
    with np.errstate(all="ignore"):
        # The median rate counts an integration without a slope as zero.
        rate = slope * good.mean(axis=0)
        spread = 2 * np.sqrt(var_photon + var_read) / rate
        lit = whole & (var_photon > 0)
        bright = lit & (spread > 0) & (spread < 0.7)
        lit = bright if bright.any() else lit
        above_steps = rate * var_photon[lit].sum() / rate[lit].sum()
        above_steps = of_whole(var_photon, above_steps) * all_steps
        seen = np.log([above_cubes / var_read, above_steps / var_photon])[:, lossy]
    known = np.broadcast_to(known, good.shape)[lossy]
    exact = known | (read_e2 is not None)
    widths = [
        np.where(exact, _SAME, _READ_NOISE_SPREAD),
        np.where(known, _SAME, np.maximum(spread[lossy], 0.02)),
    ]
    silent = ~np.isfinite(seen)
    seen, widths = np.where(silent, 0.0, seen), np.where(silent, np.inf, widths)
    best = np.zeros(len(known), dtype=np.int64)
    least, second = np.full((2, len(known)), np.inf)
    for row, shown in enumerate(np.log(np.stack([cubes, steps], axis=1))):
        miss = np.sum(((seen - shown[:, None]) / widths) ** 2, axis=0)
        best = np.where(miss < least, row, best)
        second = np.minimum(second, np.maximum(miss, least))
        least = np.minimum(miss, least)
    unsure = np.zeros(good.shape, dtype=bool)
    unsure[lossy] = ~(exact & (least < 9) & (second - least > 9))
    np.moveaxis(pieces, 1, -1)[lossy] = table[best]

    # A pixel without a whole integration has the read noise that its pieces give it.
    kept = np.where(good, var_read * np.sum(pieces**3 - pieces, axis=1), 0).sum(axis=0)
    guessed = good.any(axis=0) & (count == 0) & (read_e2 is None)
    above_cubes = np.where(guessed, kept / np.maximum(good.sum(axis=0), 1), above_cubes)
    return pieces, above_cubes * group_time_s**2 / 12, unsure.any(axis=0)
