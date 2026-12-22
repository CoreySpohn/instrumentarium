"""NIRCam frames of the JWST pipeline: electrons, the detector and the noise.

A slope image of the pipeline (``rate``, ``rateints``, ``cal`` or ``calints``) becomes
what a fit compares: an ``Exposure``, a ``Frame`` in electrons and its ``GridNoise``.

**Units, one chain.** Each factor enters once, and in one place.

================================= ============================== ==================
From                              To                             Multiply by
================================= ============================== ==================
MJy/sr in the file                counts/s, flat-fielded         1 / PHOTMJSR
counts/s, flat-fielded            counts/s as recorded           flat
counts/s as recorded              electrons/s                    gain
electrons/s                       electrons in the frame         time
Jy of a star                      electrons/s, all pixels        zero point
Jy of a star                      photons/s/m^2/nm               1 / (h wavelength)
================================= ============================== ==================

``read_nircam_frame`` does the first four. ``nircam_zero_point`` is the fifth,
``gain / (PHOTMJSR 1e6 PIXAR_SR)``, and the only place of the pixel's solid angle.
``hwoutils`` does the last. The time is that from the reset to the last read, summed
over the integrations, so the frame holds what ``IntegratingDetector.read_out`` gives
for the light of the whole exposure. The flat of the file is undone, because photon
noise counts recorded electrons, and because the detector that the camera reads applies
the same map to the light.

**Noise.** The pipeline fits a line to the groups of a ramp, piece by piece where a jump
or saturation breaks it, with weights that grow toward the ends of the piece as the
signal to noise does. The variance of a slope is linear in the light,

    ``var = rate * photon + read``

and both terms follow from how many groups each piece has. The file does not hold that
number, but its two variances name it: VAR_RNOISE goes as one over the sum of
``m^3 - m`` over the pieces of ``m`` groups, and VAR_POISSON as one over the sum of
``m - 1``. VAR_POISSON is used for nothing else. It was formed from the data, and it is
the photon noise of other weights than those of the slope.

Sources: the pipeline's description of ramp fitting
(https://stcal.readthedocs.io/en/latest/stcal/ramp_fitting/description.html), its flags
(https://jwst-pipeline.readthedocs.io/en/latest/jwst/references_general/references_general.html)
and the source of its ramp fit, ``slope_fitter.c`` in stcal 1.22.
"""

from collections.abc import Iterable, Mapping
from typing import Any, NamedTuple

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from chargedup.integration import IntegratingDetector
from coronagraphoto.exposure import Exposure, Frame, read_date
from coronagraphoto.observatory import ZeroPoint
from hwoutils.constants import rad2arcsec
from hwoutils.conversions import mjy_per_sr_to_jy
from hwoutils.leaves import as_float_leaf
from hwoutils.status import REGISTER, REJECTED
from jaxtyping import Array, ArrayLike
from optixstuff import FramePlan, Pointing
from optixstuff.spectral import Transmission
from priorities import GridNoise, ReadOffsets

from instrumentarium.nircam_observation import NIRCamHeader, _detector
from instrumentarium.nircam_readout import (
    NIRCamSubarray,
    ReadNoiseCalibration,
    _dn_scale,
)

__all__ = [
    "GROUPS_LEFT_OUT",
    "NIRCAM_FLAGS",
    "NIRCAM_UNKNOWN_FLAGS",
    "SUSPECT",
    "NIRCamFrame",
    "SlopeNoise",
    "nircam_detector",
    "nircam_zero_point",
    "open_nircam_file",
    "read_nircam_frame",
]

# A reason that the register does not name yet leaves no mark, rather than a bit that
# means something else.
_WORDS = {bit.name: bit.word for bit in REGISTER}
GROUPS_LEFT_OUT = _WORDS.get("GROUPS_LEFT_OUT", 0)
"""The slope of a pixel leaves out a part of its ramps, and its noise says so."""
SUSPECT = _WORDS.get("SUSPECT", 0)
"""The archive flags a pixel without rejecting it."""

NIRCAM_FLAGS = {
    "DO_NOT_USE": 0,
    "SATURATED": 1,
    "JUMP_DET": 2,
    "DROPOUT": 3,
    "OUTLIER": 4,
    "PERSISTENCE": 5,
    "AD_FLOOR": 6,
    "CHARGELOSS": 7,
    "NON_SCIENCE": 9,
    "DEAD": 10,
    "HOT": 11,
    "WARM": 12,
    "LOW_QE": 13,
    "RC": 14,
    "TELEGRAPH": 15,
    "NONLINEAR": 16,
    "BAD_REF_PIXEL": 17,
    "NO_FLAT_FIELD": 18,
    "NO_GAIN_VALUE": 19,
    "NO_LIN_CORR": 20,
    "NO_SAT_CHECK": 21,
    "UNRELIABLE_BIAS": 22,
    "UNRELIABLE_DARK": 23,
    "UNRELIABLE_SLOPE": 24,
    "UNRELIABLE_FLAT": 25,
    "OPEN": 26,
    "ADJ_OPEN": 27,
    "FLUX_ESTIMATED": 28,
    "MSA_FAILED_OPEN": 29,
    "OTHER_BAD_PIXEL": 30,
    "REFERENCE_PIXEL": 31,
}
"""Bit number of each quality flag of the pipeline. Bit 8 is reserved."""

NIRCAM_UNKNOWN_FLAGS = (
    "DO_NOT_USE",
    "DROPOUT",
    "OUTLIER",
    "NON_SCIENCE",
    "DEAD",
    "RC",
    "TELEGRAPH",
    "BAD_REF_PIXEL",
    "NO_FLAT_FIELD",
    "NO_GAIN_VALUE",
    "UNRELIABLE_SLOPE",
    "FLUX_ESTIMATED",
    "REFERENCE_PIXEL",
)
"""Flags that make a value unknown: it is rejected, is no measurement of the light, or
scatters in a way that no variance in the file describes. All others are reported and
do not stop a read. A jump or saturation is reported: the slope of the groups that are
left is good, and the noise knows how few they are."""

_LOSES_GROUPS = ("SATURATED", "JUMP_DET", "AD_FLOOR", "CHARGELOSS")

# Exponent of the weights |group - middle|^P of a slope, against the signal to noise of
# the difference between the last and the first group of the piece.
_POWERS = (0.0, 0.4, 1.0, 3.0, 6.0, 10.0)
_POWER_STARTS_AT = (5.0, 10.0, 20.0, 50.0, 100.0)

# A ramp in more pieces than this is matched to the nearest one with fewer.
_MAX_PIECES = 3
_READ_NOISE_SPREAD = 0.2  # tol: statistical, relative spread of read variance by pixel


def open_nircam_file(path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Read the arrays and the header values of a slope image.

    Args:
        path: A ``rate``, ``rateints``, ``cal`` or ``calints`` file.

    Returns:
        The planes and the header that ``read_nircam_frame`` takes. The keywords of the
        SCI extension are added to those of the primary header.
    """
    from astropy.io import fits

    with fits.open(path) as file:
        header = {**file[0].header, **file["SCI"].header}
        planes = {
            name.lower(): np.array(file[name].data)
            for name in ("SCI", "DQ", "VAR_POISSON", "VAR_RNOISE")
        }
    return planes, header


def nircam_detector(
    calibration: NIRCamHeader,
    subarray: NIRCamSubarray,
    *,
    flat: ArrayLike | None = None,
    origin_yx: tuple[int, int] = (0, 0),
    shape: tuple[int, int] | None = None,
    oversample: int = 1,
) -> IntegratingDetector:
    """Build the detector whose reading is the mean of ``NIRCamFrame.frame``.

    It holds what one array has whatever is observed: pixels, diffusion, coupling, gain
    and flat. Read noise and lost groups differ between frames, so the noise comes from
    the ``SlopeNoise`` of a frame. ``variance`` of this detector is photon noise alone.
    The dark current is zero, because the pipeline has subtracted it.

    Args:
        calibration: Pixel area, gain, coupling and diffusion.
        subarray: Size of the array and the time of one frame. One frame is reset, and
            no light collected, between two integrations.
        flat: The flat that the pipeline divided by, on the subarray. Pixels where it is
            zero or not finite count as one, as in the pipeline. The mean of the others
            goes into the gain. Without a flat, photon noise is off by the flat's
            departure from one, pixel by pixel, and the light is not.
        origin_yx: First row and column of a window in the subarray, from zero.
        shape: Shape of the window, or None for the whole subarray.
        oversample: Light samples per pixel side.

    Returns:
        The detector. A second filter on this array names the same one.
    """
    support = None
    gain = calibration.gain_e_per_dn
    if flat is not None:
        flat = np.asarray(flat, dtype=np.float64)
        support = np.isfinite(flat) & (flat > 0)
        mean = flat[support].mean()
        flat, gain = np.where(support, flat, mean) / mean, gain * mean
    hardware = _detector(
        calibration,
        rad2arcsec * np.sqrt(calibration.pixar_sr),
        subarray.shape,
        None,
        gain_e_per_dn=gain,
        read_noise_e_rms=0.0,
        dark_current_e_per_pixel_s=0.0,
        read_time_s=subarray.frame_time_s,
        flat=flat,
        flat_support=support,
    )
    return IntegratingDetector(hardware, oversample, origin_yx=origin_yx, shape=shape)


def nircam_zero_point(
    calibration: NIRCamHeader,
    detector: IntegratingDetector,
    relative_response: Transmission,
    *,
    fraction_passed: ArrayLike | None,
) -> ZeroPoint:
    """Return the electrons per second of a source of 1 Jy, all pixels together.

    Args:
        calibration: PHOTMJSR and PIXAR_SR. PHOTMJSR may be newer than the one in a
            frame, which only undoes what was done to that file.
        detector: From ``nircam_detector``. It holds the gain.
        relative_response: Relative electrons per photon against wavelength.
        fraction_passed: Share of the light that the pupil stop passed when PHOTMJSR was
            measured, or None if PHOTMJSR is corrected for the stop.

    Returns:
        The gain of a ``coronagraphoto.observatory.Instrument``.
    """
    jy_per_dn = mjy_per_sr_to_jy(calibration.photmjsr, calibration.pixar_sr)
    rate = detector.hardware.gain_e_per_dn / jy_per_dn
    return ZeroPoint(rate, relative_response, fraction_passed)


class SlopeNoise(eqx.Module):
    """How the slopes of one frame scatter around the light that made them.

    It names nothing, so a compiled function of it serves every frame of one shape.
    Arrays with the axes (y, x) lie on ``detector.charge_grid``.

    Attributes:
        pieces: Groups in each unbroken piece of the ramps, 0 for none, integers of
            shape (planes, pieces, y, x). A plane is an integration, or the whole
            exposure if the file holds the average of its integrations. A pixel without
            a slope counts as unbroken, because its charge still reaches its neighbors.
        read_variance_e2: Variance of the read noise of one group in the file, (y, x).
        read_variance_scale: Factor on that variance, which the choice of weights by the
            pipeline does not know.
        dark_e_per_s: Dark current that the pipeline subtracted, (y, x).
        offsets_e_per_s: Standard deviations, in the slope of one unbroken ramp of a
            faint pixel, of the offsets of a row, of a column and of the alternating
            pattern. Or None.
        group_time_s: Time from one group to the next.
        photon_factors: Photon variance of a slope times the group time, over the rate,
            by groups in the piece and by power of the weights, (n_groups + 1, 6).
        read_factors: Read variance of a slope times the group time squared, over that
            of one group, same shape.
        pipeline_gain_ratio: The gain that VAR_POISSON was formed with, over that of
            the detector. If it is not near one, one of the two misstates photon noise.
        photons_share_pieces: Whether the pipeline weighted the pieces of a ramp by
            their photon noise too, as it did before version 3.0.
    """

    pieces: Array
    read_variance_e2: Array
    read_variance_scale: Array
    dark_e_per_s: Array
    offsets_e_per_s: Array | None
    group_time_s: Array
    photon_factors: Array
    read_factors: Array
    pipeline_gain_ratio: Array
    photons_share_pieces: bool = eqx.field(static=True)

    def __call__(
        self,
        detector: IntegratingDetector,
        charge_e: Array,
        plan: FramePlan,
        *,
        one_set_of_offsets: bool = False,
    ) -> GridNoise:
        """Return the noise of the frame for a given light, as a set of one exposure.

        The photon noise is that of ``charge_e`` and never of the recorded value, pixel
        by pixel. A caller that holds the noise at its last fit passes the charge of
        that fit. The coupling is that of the detector, as in the mean.

        Each recorded pixel weights the reads in its own way, and here the charge of a
        pixel carries the weights of that pixel to its neighbors. Beside a star that
        saturates this overstates the variance of an aperture by about 1 percent.

        An offset shifts every pixel of its line in one group and is drawn anew in the
        next. So a slope with other weights than those of a faint, unbroken ramp takes
        up more of it: 2 times the standard deviation after a jump in the middle. The
        part that such pixels do not share with the faint ones is in their own noise.
        The variance of each pixel is exact, and so is its covariance with every faint
        pixel that lost nothing. Two pixels of a line that both lost groups, or are both
        bright, share more than is said here.

        Args:
            detector: The detector that the frame was read with. A fit may have moved
                its values.
            charge_e: Electrons that light leaves in each pixel in the time of the plan,
                before coupling: the result of ``detector.gather``, all sources added.
            plan: The plan of the exposure.
            one_set_of_offsets: Describe the offsets of all integrations by those of
                their average. The score of a law costs as the square of the number of
                sets. What is exact above stays exact.

        Returns:
            Variances of shape (1, y, x) in electrons squared, the first with the margin
            of the coupling, with the kernel and the offsets.
        """
        time_s = plan.live_time_s
        dark = detector.dark_charge(plan) + self.dark_e_per_s * time_s
        charge = jnp.where(charge_e < 0, 0.0, charge_e) + dark
        groups = time_s / self.group_time_s

        m = self.pieces
        steps, cubes = jnp.maximum(m - 1, 0), m**3 - m
        read, per_group = self.read_variance_e2, charge / groups
        ipc = detector.hardware.ipc
        # The pipeline takes the power from the signal that it reads, after coupling.
        signal = (per_group if ipc is None else ipc.couple(per_group)) * steps
        ratio = signal / jnp.sqrt(jnp.where(signal + read > 0, signal + read, 1.0))
        power = jnp.searchsorted(jnp.array(_POWER_STARTS_AT), ratio, side="right")

        weight = cubes * 1.0
        if self.photons_share_pieces:
            used = cubes > 0
            some_steps, some_cubes = (jnp.where(used, x, 1) for x in (steps, cubes))
            variance = 12 * read / some_cubes + per_group / some_steps
            weight = jnp.where(used, 1 / jnp.where(used, variance, 1.0), 0.0)
        planes = _normalized(jnp.sum(cubes, axis=1), axis=0)
        share = planes[:, None] * _normalized(weight, axis=1)
        photon = jnp.sum(share**2 * self.photon_factors[m, power], axis=(0, 1))
        spread = jnp.sum(share**2 * self.read_factors[m, power], axis=(0, 1))

        window = _window(detector)
        after = self.read_variance_scale * (read * spread)[window] * groups**2
        offsets = None
        if self.offsets_e_per_s is not None:
            widths, weights = self.offsets_e_per_s * time_s, planes[:, *window]
            shared = jnp.sum(weights**2, axis=0)
            if one_set_of_offsets or len(planes) == 1:
                shared, weights = 1 / plan.n_frames, None
            # Any weights that give a slope overlap with the even ones by the square of
            # the even ones. What a pixel takes up beyond that is its own.
            own = spread[window] / self.read_factors[-1, 0]
            after = after + (own - shared) * jnp.sum(widths**2)
            if weights is None:
                widths = widths * jnp.sqrt(shared)
            offsets = ReadOffsets(
                *widths[:, None], weights=None if weights is None else weights[None]
            )
        return GridNoise(
            (charge * photon * groups)[None],
            after[None],
            None if ipc is None else ipc.kernel,
            offsets,
        )


class NIRCamFrame(NamedTuple):
    """One slope image: what was commanded, what was recorded, and how it scatters."""

    exposure: Exposure
    frame: Frame
    noise: SlopeNoise


def _normalized(weights, axis):
    total = jnp.sum(weights, axis=axis, keepdims=True)
    return weights / jnp.where(total > 0, total, 1)


def _window(detector):
    """Slices of the recorded pixels in the charge grid."""
    (y, x), (ny, nx) = detector.charge_grid.shape, detector.grid.shape
    y, x = (y - ny) // 2, (x - nx) // 2
    return slice(y, y + ny), slice(x, x + nx)


def read_nircam_frame(
    planes: Mapping[str, ArrayLike],
    header: Mapping[str, Any],
    detector: IntegratingDetector,
    *,
    identity: str,
    target: str,
    instrument: str,
    offsets: ReadNoiseCalibration | None = None,
    read_variance_scale: ArrayLike = 1.0,
    dark_e_per_s: ArrayLike = 0.0,
    pointing_offset_mas: ArrayLike = (0.0, 0.0),
    settings: Iterable[str] = (),
    unknown_flags: Iterable[str] = NIRCAM_UNKNOWN_FLAGS,
) -> NIRCamFrame:
    """Turn a slope image of the pipeline into electrons with their noise.

    A file with one plane per integration is averaged here, with the weights that the
    pipeline gives them in its own average, one over VAR_RNOISE. Prefer such a file: in
    the average of the pipeline a pixel that lost groups can only be matched to the
    likeliest way of losing them. In simulated ramps that puts the variance of such a
    pixel off by up to 18 percent, and by a third if its integrations lost different
    parts.

    Args:
        planes: ``sci``, ``dq``, ``var_poisson`` and ``var_rnoise`` of the whole
            subarray, of shape (ny, nx) or (integration, ny, nx).
        header: Values by FITS keyword, of both the primary and the SCI header.
        detector: From ``nircam_detector``. Its window says which pixels to keep.
        identity: Name of the exposure.
        target: Name of the target in the sky.
        instrument: Name of the instrument in the observatory.
        offsets: Read offsets from ``estimate_read_offsets``, for this read pattern and
            number of groups. None leaves them out.
        read_variance_scale: Factor on VAR_RNOISE. The pipeline takes that from
            differences of two frames, in which the offsets of the lines count too. So
            with ``offsets`` give the ``rnoise_scale`` of the same calibration, or the
            offsets are in the noise twice.
        dark_e_per_s: Dark current that the pipeline subtracted, a scalar or a map of
            the subarray. Its photon noise stays in the frame.
        pointing_offset_mas: Where the star was placed relative to the mask, (x, y).
        settings: Settings of the observatory that hold during the exposure.
        unknown_flags: Names in ``NIRCAM_FLAGS`` that make a value unknown.

    Returns:
        The exposure, the frame and the noise. ``noise(detector, charge_e,
        exposure.plan)`` gives the ``GridNoise`` of the frame for a given light.
    """
    n_groups, n_integrations = int(header["NGROUPS"]), int(header["NINTS"])
    n_frames = int(header["NFRAMES"])
    group_time_s, frame_time_s = float(header["TGROUP"]), float(header["TFRAME"])
    if n_groups < 2:
        raise ValueError("a ramp of one group has no slope")
    step = n_frames + int(header["GROUPGAP"])
    if not np.isclose(group_time_s, step * frame_time_s, rtol=1e-3, atol=0):
        raise ValueError(f"TGROUP is {group_time_s} s and not {step} frames")
    plan = FramePlan(
        (n_groups - 1) * group_time_s + n_frames * frame_time_s, n_integrations
    )

    slope, dq, var_photon, var_read = _in_electrons(planes, header, detector)
    if len(slope) not in (1, n_integrations):
        raise ValueError(f"{len(slope)} planes for {n_integrations} integrations")
    averaged = n_integrations // len(slope)
    lost = _has_any(dq, unknown_flags) | ~np.isfinite(slope)
    good = ~lost & np.isfinite(var_read) & (var_read > 0)
    pieces, read, gain_ratio = _count_groups(
        slope,
        var_photon,
        var_read,
        good,
        good & _has_any(dq, _LOSES_GROUPS),
        n_groups,
        averaged,
        group_time_s,
    )

    cubes = np.sum(pieces**3 - pieces, axis=1)
    recorded = good.any(axis=0)
    share = np.where(good, cubes, 0) / np.sum(cubes, axis=0)
    data = np.sum(share * np.where(good, slope, 0.0), axis=0) * float(plan.live_time_s)
    steps = np.sum(np.maximum(pieces - 1, 0), axis=(0, 1))
    whole = steps == n_integrations * (n_groups - 1)
    reported = set(NIRCAM_FLAGS) - set(unknown_flags) - set(_LOSES_GROUPS)
    doubtful = np.any(good & _has_any(dq, reported), axis=0)
    words = np.where(whole, 0, GROUPS_LEFT_OUT) | np.where(doubtful, SUSPECT, 0)
    words = np.where(recorded, words, REJECTED)
    window = _window(detector)

    photon_factors, read_factors = _slope_factors(n_groups, n_frames, step)
    dark = np.broadcast_to(np.asarray(dark_e_per_s, dtype=np.float64), read.shape)
    if int(header["VPARITY"]) != -1:
        raise ValueError("the camera needs an image with north up and east left")
    exposure = Exposure(
        identity,
        target=target,
        instrument=instrument,
        start=read_date(mjd=float(header["EXPSTART"]), scale="utc"),
        start_rounded_to_s=1e-3,
        pointing=Pointing(
            float(header["ROLL_REF"]) + float(header["V3I_YANG"]), pointing_offset_mas
        ),
        plan=plan,
        settings=settings,
    )
    frame = Frame(
        identity,
        _cut(np.where(recorded, data, np.nan), detector)[window],
        _cut(words, detector)[window],
    )
    noise = SlopeNoise(
        pieces=jnp.asarray(_cut(pieces, detector)),
        read_variance_e2=as_float_leaf(_cut(read, detector)),
        read_variance_scale=as_float_leaf(read_variance_scale),
        dark_e_per_s=as_float_leaf(_cut(dark, detector)),
        offsets_e_per_s=None if offsets is None else _widths(offsets, header, detector),
        group_time_s=as_float_leaf(group_time_s),
        photon_factors=as_float_leaf(photon_factors),
        read_factors=as_float_leaf(read_factors),
        pipeline_gain_ratio=as_float_leaf(gain_ratio),
        photons_share_pieces=int(str(header["CAL_VER"]).split(".")[0]) < 3,
    )
    return NIRCamFrame(exposure, frame, noise)


def _in_electrons(planes, header, detector):
    """Return slope, flags and variances of the subarray in electrons and seconds."""
    hardware = detector.hardware
    slope, dq, var_photon, var_read = (
        np.asarray(planes[name]) for name in ("sci", "dq", "var_poisson", "var_rnoise")
    )
    if slope.shape[-2:] != hardware.shape or slope.ndim not in (2, 3):
        raise ValueError(f"expected planes of {hardware.shape}, got {slope.shape}")
    unit = {"bunit": header["BUNIT"], "photmjsr": header.get("PHOTMJSR")}
    scale = np.asarray(hardware.gain_e_per_dn) / _dn_scale(unit)
    if hardware.flat is not None:
        if header["S_FLAT"] != "COMPLETE":
            raise ValueError(
                "the detector has a flat and the file was not divided by one; divide "
                "it, or build the detector without the flat"
            )
        scale = scale * np.asarray(hardware.flat)
    arrays = (slope * scale, dq, var_photon * scale**2, var_read * scale**2)
    return tuple(array.reshape(-1, *hardware.shape) for array in arrays)


def _has_any(dq, names):
    mask = sum(1 << NIRCAM_FLAGS[name] for name in names)
    return (dq.astype(np.int64) & mask) != 0


def _cut(array, detector):
    """Cut the pixels of the charge grid out of the subarray, with zero around it."""
    ny, nx = detector.charge_grid.shape
    y, x = detector.origin_yx
    reach = (ny - detector.grid.shape[0]) // 2
    margin = ((0, 0),) * (array.ndim - 2) + ((reach, reach),) * 2
    return np.pad(array, margin)[..., y : y + ny, x : x + nx]


def _widths(calibration, header, detector):
    """Offsets of one integration in electrons/s, for a frame like the calibration's."""
    made_for = (calibration.read_pattern, calibration.n_groups)
    if made_for != (header["READPATT"], int(header["NGROUPS"])):
        raise ValueError(f"the offsets were measured with {made_for}")
    offsets = calibration.offsets
    if offsets.fast_axis % 2 != 1 or abs(int(header["FASTAXIS"])) != 1:
        raise ValueError("offsets need rows along the last axis")
    # Measured in counts that were divided by the flat, whose mean is in the new gain.
    widths = jnp.stack([offsets.row_rms, offsets.column_rms, offsets.alternating_rms])
    return widths * detector.hardware.gain_e_per_dn / calibration.gain_e_per_dn


def _slope_factors(n_groups, n_frames, step):
    """Variances of the slope of one piece, by its groups and the power of its weights.

    The slope is a sum over the differences between groups. A difference holds all the
    electrons between two groups and, because each group averages ``n_frames`` reads, a
    part of those within them, which two differences share.
    """
    photon = np.zeros((n_groups + 1, len(_POWERS)))
    read = np.zeros_like(photon)
    shared = (n_frames**2 - 1) / (6 * n_frames * step)
    for m in range(2, n_groups + 1):
        x = np.arange(m) - (m - 1) / 2
        for k, power in enumerate(_POWERS):
            weights = np.abs(x) ** power * x
            weights /= weights @ x
            differences = np.cumsum(weights[::-1])[::-1][1:]
            photon[m, k] = (1 - 2 * shared) * differences @ differences
            photon[m, k] += 2 * shared * differences[1:] @ differences[:-1]
            read[m, k] = weights @ weights
    return photon, read


def _pieces_within(groups, count, longest):
    """Yield the lengths of up to ``count`` pieces, longest first, in ``groups``."""
    yield ()
    if count:
        for m in range(min(groups, longest), 1, -1):
            for rest in _pieces_within(groups - m, count - 1, m):
                yield (m, *rest)


def _ways_to_lose_groups(n_groups, averaged):
    """Return ways to lose groups: the lengths of the pieces, and what the file shows.

    In the average of several integrations either one of them lost groups, as after a
    jump, or all lost the same ones, as in a pixel that saturates.

    Returns:
        Lengths of the pieces, one row per way, those with fewest pieces first, and the
        sums of m^3 - m and of m - 1 that the two variances of such a pixel show.
    """
    ways = sorted(_pieces_within(n_groups, _MAX_PIECES, n_groups), key=len)
    rows = [way * averaged for way in ways if way]
    if averaged > 1:
        rows = [(n_groups,) * (averaged - 1) + way for way in ways] + rows
    table = np.zeros((len(rows), max(map(len, rows))), dtype=np.int64)
    for row, way in zip(table, rows, strict=True):
        row[: len(way)] = way
    cubes = np.sum(table**3 - table, axis=1)
    steps = np.sum(np.maximum(table - 1.0, 0), axis=1)
    if averaged > 1:
        # The median rate counts an integration without a slope as zero.
        steps[0] *= averaged / (averaged - 1)
    return table, cubes, steps


def _count_groups(
    slope, var_photon, var_read, good, lossy, n_groups, averaged, group_time_s
):
    """Find the pieces of every ramp from the two variances of the file.

    VAR_RNOISE is 12 r^2 / T^2 over the sum of m^3 - m, with r the read noise of one
    group and T the group time. VAR_POISSON is the median rate over T times the sum of
    m - 1. What stands above the sums is the same in all integrations of a pixel, so one
    integration that kept its groups makes both sums of the others exact. A pixel
    without one is compared with the rest of the array: its read noise with the median,
    and its slope takes the place of the median rate.

    Args:
        slope: Electrons/s, shape (planes, ny, nx).
        var_photon: VAR_POISSON of the slope.
        var_read: VAR_RNOISE of the slope.
        good: Where a plane has a slope.
        lossy: Where it has one and lost groups.
        n_groups: Groups of a whole ramp.
        averaged: Integrations in one plane.
        group_time_s: Time from one group to the next.

    Returns:
        The pieces, (planes, pieces, ny, nx), the read variance of one group, (ny, nx),
        and the gain behind VAR_POISSON over the gain of the slope.
    """
    whole = good & ~lossy
    if not whole.any():
        raise ValueError("no pixel kept all its groups, so nothing says what one loses")
    table, cubes, steps = _ways_to_lose_groups(n_groups, averaged)
    all_cubes = averaged * (n_groups**3 - n_groups)
    all_steps = averaged * (n_groups - 1)

    typical = np.median(var_read[whole]) * all_cubes
    photons = var_photon[whole].sum() * all_steps * group_time_s
    gain_ratio = slope[whole].sum() / photons if photons > 0 else np.nan

    pieces = np.zeros((len(slope), table.shape[1], *slope.shape[1:]), dtype=np.int64)
    pieces[:, :averaged] = np.where(good | ~good.any(axis=0), n_groups, 0)[:, None]
    if lossy.any():
        count = whole.sum(axis=0)
        known = np.broadcast_to(count > 0, good.shape)[lossy]

        def numerator(plane, otherwise):
            own = np.where(whole, plane, 0).sum(axis=0) / np.maximum(count, 1)
            return np.where(known, np.broadcast_to(own, good.shape)[lossy], otherwise)

        # As in the table, the median rate counts a lost integration as zero.
        rate = (slope * good.mean(axis=0))[lossy]
        photon, read = var_photon[lossy], var_read[lossy]
        with np.errstate(all="ignore"):
            seen_cubes = np.log(numerator(var_read * all_cubes, typical) / read)
            top = numerator(var_photon * all_steps, rate / gain_ratio / group_time_s)
            seen_steps = np.log(top / photon)
            spread = np.maximum(2 * np.sqrt(photon + read) / rate, 0.02)
        spread = np.where(known, 0.02, spread)
        silent = ~np.isfinite(seen_steps)
        seen_steps[silent], spread[silent] = 0.0, np.inf
        best, least = np.zeros(len(rate), dtype=np.int64), np.full(len(rate), np.inf)
        for row, (c, s) in enumerate(zip(cubes, steps, strict=True)):
            miss = ((seen_cubes - np.log(c)) / _READ_NOISE_SPREAD) ** 2
            miss += ((seen_steps - np.log(s)) / spread) ** 2
            closer = miss < least
            best, least = np.where(closer, row, best), np.where(closer, miss, least)
        np.moveaxis(pieces, 1, -1)[lossy] = table[best]

    kept = np.sum(pieces**3 - pieces, axis=1)
    slopes = good.sum(axis=0)
    per_group = np.where(good, var_read * kept, 0.0).sum(axis=0) / np.maximum(slopes, 1)
    per_group = np.where(slopes > 0, per_group, typical) * group_time_s**2 / 12
    return pieces, per_group, gain_ratio
