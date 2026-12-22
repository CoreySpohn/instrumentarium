"""NIRCam frames of the JWST pipeline: electrons, the detector and the noise.

A slope image of the pipeline (``rateints`` or ``calints``) becomes what a fit compares:
an ``Exposure`` that says how it was read, and a ``Frame`` in electrons. The page
*Instrument builders* of the documentation has the chain of units, the law of the noise
and the sources of both.
"""

from collections.abc import Iterable, Mapping
from typing import Any

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from chargedup.integration import IntegratingDetector
from coronagraphoto.exposure import Exposure, Frame
from hwoutils.constants import rad2arcsec
from hwoutils.leaves import as_float_leaf
from hwoutils.status import REGISTER, REJECTED
from jaxtyping import Array, ArrayLike
from optixstuff import FramePlan, Pointing
from packaging.version import Version
from priorities import GridNoise, ReadOffsets

from instrumentarium.nircam_flags import NIRCAM_FLAGS, NIRCAM_UNKNOWN_FLAGS
from instrumentarium.nircam_observation import NIRCamHeader, _detector
from instrumentarium.nircam_readout import (
    NIRCAM_READ_PATTERNS,
    NIRCamSubarray,
    ReadNoiseCalibration,
    _dn_scale,
)

__all__ = [
    "SlopeNoise",
    "nircam_detector",
    "open_nircam_file",
    "read_nircam_frame",
]

# A reason that the register does not name yet leaves no mark, rather than a bit that
# means something else.
_WORDS = {bit.name: bit.word for bit in REGISTER}
GROUPS_LEFT_OUT = _WORDS.get("GROUPS_LEFT_OUT", 0)
"""The slope of a pixel leaves out a part of its ramps, and its noise says so."""
SUSPECT = _WORDS.get("SUSPECT", 0)
"""The archive flags a pixel without rejecting it, or its lost groups are a guess."""

_LOSES_GROUPS = ("SATURATED", "JUMP_DET", "AD_FLOOR", "CHARGELOSS")

# Exponent of the weights |group - middle|^P of a slope, against the signal to noise of
# the difference between the last and the first group of the piece.
_POWERS = (0.0, 0.4, 1.0, 3.0, 6.0, 10.0)
_POWER_STARTS_AT = (5.0, 10.0, 20.0, 50.0, 100.0)

# A ramp in more pieces than this is matched to the nearest one with fewer.
_MAX_PIECES = 3
_READ_NOISE_SPREAD = 0.2  # tol: statistical, relative spread of read variance by pixel
_SAME = 1e-3  # tol: algorithm, relative, two variances of one pixel in 32 bits


def open_nircam_file(path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Read the arrays and the header values of a slope image.

    Args:
        path: A ``rateints`` or ``calints`` file.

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
    """Build the detector whose reading is the mean of a frame.

    It holds what one array has whatever is observed: pixels, diffusion, coupling, gain
    and flat. Read noise and lost groups differ between frames, so the noise comes from
    the exposure. ``variance`` of this detector is photon noise alone.
    The dark current is zero, because the pipeline has subtracted it.

    Args:
        calibration: Pixel area, gain, coupling and diffusion.
        subarray: Size of the array and the time of one frame. One frame is reset, and
            no light collected, between two integrations.
        flat: The flat that the pipeline divided by, on the subarray. Pixels where it is
            zero or not finite count as one, as in the pipeline. The mean of the others
            goes into the gain. Without a flat, a file that the pipeline divided by one
            gives the right light, and photon noise that is off by the flat's departure
            from one.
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
        flat, gain = np.where(support, flat, 1.0) / mean, gain * mean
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


class SlopeNoise(eqx.Module):
    """How the slopes of one frame scatter around the light that made them.

    It names nothing, so a compiled function of it serves every frame of one shape.
    Arrays with the axes (y, x) lie on ``detector.charge_grid``.

    Attributes:
        pieces: Groups in each unbroken piece of the ramps, 0 for none, integers of
            shape (integrations, pieces, y, x). A pixel without a slope counts as
            unbroken, because its charge still reaches its neighbors.
        read_variance_e2: Variance of the read noise of one group, (y, x).
        dark_e_per_s: Dark current that the pipeline subtracted.
        offsets_e_per_s: Standard deviations, in the slope of one unbroken ramp of a
            faint pixel, of the offsets of a row, of a column and of the alternating
            pattern. Or None.
        group_time_s: Time from one group to the next.
        photon_factors: Photon variance of a slope times the group time, over the rate,
            by groups in the piece and by power of the weights, (n_groups + 1, 6).
        read_factors: Read variance of a slope times the group time squared, over that
            of one group, same shape.
        photons_share_pieces: Whether the pipeline weighted the pieces of a ramp by
            their photon noise too, as it did before version 3.0.0.
    """

    pieces: Array
    read_variance_e2: Array
    dark_e_per_s: Array
    offsets_e_per_s: Array | None
    group_time_s: Array
    photon_factors: Array
    read_factors: Array
    photons_share_pieces: bool = eqx.field(static=True)

    def __call__(
        self,
        detector: IntegratingDetector,
        charge_e: Array,
        plan: FramePlan,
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
        pixel that lost nothing. Two pixels of a line that lost different integrations
        are given the covariance of two whole ones, where the truth is a part of it, or
        none if they have no integration in common.

        Args:
            detector: The detector that the frame was read with. A fit may have moved
                its values.
            charge_e: Electrons that light leaves in each pixel in the time of the plan,
                before coupling: the result of ``detector.gather``, all sources added.
            plan: The plan of the exposure.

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
        after = (read * spread)[window] * groups**2
        offsets = None
        if self.offsets_e_per_s is not None:
            # One set of offsets stands for the average of those of all integrations.
            shared = 1 / len(self.pieces)
            widths = self.offsets_e_per_s * time_s
            # Any weights that give a slope overlap with the even ones by the square of
            # the even ones. What a pixel takes up beyond that is its own.
            own = spread[window] / self.read_factors[-1, 0]
            after = after + (own - shared) * jnp.sum(widths**2)
            offsets = ReadOffsets(*(widths * jnp.sqrt(shared))[:, None])
        return GridNoise(
            (charge * photon * groups)[None],
            after[None],
            None if ipc is None else ipc.kernel,
            offsets,
        )


class _ReadExposure(Exposure):
    """An exposure that says how it was read, until ``Exposure`` has the field."""

    noise: SlopeNoise

    def __init__(self, identity, *, noise, **fields):
        super().__init__(identity, **fields)
        self.noise = noise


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
    calibration: NIRCamHeader,
    subarray: NIRCamSubarray,
    *,
    identity: str,
    target: str,
    instrument: str,
    offsets: ReadNoiseCalibration | None = None,
    read_variance_scale: float = 1.0,
    read_noise_dn: ArrayLike | None = None,
    dark_e_per_s: float = 0.0,
    pointing_offset_mas: ArrayLike | None = None,
    settings: Iterable[str] = (),
    unknown_flags: Iterable[str] = NIRCAM_UNKNOWN_FLAGS,
) -> tuple[Exposure, Frame]:
    """Turn a slope image of the pipeline into electrons with their noise.

    The integrations are averaged here, with the weights that the pipeline gives them in
    its own average, one over VAR_RNOISE. A file that holds the average of several is
    refused: it does not say which of them lost groups. So is one whose times, shape or
    names in the header are not those of the detector.

    Args:
        planes: ``sci``, ``dq``, ``var_poisson`` and ``var_rnoise`` of the whole
            subarray, of shape (integration, ny, nx), or (ny, nx) if there is only one.
        header: Values by FITS keyword, of both the primary and the SCI header.
        detector: From ``nircam_detector``. Its window says which pixels to keep. A file
            that was not divided by a flat needs a detector that has one.
        calibration: What the detector was built from. It holds the gain without the
            mean of the flat.
        subarray: What the detector was built from. It holds the names.
        identity: Name of the exposure.
        target: Name of the target in the sky.
        instrument: Name of the instrument in the observatory.
        offsets: Read offsets from ``estimate_read_offsets``, for this subarray, read
            pattern and number of groups. None leaves them out.
        read_variance_scale: Factor on VAR_RNOISE. The pipeline takes that from
            differences of two frames, in which the offsets of the lines count too. So
            with ``offsets`` give the ``rnoise_scale`` of the same calibration, or the
            offsets are in the noise twice.
        read_noise_dn: Image of the read noise reference file that the header names in
            R_READNO, cut to the subarray: the noise between two reads, in counts. It
            tells the pieces of a pixel that kept all groups in no integration, such as
            one that saturates. Without it such a pixel is marked ``SUSPECT``.
        dark_e_per_s: Dark current that the pipeline subtracted. Its photon noise stays
            in the frame.
        pointing_offset_mas: Where the star was placed relative to the mask, (x, y).
            None is the center, and is refused if the header has a dither.
        settings: Settings of the observatory that hold during the exposure.
        unknown_flags: Names in ``NIRCAM_FLAGS`` that make a value unknown.

    Returns:
        The exposure and the frame. ``exposure.noise(detector, charge_e, plan)`` gives
        the ``GridNoise`` of the frame for a given light and the plan of the exposure.
    """
    from astropy.time import Time

    n_groups, n_integrations = int(header["NGROUPS"]), int(header["NINTS"])
    n_frames, step, group_time_s, frame_time_s = _timing(header, detector, subarray)
    if not 0 < read_variance_scale < np.inf:
        raise ValueError("read_variance_scale must be positive")
    if n_groups < 2:
        raise ValueError("a ramp of one group has no slope")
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
    window = _window(detector)

    photon_factors, read_factors = _slope_factors(n_groups, n_frames, step)
    noise = SlopeNoise(
        pieces=jnp.asarray(_cut(pieces, detector)),
        read_variance_e2=as_float_leaf(read_variance_scale * _cut(read, detector)),
        dark_e_per_s=as_float_leaf(dark_e_per_s),
        offsets_e_per_s=None
        if offsets is None
        else _widths(offsets, header, detector, subarray),
        group_time_s=as_float_leaf(group_time_s),
        photon_factors=as_float_leaf(photon_factors),
        read_factors=as_float_leaf(read_factors),
        photons_share_pieces=Version(str(header["CAL_VER"])).release < (3,),
    )
    exposure = _ReadExposure(
        identity,
        target=target,
        instrument=instrument,
        start=Time(float(header["EXPSTART"]), format="mjd", scale="utc"),
        start_rounded_to_s=1e-3,
        pointing=Pointing(
            float(header["ROLL_REF"]) + float(header["V3I_YANG"]), pointing_offset_mas
        ),
        plan=plan,
        settings=settings,
        noise=noise,
    )
    frame = Frame(
        identity,
        _cut(np.where(recorded, data, np.nan), detector)[window],
        _cut(words, detector)[window],
    )
    return exposure, frame


def _timing(header, detector, subarray):
    """Return the timing of a group, if the file is one of this detector."""
    for key, ours in (("SUBARRAY", subarray.name), ("DETECTOR", subarray.detector)):
        if header.get(key, ours) != ours:
            raise ValueError(f"{key} is {header[key]} and the detector is {ours}")
    n_frames, gap = pattern = int(header["NFRAMES"]), int(header["GROUPGAP"])
    known = NIRCAM_READ_PATTERNS.get(header["READPATT"], pattern)
    if n_frames < 1 or gap < 0 or pattern != known:
        raise ValueError(f"{header['READPATT']} cannot be {pattern} frames and gap")
    frame_time_s, ours = float(header["TFRAME"]), float(detector.hardware.read_time_s)
    if not np.isclose(frame_time_s, ours, rtol=1e-3, atol=0):
        raise ValueError(f"TFRAME is {frame_time_s} s and the detector takes {ours} s")
    step, group_time_s = n_frames + gap, float(header["TGROUP"])
    if not np.isclose(group_time_s, step * frame_time_s, rtol=1e-3, atol=0):
        raise ValueError(f"TGROUP is {group_time_s} s and not {step} frames")
    return n_frames, step, group_time_s, frame_time_s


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
    unit = {"bunit": header["BUNIT"], "photmjsr": header.get("PHOTMJSR")}
    if header.get("S_FLAT") != "COMPLETE":
        # The detector applies its flat to the light, and here the file already has it.
        if hardware.flat is None:
            raise ValueError("the file still has its flat: give the detector one too")
        scale = calibration.gain_e_per_dn / _dn_scale(unit)
    else:
        flat = 1.0 if hardware.flat is None else np.asarray(hardware.flat)
        scale = np.asarray(hardware.gain_e_per_dn) * flat / _dn_scale(unit)
    arrays = (
        slope * scale,
        dq,
        var_photon * scale**2,
        var_read * scale**2,
    )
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


def _widths(calibration, header, detector, subarray):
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


def _ways_to_lose_groups(n_groups):
    """Return the ways to cut a ramp, and what the file shows of each.

    Returns:
        Lengths of the pieces, one row per way, those with fewest pieces first, and the
        sums of m^3 - m and of m - 1 behind the two variances.
    """
    ways = sorted(_pieces_within(n_groups, _MAX_PIECES, n_groups), key=len)[1:]
    table = np.array([way + (0,) * (_MAX_PIECES - len(way)) for way in ways])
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

    Args:
        slope: Electrons/s, shape (integrations, ny, nx).
        var_photon: VAR_POISSON of the slope.
        var_read: VAR_RNOISE of the slope.
        good: Where an integration has a slope.
        lossy: Where it has one and lost groups.
        n_groups: Groups of a whole ramp.
        group_time_s: Time from one group to the next.
        read_e2: Read variance of one group by the reference file, (ny, nx), or None.

    Returns:
        The pieces, (integrations, pieces, ny, nx), the read variance of one group,
        (ny, nx), and where not exactly one way to lose groups explains the file.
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
        lit = whole & (var_photon > 0) & np.isfinite(var_photon)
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
