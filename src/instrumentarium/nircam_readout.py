"""NIRCam read timing and calibration of native calints rate images."""

from dataclasses import dataclass
from functools import partial
from statistics import NormalDist

import numpy as np
from chargedup import RampReadout
from optixstuff import FramePlan

__all__ = [
    "NIRCAM_FILTER_SHIFTS_PX",
    "NIRCAM_FULL_WELL_E",
    "NIRCAM_MASK_BASIS_ARCSEC",
    "NIRCAM_MASK_CRPIX",
    "NIRCAM_MASK_V3_IDL_Y_ANGLE_DEG",
    "NIRCAM_READ_PATTERNS",
    "SUB320A335R",
    "NIRCamSubarray",
    "ReadNoiseCalibration",
    "ReadOffsetRms",
    "estimate_read_offsets",
    "ramp_readout",
]


PART_COLUMNS = 16
"""Pixels of a row that share one more offset, for noise that changes along the row."""

NIRCAM_MASK_CRPIX = {
    "NRCA5_MASK335R": (150.2, 174.6),
    "NRCA5_MASK430R": (151.3, 175.2),
    "NRCA5_MASKLWB": (151.7, 176.9),
    "NRCA2_MASK210R": (321.8, 331.5),
}
"""Where the reference point of a coronagraphic aperture is in its subarray, one-based
(column, row), by aperture name: ``XSciRef`` and ``YSciRef`` of the SIAF, PRD
PRDOPSSOC-072. The pipeline writes these numbers to ``CRPIX1`` and ``CRPIX2``. For a
round mask it is the center of the mask. For a bar mask it is the place along the bar
where a target is put, which for the long-wavelength bar depends on the filter."""

NIRCAM_MASK_BASIS_ARCSEC = {
    "NRCA5_MASK335R": ((0.062016, 0.0), (-0.000303, 0.062832)),
    "NRCA5_MASK430R": ((0.062055, 0.0), (-0.000062, 0.062887)),
    "NRCA5_MASKLWB": ((0.062355, 0.0), (0.000432, 0.063081)),
    "NRCA2_MASK210R": ((0.030532, 0.0), (-0.000227, 0.030814)),
}
"""Steps on the sky of one pixel at the reference point of a coronagraphic aperture,
``((a, b), (c, d))`` in arcsec: the rows are x and y of the SIAF ideal frame and the
columns are per pixel along the columns and the rows of the subarray. The linear part
of ``sci_to_idl`` of the SIAF, PRD PRDOPSSOC-072. The pixels are not square. What is
left out, the second-order distortion, is under 0.01 pixel at 1 arcsec and reaches
0.07 pixel in the long channel and 0.16 pixel in the short one at 5 arcsec."""


NIRCAM_MASK_V3_IDL_Y_ANGLE_DEG = {
    "NRCA5_MASK335R": 0.07757957,
    "NRCA5_MASK430R": 0.17713808,
    "NRCA5_MASKLWB": 0.38083964,
    "NRCA2_MASK210R": 0.01874402,
}
"""Angle from V3 to ideal +y in degrees by aperture, SIAF PRDOPSSOC-072
``V3IdlYAngle``. For an exposure use its own ``V3I_YANG`` instead."""


NIRCAM_FILTER_SHIFTS_PX = {
    "short": {
        "F182M": (-0.071, -1.365),
        "F187N": (-0.108, -1.216),
        "F200W": (2.543, 4.119),
        "F210M": (0.0, 0.0),
        "F212N": (0.037, 0.344),
    },
    "long": {
        "F250M": (0.056, -2.038),
        "F300M": (0.086, -0.526),
        "F322W2": (0.198, -0.583),
        "F335M": (0.0, 0.0),
        "F356W": (0.783, -0.159),
        "F360M": (0.204, -0.087),
        "F410M": (0.209, -0.132),
        "F430M": (0.196, -0.182),
        "F444W": (0.177, -0.205),
        "F460M": (0.237, -0.766),
        "F480M": (0.226, -0.899),
    },
}
"""How far a filter moves the mask on the detector from ``CRPIX``, by channel: (column,
row) in pixels of the subarray, against F210M in the short channel and F335M in the long
one. The HISTORY of the PSFMASK reference files in CRDS with the pedigree INFLIGHT, such
as ``jwst_nircam_psfmask_0211.fits``, lists them as found in data of commissioning and
cycle 1. The table ``filter_shifts_jarron`` of spaceKLIP
(https://github.com/spacetelescope/spaceKLIP) has the same numbers to the last digit, so
the two are one measurement. The sign is that of the files: in those of F250M, F444W and
F480M behind MASK335R (0229, 0211, 0236) the hole lies this far from its place in that
of F335M (0253), to 0.001 pixels. The list also gives F277W a shift of zero.
``nircam_frames.nircam_filter_pose`` makes a pose of it."""


NIRCAM_FULL_WELL_E = {"short": 105_750.0, "long": 83_300.0}
"""Electrons that a pixel holds in one ramp, by channel: the "well capacity
(saturation level with superbias subtracted)" in Table 1 of the page *NIRCam Detector
Performance* of the JWST documentation
(https://jwst-docs.stsci.edu/jwst-near-infrared-camera/nircam-instrumentation/nircam-detector-overview/nircam-detector-performance),
which gives +-2,264 and +-1,200 electrons with them. The page does not say where the
record stops being linear, which is earlier."""


@dataclass(frozen=True)
class NIRCamSubarray:
    """Geometry and timing of a native NIRCam subarray.

    Attributes:
        name: SUBARRAY keyword.
        detector: DETECTOR keyword.
        origin: One-based detector pixels (SUBSTRT1, SUBSTRT2).
        shape: Array shape (ny, nx) in the DMS frame.
        fast_axis: Array axis along a readout row, as in ReadOffsetRms.
        n_outputs: Number of amplifier outputs.
        frame_time_s: Time to read a detector frame, in seconds.
        has_reference_pixels: Whether the window includes reference pixels.
        provenance: Pairs naming the source of each fact.
        mask_crpix: Published place of the coronagraphic mask in the subarray, as
            ``CRPIX1`` and ``CRPIX2`` give it, from ``NIRCAM_MASK_CRPIX``. None if
            there is none.
        pixel_basis_arcsec: Published steps on the sky of one pixel there, from
            ``NIRCAM_MASK_BASIS_ARCSEC``. None if there is none.
        v3_idl_y_angle_deg: Angle from V3 to ideal +y in degrees, from
            ``NIRCAM_MASK_V3_IDL_Y_ANGLE_DEG``. None if unknown.
    """

    name: str
    detector: str
    origin: tuple[int, int]
    shape: tuple[int, int]
    fast_axis: int
    n_outputs: int
    frame_time_s: float
    has_reference_pixels: bool
    provenance: tuple[tuple[str, str], ...] = ()
    mask_crpix: tuple[float, float] | None = None
    pixel_basis_arcsec: tuple[tuple[float, float], tuple[float, float]] | None = None
    v3_idl_y_angle_deg: float | None = None


SUB320A335R = NIRCamSubarray(
    name="SUB320A335R",
    detector="NRCALONG",
    origin=(492, 1502),
    shape=(320, 320),
    fast_axis=-1,
    n_outputs=1,
    frame_time_s=1.06904,
    has_reference_pixels=False,
    provenance=(
        ("name", "exposure header SUBARRAY"),
        ("detector", "exposure header DETECTOR"),
        ("origin", "exposure header SUBSTRT1, SUBSTRT2"),
        ("shape", "exposure header SUBSIZE2, SUBSIZE1"),
        ("fast_axis", "exposure header FASTAXIS, DMS columns"),
        ("n_outputs", "exposure header NOUTPUTS"),
        ("frame_time_s", "exposure header TFRAME"),
        ("has_reference_pixels", "window lies inside the H2RG active area"),
        ("mask_crpix", "SIAF PRDOPSSOC-072, aperture NRCA5_MASK335R"),
        ("pixel_basis_arcsec", "SIAF PRDOPSSOC-072, aperture NRCA5_MASK335R"),
        ("v3_idl_y_angle_deg", "SIAF PRDOPSSOC-072, aperture NRCA5_MASK335R"),
    ),
    mask_crpix=NIRCAM_MASK_CRPIX["NRCA5_MASK335R"],
    pixel_basis_arcsec=NIRCAM_MASK_BASIS_ARCSEC["NRCA5_MASK335R"],
    v3_idl_y_angle_deg=NIRCAM_MASK_V3_IDL_Y_ANGLE_DEG["NRCA5_MASK335R"],
)

NIRCAM_READ_PATTERNS = {
    "RAPID": (1, 0),
    "BRIGHT1": (1, 1),
    "BRIGHT2": (2, 0),
    "SHALLOW2": (2, 3),
    "SHALLOW4": (4, 1),
    "MEDIUM2": (2, 8),
    "MEDIUM8": (8, 2),
    "MEDIUMDEEP2": (2, 13),
    "MEDIUMDEEP8": (8, 7),
    "DEEP2": (2, 18),
    "DEEP8": (8, 12),
}
"""NIRCam MULTIACCUM patterns as (NFRAMES, GROUPGAP).

This is the table of the page *NIRCam Detector Readout Patterns* of the JWST
documentation
(https://jwst-docs.stsci.edu/jwst-near-infrared-camera/nircam-instrumentation/nircam-detector-overview/nircam-detector-readout-patterns),
without the patterns of the dispersed Hartmann sensor."""


def ramp_readout(pattern: str, n_groups: int, subarray: NIRCamSubarray) -> RampReadout:
    """Build the group structure of one NIRCam ramp.

    Args:
        pattern: READPATT name.
        n_groups: Number of averaged reads in the slope fit.
        subarray: Window supplying the detector frame time.

    Returns:
        A counts-only readout. Set FramePlan.frame_time_s to
        readout.frames_per_ramp * subarray.frame_time_s. The slope spans
        readout.effective_frames * subarray.frame_time_s seconds.
    """
    if not 0 < subarray.frame_time_s < np.inf:
        raise ValueError("frame_time_s must be finite and positive")
    frames, drops = NIRCAM_READ_PATTERNS[pattern]
    return RampReadout(n_groups, frames, drops)


@dataclass(frozen=True)
class ReadOffsetRms:
    """Standard deviations of the offsets that lines of pixels share in a read.

    Attributes:
        row_rms: Of a row, in electron/s.
        column_rms: Of a column, in electron/s.
        alternating_rms: Of the offset that changes sign from column to column.
        fast_axis: Array axis along a readout row.
        part_rms: Of a part of a row, ``PART_COLUMNS`` pixels long. Slow noise of the
            amplifier (1/f noise) changes along a row, and near pixels share more of it
            than the row as a whole. Without it a law costs much less.
    """

    row_rms: float
    column_rms: float
    alternating_rms: float = 0.0
    fast_axis: int = -1
    part_rms: float = 0.0

    def __post_init__(self):
        """Refuse widths that are negative or not finite."""
        for name in ("row_rms", "column_rms", "alternating_rms", "part_rms"):
            value = float(getattr(self, name))
            if not 0 <= value < np.inf:
                raise ValueError(f"{name} must be finite and not negative")
            object.__setattr__(self, name, value)
        if self.fast_axis not in (-2, -1, 0, 1):
            raise ValueError("fast_axis must be an axis of an image")


@dataclass(frozen=True)
class ReadNoiseCalibration:
    """Noise of one fitted integration at the specified gain and read pattern.

    Attributes:
        offsets: Shared read offset RMS values in electron/s.
        variance_floor: Zero-rate white variance in (electron/s)**2.
        variance_slope: White variance per electron/s, in electron/s.
        rnoise_scale: What times VAR_RNOISE is the read noise: the variance of pixels
            without a source, less the photon noise of the empty sky.
        photon_scale: Diagnostic: ``variance_slope`` over that of photons at this gain.
            It means nothing if no pixel is bright, and NaN is no slope at all.
        gain_e_per_dn: Electrons per data number.
        subarray: Window in the native detector frame.
        read_pattern: READPATT name.
        n_groups: Number of groups per integration.
        product_level: Pipeline product used for calibration.
        provenance: Program, observation, exposures, input units, PHOTMJSR, light of
            the empty sky, whether a flat was taken out, and estimator version.
        level_rms: Standard deviation in electron/s of the offset that all pixels
            of one integration share, beside ``offsets``. None if it was not
            measured.
    """

    offsets: ReadOffsetRms
    variance_floor: float
    variance_slope: float
    rnoise_scale: float
    photon_scale: float
    gain_e_per_dn: float
    subarray: NIRCamSubarray
    read_pattern: str
    n_groups: int
    product_level: str = "calints"
    provenance: tuple[tuple[str, str], ...] = ()
    level_rms: float | None = None


def _dn_scale(exposure):
    """Return the divisor that converts the SCI header unit to DN/s."""
    unit = exposure.get("bunit", "DN/s")
    if unit == "DN/s":
        return 1.0
    if unit != "MJy/sr":
        raise ValueError(f"unsupported BUNIT {unit!r}, expected DN/s or MJy/sr")
    try:
        scale = float(exposure.get("photmjsr"))
    except (TypeError, ValueError) as exc:
        raise ValueError("MJy/sr requires a numeric PHOTMJSR") from exc
    if not 0 < scale < np.inf:
        raise ValueError("PHOTMJSR must be finite and positive")
    return scale


def _relative_flat(flat, shape):
    """Return a flat over its mean, where it says something, and its mean.

    A pixel where it is zero or not finite counts as one, as it does in the pipeline.
    """
    if flat is None:
        return np.ones(shape), np.ones(shape, dtype=bool), 1.0
    flat = np.asarray(flat, dtype=np.float64)
    if flat.shape != tuple(shape):
        raise ValueError(f"expected a flat of shape {tuple(shape)}, got {flat.shape}")
    support = np.isfinite(flat) & (flat > 0)
    mean = flat[support].mean()
    return np.where(support, flat, 1.0) / mean, support, mean


def _pairs(exposures, shape, flat, exclude, sky):
    """Yield finite pair planes in DN units, dropping unpaired integrations.

    They are counts as the detector gave them, before the pipeline divided by its flat.
    The light, summed over both, is that beyond the median of the pixels without a
    source, plus the light ``sky`` of an empty one. The median itself is mostly the
    offset of the frame.
    """
    flat, support, _ = _relative_flat(flat, shape)
    for index, exposure in enumerate(exposures):
        scale = _dn_scale(exposure) / flat
        sci, dq, read = (
            np.asarray(exposure[key]) for key in ("sci", "dq", "var_rnoise")
        )
        if (
            sci.ndim != 3
            or sci.shape[1:] != shape
            or any(plane.shape != sci.shape for plane in (dq, read))
        ):
            raise ValueError(
                f"expected three planes of shape (nints, {shape[0]}, {shape[1]})"
            )
        for start in range(0, len(sci) - 1, 2):
            pair = slice(start, start + 2)
            valid = support & ((dq[pair] & 7) == 0).all(axis=0)
            for plane in (sci, read):
                valid &= np.isfinite(plane[pair]).all(axis=0)
            if not valid.any():
                continue
            science, r = (
                np.where(valid, plane[pair], 0).astype(np.float64)
                for plane in (sci, read)
            )
            a, b = science / scale
            empty = valid & ~exclude
            level = np.median((a + b)[empty]) if empty.any() else 0.0
            light = a + b - level + 2 * sky
            yield index, start, valid, a - b, light, (r / scale**2).sum(0)


def _medians(image, valid, axis):
    """Keep empty lines masked without taking a median of an empty slice."""
    return np.ma.median(np.ma.array(image, mask=~valid), axis=axis).filled(np.nan)


def _share_of_parts(residual, error, used):
    """Sum what pixels of one row have in common, some columns apart.

    The coupling of neighbors reaches one column, so the products begin at two. Their
    mean is the variance of a part times the mean chance to lie in one part, less what
    the median of the row takes away.

    Args:
        residual: Image without the medians of its rows and columns, rows first.
        error: Half of what the noise of a pixel loses to the median of its row.
        used: The pixels that count.

    Returns:
        The sum of the products, and what it is for parts of unit variance.
    """
    lost = PART_COLUMNS / np.maximum(used.sum(axis=1, keepdims=True), 1)
    products = weights = 0.0
    for apart in range(2, PART_COLUMNS // 2 + 1):
        both = used[:, apart:] & used[:, :-apart]
        near = residual[:, apart:] * residual[:, :-apart]
        products += (near + error[:, apart:] + error[:, :-apart])[both].sum()
        weights += ((1 - apart / PART_COLUMNS - lost) * both).sum()
    return np.array([products, weights])


def _photon_slope(ramp, subarray):
    """Return the photon variance of a slope over the rate, in electrons and seconds.

    The weights of the groups are those of a faint pixel, all alike.
    """
    whole = float(ramp.variance_per_electron(FramePlan(1.0, 1))) * ramp.frames_per_ramp
    return whole / (ramp.effective_frames**2 * subarray.frame_time_s)


def _median_variance(density, count):
    """Gaussian sampling variance per line, with empty lines ignored downstream."""
    return (np.pi / 2) * count / np.where(count > 0, density, 1.0) ** 2


def _offsets(image, use):
    """Return the medians of the rows, and those of the columns in two halves.

    The rows are taken off each column by the median of other columns. By that of all
    columns, one or two pixels of each row would be zero, and these pull a column toward
    zero. The noise of the two halves is independent, so their product holds the scatter
    of the columns alone. Both are given from the medians of the rows.

    The halves are blocks of 16 rows in turn, because rows side by side share noise. In
    eight pairs of a real visit the variance of the columns was 3.6e-4 (DN/s)**2 from
    alternate rows, and 3.5e-4 from these blocks and from the upper and the lower half.
    """
    rows = _medians(image, use, 1)
    halves = np.empty((2, image.shape[1]))
    first = np.arange(image.shape[1]) % 4 < 2
    block = np.arange(len(image)) // np.clip(len(image) // 4, 1, 16) % 2
    for mine in (first, ~first):
        others = _medians(image, use & ~mine, 1)
        known = np.isfinite(others)
        flat = image[:, mine] - (others - np.mean((others - rows)[known]))[:, None]
        used = use[:, mine] & known[:, None]
        for half in (0, 1):
            at = block == half
            halves[half, mine] = _medians(flat[at], used[at], 0)
    return rows, halves


def _line_variances(rows, halves, row_error):
    """Split the lines of one pair into rows, columns, alternating and level."""
    rows, row_error = (x[np.isfinite(rows)] for x in (rows, row_error))
    # Columns of one parity from which the same rows were taken.
    place, use = np.arange(halves.shape[1]) % 4, np.isfinite(halves).all(axis=0)
    groups = [halves[:, use & (place == i)] for i in range(4)]
    if rows.size < 2 or min(g.shape[1] for g in groups) == 0 or use.sum() < 5:
        raise ValueError("need two rows, and five columns with each place in four")
    row_var = rows.var(ddof=1) - row_error.mean()
    away = np.hstack([g - g.mean(axis=1, keepdims=True) for g in groups])
    col_var = np.sum(away[0] * away[1]) / (use.sum() - 4)
    # The scatter of the columns with the noise that is left in them.
    seen = np.sum(away.mean(axis=0) ** 2) / (use.sum() - 4)
    means, share = [g.mean() for g in groups], sum(1 / g.shape[1] for g in groups) / 16
    amplitude = (means[0] - means[1] + means[2] - means[3]) / 4
    # The row medians hold what the whole frame shares: the level, the mean of the
    # column offsets and the mean of the row offsets and of their noise. The square of
    # their mean, without what the last two put there, is that of the level. The noise
    # of the columns is that of the same pixels and does not count again.
    common = rows.mean() + sum(means) / 4
    level = common**2 - rows.var(ddof=1) / rows.size - col_var * share
    alternating = amplitude**2 - seen * share
    return (amplitude, common), (row_var, col_var, alternating, level)


def _fit_white(pairs, exclude, fast_axis, iterations, clip_sigma):
    """Refit clipped white variance, retaining only line summaries between passes.

    Args:
        pairs: Function that yields the pairs of ``_pairs`` anew.
        exclude: Pixels with a source.
        fast_axis: Axis of an image along a row.
        iterations: Number of fits.
        clip_sigma: Largest residual that enters, in standard deviations.

    Returns:
        Variance without light, its slope in the light, the medians of the lines, the
        sums of variance, light, VAR_RNOISE and share of the parts of rows over the
        pixels without a source, and the variance of such a part.
    """
    fast = fast_axis % 2
    slow = 1 - fast
    lines = {}
    intercept = slope = 0.0
    for iteration in range(iterations):
        factors, empty, parts = [], np.zeros(4), np.zeros(2)
        for index, start, valid, delta, light, read in pairs():
            offset_mask = valid & ~exclude
            if not offset_mask.any():
                continue
            key = (index, start)
            if iteration == 0:
                rows, halves = _offsets(
                    np.moveaxis(delta, fast, 1), np.moveaxis(offset_mask, fast, 1)
                )
                counts = [offset_mask.sum(axis) for axis in (fast, slow)]
                lines[key] = (rows, halves, counts)
            rows, halves, counts = lines[key]
            columns = np.expand_dims(halves.mean(axis=0), slow)
            residual = delta - np.expand_dims(rows, fast) - columns
            # An empty offset line has no median to subtract from its source pixels.
            valid &= np.isfinite(residual)
            if iteration == 0:
                # A single jump must not set the clipping scale for the first fit.
                sigma = np.median(np.abs(residual[valid])) / NormalDist().inv_cdf(0.75)
            else:
                sigma = np.sqrt(intercept + slope * np.maximum(light, 0))
            keep = valid & (np.abs(residual) <= clip_sigma * sigma)
            y = residual[keep] ** 2
            if iteration or iterations == 1:
                # The single pass has a robust common scale, before any refit.
                sigma = np.broadcast_to(sigma, delta.shape)
                # Subtract median noise everywhere. Only pixels used in the
                # median have covariance sigma / sum(1/sigma) with it.
                indices = np.nonzero(keep)
                in_sample_sigma = np.where(offset_mask[keep], sigma[keep], 0)
                for axis, n in zip((fast, slow), counts, strict=True):
                    line = indices[1 - axis]
                    density = np.where(offset_mask, 1 / sigma, 0).sum(axis)
                    error = _median_variance(density, n)
                    lost = in_sample_sigma / density[line] - error[line] / 2
                    y += 2 * lost
                    if axis == fast:
                        image = np.zeros(delta.shape)
                        image[keep] = lost
                        turned = residual, image, keep & offset_mask
                        parts += _share_of_parts(
                            *(np.moveaxis(each, fast, 1) for each in turned)
                        )
            dark = keep & offset_mask
            # Parts of a row with offsets of their own scatter so much about its mean.
            part = np.expand_dims(1 - PART_COLUMNS / np.maximum(counts[0], 1), fast)
            part = np.broadcast_to(part, dark.shape)
            empty += [y[offset_mask[keep]].sum()] + [
                plane[dark].sum() for plane in (light, read, part)
            ]
            # QR preserves the least-squares problem without stacking a cube of all
            # retained pixels or squaring the design condition number.
            design = np.column_stack((np.ones(y.size), np.maximum(light[keep], 0), y))
            factors.append(np.linalg.qr(design, mode="r"))
        if not factors:
            raise ValueError("no usable integration pairs")
        matrix = np.vstack(factors)
        target = matrix[:, -1]
        fit, _, rank, _ = np.linalg.lstsq(matrix[:, :2], target, rcond=None)
        intercept, slope = fit
        if rank < 2 or slope < 0:
            # A constant scene cannot distinguish a slope from a floor.
            intercept = np.linalg.lstsq(matrix[:, :1], target, rcond=None)[0][0]
            slope = 0.0
        if intercept <= 0:
            raise ValueError("no positive white variance floor in the retained pairs")
    part = max(parts[0] / parts[1], 0.0) if parts[1] > 0 else 0.0
    return intercept, slope, lines, empty, part


def estimate_read_offsets(
    exposures,
    *,
    gain_e_per_dn,
    subarray,
    read_pattern,
    n_groups,
    exclude,
    flat,
    sky_e_per_s,
    kernel,
    iterations=3,
    clip_sigma=6.0,
) -> tuple[ReadNoiseCalibration, dict]:
    """Estimate per-integration noise from adjacent disjoint calints pairs.

    This host-side NumPy data reduction is not differentiable. Pairing restarts
    at each exposure. Bright-source photon noise can dominate the offset
    medians, so they omit the source mask. The static scene cancels in pair
    differences, and the high source rates constrain the Poisson term.
    The fit of the variance against the light therefore uses all usable pixels
    with both offsets measured, including the source.

    **It works on counts before the flat.** Every integration has a random electronic
    offset of the whole frame, up to some electron/s and of either sign, and the
    pipeline divides it by the flat like light. In a difference of two integrations this
    leaves the structure of the flat, which neighboring pixels have in common: with a
    flat of 5.7 percent rms it raised the variance in single pairs by up to 40 percent.

    **The read noise is what the photons of the law leave.** ``read_nircam_frame`` adds
    the photon noise of the light that the model of a fit has. So ``rnoise_scale`` is
    taken from the pixels without a source, less the offsets of the parts of rows and
    the photon noise of their light, which is ``sky_e_per_s`` and what stands above the
    median of these pixels. The frames themselves cannot say how bright the empty sky
    is, because the offset hides it.

    **Near pixels of a row share more than far ones.** In frames of two stars (F444W on
    the long-wavelength detector) pixels up to 16 columns apart shared 4 to 2 percent of
    their noise, and those beyond 64 nothing. An offset for each ``PART_COLUMNS`` pixels
    stands for this. Without it the quoted error of a planet, whose image is wide, was 4
    to 6 percent too small.
    Within each pair, row medians absorb the frame offset, which is what the
    level is measured from. Row scatter is centered and freed of the noise that the
    white law puts into a median. The columns are measured twice, in blocks of rows,
    and their scatter is the mean product of the two, centered for each parity. The
    alternating amplitude is a contrast of the two parity means.
    The first clip uses the median absolute residual. Subsequent fits clip
    against the fitted white law and correct for median noise and covariance
    with pixels used in the medians. A negative slope or rank-deficient rate
    fit is refit at zero slope.

    Args:
        exposures: Sequence of dictionaries with (nints, ny, nx) arrays sci,
            dq (integer flags) and var_rnoise. Missing unit
            metadata defaults to DN/s for SCI and (DN/s)**2 for the variance.
            For SCI header ``bunit="MJy/sr"``, a finite positive ``photmjsr``
            divides SCI and its square divides the variance. Explicit
            ``"DN/s"`` needs no conversion. Other units raise ValueError.
            Optional ``programme``, ``observation`` and ``exposure`` identifiers supply
            provenance. Missing exposure IDs use zero-based sequence indices.
            Varying unit metadata is listed in used exposure order.
        gain_e_per_dn: Electrons per data number.
        subarray: Native window defining the read direction.
        read_pattern: Name of the common NIRCam read pattern.
        n_groups: Number of groups per ramp.
        exclude: Boolean source mask (ny, nx), left out of the medians and of the read
            noise. What is not masked should be close to empty sky.
        flat: The flat that the pipeline divided by, on the subarray, as
            ``nircam_detector`` takes it. None for files without one: a file whose
            ``s_flat`` is ``"COMPLETE"`` is refused then.
        sky_e_per_s: Electrons per second that the model of the fit has in a pixel of
            empty sky, such as its zodiacal light and thermal background. There is no
            default, because 0.1 electron/s more or less moves the quoted error of a
            faint source by 4 to 5 percent. A dark current that is given to
            ``read_nircam_frame`` belongs in it, or its photons count twice.
        kernel: Coupling of neighboring pixels, ``NIRCamHeader.coupling_kernel()`` of
            the detector of the fit. It spreads the photon noise of a pixel, so that a
            recorded one holds the sum of its squares. None for no coupling.
        iterations: Number of clipped white fits, including the initial fit.
        clip_sigma: Maximum absolute standardized residual for white fits.

    The level of an integration is what its pixels share beyond rows and columns:
    the square of the mean of a pair's difference, less what the offsets of its lines
    and their noise put into that mean, averaged over the pairs. It is not centered
    on the other pairs, so a level that is higher in the first integration of every
    exposure counts. A background that all integrations have in common leaves no
    trace in a difference and is not in it.

    Returns:
        Calibration and diagnostics in pair order. Row and column medians, the
        signed alternating amplitude and the level are differences in DN/s in readout
        order. Pixel counts refer to the offset sample. Empty lines have
        zero count and NaN median. Pair indices give the exposure and first
        integration, both zero-based.
    """
    if not 0 < gain_e_per_dn < np.inf:
        raise ValueError("gain_e_per_dn must be finite and positive")
    if iterations < 1 or not 0 < clip_sigma < np.inf:
        raise ValueError("iterations and clip_sigma must be positive")
    exclude = np.asarray(exclude)
    if exclude.shape != subarray.shape or exclude.dtype != np.bool_:
        raise ValueError("exclude must be a boolean mask of the subarray shape")
    if sky_e_per_s is None or not 0 <= sky_e_per_s < np.inf:
        raise ValueError(
            "sky_e_per_s must be the light that the model of the fit has in a pixel of "
            f"empty sky, in electron/s, and not {sky_e_per_s}: its zodiacal light and "
            "thermal background, or 0 if it has none"
        )
    if flat is None and any(e.get("s_flat") == "COMPLETE" for e in exposures):
        raise ValueError("the files were divided by a flat: give it as flat")
    # Counts times the flat over its mean are the light of the mean pixel of the flat.
    gain = gain_e_per_dn * _relative_flat(flat, subarray.shape)[2]
    photon = _photon_slope(ramp_readout(read_pattern, n_groups, subarray), subarray)
    photon *= 1.0 if kernel is None else np.sum(np.square(kernel))
    pairs = partial(
        _pairs, exposures, subarray.shape, flat, exclude, sky_e_per_s / gain
    )
    intercept, slope, lines, (variance, light, read, own), part = _fit_white(
        pairs, exclude, subarray.fast_axis, iterations, clip_sigma
    )
    variances = []
    diagnostics = {
        "pairs": list(lines),
        "row": [],
        "column": [],
        "alternating": [],
        "level": [],
        "row_counts": [],
        "column_counts": [],
        "pixel_counts": [],
    }
    # Revisit each pair with the final noise law, retaining no image stack.
    fast = subarray.fast_axis % 2
    for index, start, valid, _, bright, _ in pairs():
        if (index, start) not in lines:
            continue
        rows, halves, counts = lines[index, start]
        white = intercept + slope * np.maximum(bright, 0)
        inverse = np.where(valid & ~exclude, 1 / np.sqrt(white), 0.0)
        row_error = _median_variance(inverse.sum(fast), counts[0])
        # The median of a row holds the mean of its parts.
        row_error = row_error + part * PART_COLUMNS / np.maximum(counts[0], 1)
        (amplitude, common), estimates = _line_variances(rows, halves, row_error)
        variances.append(estimates)
        diagnostics["row"].append(rows)
        diagnostics["column"].append(halves.mean(axis=0))
        diagnostics["alternating"].append(amplitude)
        diagnostics["level"].append(common)
        diagnostics["row_counts"].append(counts[0])
        diagnostics["column_counts"].append(counts[1])
        diagnostics["pixel_counts"].append(counts[0].sum())

    used = list(dict.fromkeys(i for i, _ in lines))
    metadata = {
        field: ",".join(
            dict.fromkeys(str(exposures[i].get(field, "unknown")) for i in used)
        )
        for field in ("programme", "observation")
    }
    for field, default in (("bunit", "DN/s"), ("photmjsr", "unknown")):
        values = [str(exposures[i].get(field, default)) for i in used]
        metadata[field] = values[0] if len(set(values)) == 1 else ",".join(values)
    provenance = (
        *metadata.items(),
        ("exposures", ",".join(str(exposures[i].get("exposure", i)) for i in used)),
        ("sky_e_per_s", str(float(sky_e_per_s))),
        ("flat", "none" if flat is None else "taken out"),
        ("estimator", "calints-pair-medians-v8"),
    )
    # Both integrations contribute an intercept and an offset draw. The light and
    # VAR_RNOISE already include both integrations.
    rms = gain_e_per_dn * np.sqrt(np.maximum(np.mean(variances, axis=0), 0) / 2)
    calibration = ReadNoiseCalibration(
        offsets=ReadOffsetRms(
            *rms[:3],
            fast_axis=subarray.fast_axis,
            part_rms=float(gain_e_per_dn * np.sqrt(part / 2)),
        ),
        level_rms=float(rms[3]),
        variance_floor=float(intercept * gain_e_per_dn**2 / 2),
        variance_slope=float(slope * gain_e_per_dn),
        rnoise_scale=float((variance - photon / gain * light - part * own) / read),
        photon_scale=float(slope * gain / photon) if slope else np.nan,
        gain_e_per_dn=gain_e_per_dn,
        subarray=subarray,
        read_pattern=read_pattern,
        n_groups=n_groups,
        provenance=provenance,
    )
    return calibration, {
        name: np.asarray(values) for name, values in diagnostics.items()
    }
