"""NIRCam read timing and calibration of native calints rate images."""

from dataclasses import dataclass
from statistics import NormalDist

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import optixstuff as ox
from chargedup import OffsetNoiseDetector, RampReadout, ReadOffsets
from hwoutils.constants import rad2arcsec
from hwoutils.leaves import as_float_leaf
from hwoutils.precision import host_build
from hwoutils.provenance import build_stamps, stamp_tree

from instrumentarium.nircam_observation import NRCALONG_F444W_MASK335R_HEADER

__all__ = [
    "NIRCAM_FILTER_SHIFTS_PX",
    "NIRCAM_MASK_BASIS_ARCSEC",
    "NIRCAM_MASK_CRPIX",
    "NIRCAM_READ_PATTERNS",
    "SUB320A335R",
    "NIRCamSubarray",
    "ReadNoiseCalibration",
    "estimate_read_offsets",
    "nircam_offset_detector",
    "ramp_readout",
    "validate_read_offsets",
]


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
one. The table ``filter_shifts_jarron`` of spaceKLIP
(https://github.com/spacetelescope/spaceKLIP), which adds it to the reference position
of the SIAF in ``update_nircam_centers``. It is the only source, and nothing confirms
its sign or its values. ``nircam_frames.nircam_filter_pose`` makes a pose of it."""


@dataclass(frozen=True)
class NIRCamSubarray:
    """Geometry and timing of a native NIRCam subarray.

    Attributes:
        name: SUBARRAY keyword.
        detector: DETECTOR keyword.
        origin: One-based detector pixels (SUBSTRT1, SUBSTRT2).
        shape: Array shape (ny, nx) in the DMS frame.
        fast_axis: Array axis along a readout row, as in ReadOffsets.
        n_outputs: Number of amplifier outputs.
        frame_time_s: Time to read a detector frame, in seconds.
        has_reference_pixels: Whether the window includes reference pixels.
        provenance: Pairs naming the source of each fact.
        mask_crpix: Published place of the coronagraphic mask in the subarray, as
            ``CRPIX1`` and ``CRPIX2`` give it, from ``NIRCAM_MASK_CRPIX``. None if
            there is none.
        pixel_basis_arcsec: Published steps on the sky of one pixel there, from
            ``NIRCAM_MASK_BASIS_ARCSEC``. None if there is none.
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
    ),
    mask_crpix=NIRCAM_MASK_CRPIX["NRCA5_MASK335R"],
    pixel_basis_arcsec=NIRCAM_MASK_BASIS_ARCSEC["NRCA5_MASK335R"],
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
"""NIRCam MULTIACCUM patterns as (NFRAMES, GROUPGAP): the table of the page *NIRCam
Detector Readout Patterns* of the JWST documentation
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
class ReadNoiseCalibration:
    """Noise of one fitted integration at the specified gain and read pattern.

    Attributes:
        offsets: Shared read offset RMS values in electron/s.
        variance_floor: Zero-rate white variance in (electron/s)**2.
        variance_slope: White variance per electron/s, in electron/s.
        rnoise_scale: Diagnostic multiplier of VAR_RNOISE.
        poisson_scale: Diagnostic multiplier of VAR_POISSON.
        gain_e_per_dn: Electrons per data number.
        subarray: Window in the native detector frame.
        read_pattern: READPATT name.
        n_groups: Number of groups per integration.
        product_level: Pipeline product used for calibration.
        provenance: Program, observation, exposures, input units, PHOTMJSR
            and estimator version.
        level_rms: Standard deviation in electron/s of the offset that all pixels
            of one integration share, beside ``offsets``. None if it was not
            measured.
    """

    offsets: ReadOffsets
    variance_floor: float
    variance_slope: float
    rnoise_scale: float
    poisson_scale: float
    gain_e_per_dn: float
    subarray: NIRCamSubarray
    read_pattern: str
    n_groups: int
    product_level: str = "calints"
    provenance: tuple[tuple[str, str], ...] = ()
    level_rms: float | None = None


NIRCAM_READ_NOISE: dict[tuple[str, str, str, str], ReadNoiseCalibration] = {}
"""Add entries only with a validation report, keyed by detector, subarray name,
read pattern and product level.
"""


def nircam_offset_detector(
    calibration: ReadNoiseCalibration, *, header=NRCALONG_F444W_MASK335R_HEADER
) -> OffsetNoiseDetector:
    """Build a unit-QE chargedup detector for a calibrated rate image.

    Args:
        calibration: Per-integration noise and the gain used to measure it.
        header: Supplies the nominal pixel area and surface brightness conversion.
            The calibration gain takes precedence over the nominal header gain.

    Returns:
        A detector stamped with the same conversion as a ZeroPoint built
        from the header PHOTMJSR and calibration gain.
    """
    subarray = calibration.subarray
    if calibration.offsets.fast_axis % 2 != subarray.fast_axis % 2:
        raise ValueError("offsets and subarray disagree on fast_axis")
    gain = calibration.gain_e_per_dn
    if not 0 < gain < np.inf:
        raise ValueError("gain_e_per_dn must be finite and positive")
    conversion = as_float_leaf(header.photmjsr) / as_float_leaf(gain)
    return OffsetNoiseDetector(
        pixel_scale_arcsec=rad2arcsec * np.sqrt(header.pixar_sr),
        shape=subarray.shape,
        variance_floor=calibration.variance_floor,
        variance_slope=calibration.variance_slope,
        offsets=calibration.offsets,
        readout_pattern=calibration.read_pattern,
        product_level=calibration.product_level,
        built_at=build_stamps(
            zero_point_conversion=stamp_tree(
                (header.bunit, conversion), label="conversion"
            ),
            detector=subarray.detector,
            subarray=subarray.name,
            n_groups=calibration.n_groups,
            provenance=calibration.provenance,
        ),
    )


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


def _pairs(exposures, shape):
    """Yield finite pair planes in DN units, dropping unpaired integrations."""
    for index, exposure in enumerate(exposures):
        scale = _dn_scale(exposure)
        sci, dq, read, poisson = (
            np.asarray(exposure[key])
            for key in ("sci", "dq", "var_rnoise", "var_poisson")
        )
        if (
            sci.ndim != 3
            or sci.shape[1:] != shape
            or any(plane.shape != sci.shape for plane in (dq, read, poisson))
        ):
            raise ValueError(
                f"expected four planes of shape (nints, {shape[0]}, {shape[1]})"
            )
        for start in range(0, len(sci) - 1, 2):
            pair = slice(start, start + 2)
            valid = ((dq[pair] & 7) == 0).all(axis=0)
            for plane in (sci, read, poisson):
                valid &= np.isfinite(plane[pair]).all(axis=0)
            if not valid.any():
                continue
            science, r, p = (
                np.where(valid, plane[pair], 0).astype(np.float64)
                for plane in (sci, read, poisson)
            )
            if scale != 1:
                science /= scale
                r /= scale**2
                p /= scale**2
            a, b = science
            rate = np.maximum(a, 0) + np.maximum(b, 0)
            yield index, start, valid, a - b, rate, r.sum(0), p.sum(0)


def _medians(image, valid, axis):
    """Keep empty lines masked without taking a median of an empty slice."""
    return np.ma.median(np.ma.array(image, mask=~valid), axis=axis).filled(np.nan)


def _median_variance(intercept, slope, mean_rate, count):
    """Gaussian sampling variance per line, with empty lines ignored downstream."""
    return (np.pi / 2) * (intercept + slope * mean_rate) / np.maximum(count, 1)


def _line_variances(rows, columns, row_error, column_error):
    """Split the lines of one pair into rows, columns, alternating and level."""
    row_use = np.isfinite(rows)
    even = np.arange(len(columns)) % 2 == 0
    groups = [np.isfinite(columns) & parity for parity in (even, ~even)]
    if row_use.sum() < 2 or min(g.sum() for g in groups) == 0:
        raise ValueError("need two rows and both column parities per pair")
    if np.isfinite(columns).sum() < 3:
        raise ValueError("need at least three usable columns per pair")
    row_var = rows[row_use].var(ddof=1) - row_error[row_use].mean()
    # Removing the common level and alternating amplitude costs one fitted
    # mean per parity. Each column contributes 1 - 1/n to the residual trace.
    means = [columns[g].mean() for g in groups]
    amplitude = (means[0] - means[1]) / 2
    scatter = 0.0
    for g, mean in zip(groups, means, strict=True):
        scatter += np.sum((columns[g] - mean) ** 2)
        scatter -= (g.sum() - 1) * column_error[g].mean()
    col_var = scatter / (np.isfinite(columns).sum() - 2)
    amplitude_error = (
        sum((col_var + column_error[g].mean()) / g.sum() for g in groups) / 4
    )
    # The row medians hold what the whole frame shares: the level, the mean of the
    # column offsets and the mean of the row offsets and of their noise. The square of
    # their mean, without what the last two put there, is that of the level.
    common = rows[row_use].mean() + columns[np.isfinite(columns)].mean()
    spread = rows[row_use].var(ddof=1) / row_use.sum()
    spread += col_var / np.isfinite(columns).sum()
    level = common**2 - spread
    alternating = amplitude**2 - amplitude_error
    return (amplitude, common), (row_var, col_var, alternating, level)


def _fit_white(exposures, subarray, exclude, iterations, clip_sigma):
    """Refit clipped white variance, retaining only line summaries between passes."""
    fast = subarray.fast_axis % 2
    slow = 1 - fast
    lines = {}
    intercept = slope = 0.0
    for iteration in range(iterations):
        factors = []
        for index, start, valid, delta, rate, read, poisson in _pairs(
            exposures, subarray.shape
        ):
            offset_mask = valid & ~exclude
            if not offset_mask.any():
                continue
            key = (index, start)
            if iteration == 0:
                rows = _medians(delta, offset_mask, fast)
                columns = _medians(
                    delta - np.expand_dims(rows, fast), offset_mask, slow
                )
                counts = [offset_mask.sum(axis) for axis in (fast, slow)]
                means = [
                    np.where(offset_mask, rate, 0).sum(axis) / np.maximum(n, 1)
                    for axis, n in zip((fast, slow), counts, strict=True)
                ]
                lines[key] = (rows, columns, counts, means)
            rows, columns, counts, means = lines[key]
            residual = (
                delta - np.expand_dims(rows, fast) - np.expand_dims(columns, slow)
            )
            # An empty offset line has no median to subtract from its source pixels.
            valid &= np.isfinite(residual)
            if iteration == 0:
                # A single jump must not set the clipping scale for the first fit.
                sigma = np.median(np.abs(residual[valid])) / NormalDist().inv_cdf(0.75)
            else:
                sigma = np.sqrt(intercept + slope * rate)
            keep = valid & (np.abs(residual) <= clip_sigma * sigma)
            y = residual[keep] ** 2
            if iteration:
                # Subtract median noise everywhere. Only pixels used in the
                # median have covariance sigma / sum(1/sigma) with it.
                indices = np.nonzero(keep)
                in_sample_sigma = np.where(offset_mask[keep], sigma[keep], 0)
                for axis, n, mean in zip((fast, slow), counts, means, strict=True):
                    line = indices[1 - axis]
                    density = np.where(offset_mask, 1 / sigma, 0).sum(axis)
                    error = _median_variance(intercept, slope, mean, n)
                    y += 2 * in_sample_sigma / density[line] - error[line]
            # QR preserves both least-squares problems without stacking a cube
            # of all retained pixels or squaring the design condition number.
            design = np.column_stack(
                (np.ones(y.size), rate[keep], read[keep], poisson[keep], y)
            )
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
    scales = np.linalg.lstsq(matrix[:, 2:4], target, rcond=None)[0]
    return intercept, slope, scales, lines


def estimate_read_offsets(
    exposures,
    *,
    gain_e_per_dn,
    subarray,
    read_pattern,
    n_groups,
    exclude,
    iterations=3,
    clip_sigma=6.0,
) -> tuple[ReadNoiseCalibration, dict]:
    """Estimate per-integration noise from adjacent disjoint calints pairs.

    This host-side NumPy data reduction is not differentiable. Pairing restarts
    at each exposure. Bright-source photon noise can dominate the offset
    medians, so they omit the source mask. The static scene cancels in pair
    differences, and the high source rates constrain the Poisson term.
    Both the rate and pipeline-plane fits therefore use all usable pixels
    with both offsets measured, including the source. Each nonnegative SCI
    contributes separately to the white variance predictor.
    Within each pair, row medians absorb the frame offset, which is what the
    level is measured from. Row scatter is centered, column scatter is
    centered separately for each parity and
    the alternating amplitude is a contrast of those two parity means.
    The first clip uses the median absolute residual. Subsequent fits clip
    against the fitted white law and correct for median noise and covariance
    with pixels used in the medians. A negative slope or rank-deficient rate
    fit is refit at zero slope. Pipeline scales are unconstrained diagnostics.

    Args:
        exposures: Sequence of dictionaries with (nints, ny, nx) arrays sci,
            dq (integer flags), var_rnoise and var_poisson. Missing unit
            metadata defaults to DN/s for SCI and (DN/s)**2 for variances.
            For SCI header ``bunit="MJy/sr"``, a finite positive ``photmjsr``
            divides SCI and its square divides both variance planes. Explicit
            ``"DN/s"`` needs no conversion. Other units raise ValueError.
            Optional ``programme``, ``observation`` and ``exposure`` identifiers supply
            provenance. Missing exposure IDs use zero-based sequence indices.
            Varying unit metadata is listed in used exposure order.
        gain_e_per_dn: Electrons per data number.
        subarray: Native window defining the read direction.
        read_pattern: Name of the common NIRCam read pattern.
        n_groups: Number of groups per ramp.
        exclude: Boolean source mask (ny, nx) omitted only from offset medians.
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
    ramp_readout(read_pattern, n_groups, subarray)
    intercept, slope, scales, lines = _fit_white(
        exposures, subarray, exclude, iterations, clip_sigma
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
    for rows, columns, counts, means in lines.values():
        row_error, column_error = (
            _median_variance(intercept, slope, mean, n)
            for mean, n in zip(means, counts, strict=True)
        )
        (amplitude, common), estimates = _line_variances(
            rows, columns, row_error, column_error
        )
        variances.append(estimates)
        diagnostics["row"].append(rows)
        diagnostics["column"].append(columns)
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
        ("estimator", "calints-pair-medians-v4"),
    )
    # Both integrations contribute an intercept and an offset draw. The rate
    # predictor and pipeline planes already include both integrations.
    rms = gain_e_per_dn * np.sqrt(np.maximum(np.mean(variances, axis=0), 0) / 2)
    calibration = ReadNoiseCalibration(
        offsets=ReadOffsets(*rms[:3], fast_axis=subarray.fast_axis),
        level_rms=float(rms[3]),
        variance_floor=float(intercept * gain_e_per_dn**2 / 2),
        variance_slope=float(slope * gain_e_per_dn),
        rnoise_scale=float(scales[0]),
        poisson_scale=float(scales[1]),
        gain_e_per_dn=gain_e_per_dn,
        subarray=subarray,
        read_pattern=read_pattern,
        n_groups=n_groups,
        provenance=provenance,
    )
    return calibration, {
        name: np.asarray(values) for name, values in diagnostics.items()
    }


@eqx.filter_jit
def _whiten_pair(detector, plan, valid, residual, rate):
    """Whiten the normalized contrast and a constant at the same covariance."""
    # Band-integrated rates only. The nominal F444W wavelength labels the
    # single plane and plays no part in the noise model.
    bands = (ox.Band(4440, 4440),)
    rates = ox.Rates(bands, "electron", planet=rate[None])
    contrast = ox.Observation(
        observed=residual[None],
        valid=valid[None],
        variance=None,
        plan=plan,
        observable=detector.observable,
        variance_source="model",
        built_at=detector.built_at,
        bands=bands,
    )
    data = detector.whiten(contrast, residual[None], rates)[0]
    constant = detector.whiten(contrast, jnp.ones_like(residual[None]), rates)[0]
    return data, constant, detector.status(contrast, rates)


def _validate_half(exposures, calibration, center, radial_bins):
    """Profile one frame level per held-out pair at fixed noise calibration."""
    detector = nircam_offset_detector(calibration)
    subarray = calibration.subarray
    gain = calibration.gain_e_per_dn
    frames, drops = NIRCAM_READ_PATTERNS[calibration.read_pattern]
    plan = ox.RampPlan(
        (frames + drops) * subarray.frame_time_s, int(calibration.n_groups), 1
    )
    y, x = np.indices(subarray.shape)
    radius = np.hypot(x - center[0], y - center[1])
    chi2 = np.zeros(len(radial_bins) - 1)
    dof = np.zeros_like(chi2)
    total_dof = 0
    frame_offsets = []
    rows, columns = [], []
    fast = subarray.fast_axis % 2
    for _, _, valid, delta, rate, _, _ in _pairs(exposures, subarray.shape):
        # Var((a-b)/sqrt(2)) is the single-integration covariance at
        # the mean of the two clipped rates, since the white law is affine.
        whitened, constant, status = _whiten_pair(
            detector,
            plan,
            jnp.asarray(valid),
            jnp.asarray(delta * (gain / np.sqrt(2))),
            jnp.asarray(rate * (gain / 2)),
        )
        if int(status):
            raise ValueError(f"invalid pair covariance, detector status {int(status)}")
        # In whitened coordinates GLS is projection onto W 1. The diagonal
        # of the residual projector apportions the lost degree across bins.
        data = np.asarray(whitened)
        template = np.asarray(constant)
        norm2 = np.sum(template**2)
        level = np.sum(template * data) / norm2
        frame_offsets.append(float(level * np.sqrt(2)))
        z = data - level * template
        total_dof += int(valid.sum()) - 1
        leverage = template[valid] ** 2 / norm2
        dof += np.histogram(radius[valid], bins=radial_bins, weights=1 - leverage)[0]
        chi2 += np.histogram(radius[valid], bins=radial_bins, weights=z[valid] ** 2)[0]
        for axis, values in ((fast, rows), (1 - fast, columns)):
            n = valid.sum(axis)
            values.extend(z.sum(axis)[n > 0] / np.sqrt(n[n > 0]))
    if min(len(rows), len(columns)) < 2:
        raise ValueError("too few usable held-out lines")
    return {
        "chi2_per_dof": [
            float(c / n) if n else None for c, n in zip(chi2, dof, strict=True)
        ],
        "dof": dof.tolist(),
        "total_dof": total_dof,
        "frame_offsets_e_per_s": frame_offsets,
        "row_mean_variance": float(np.var(rows, ddof=1)),
        "column_mean_variance": float(np.var(columns, ddof=1)),
    }


def validate_read_offsets(
    exposures, calibration_fn, *, center, radial_bins, **calibration_kwargs
) -> dict:
    """Check the fitted law on disjoint exposures in both directions.

    Args:
        exposures: Sequence as for estimate_read_offsets.
        calibration_fn: Called on each training half. Returns a calibration
            or the (calibration, diagnostics) pair from estimate_read_offsets.
        center: Zero-based (x, y) in the native array.
        radial_bins: Increasing finite radial bin edges in pixels.
        **calibration_kwargs: Passed to calibration_fn, including any source
            mask. Validation includes all usable pixels, even inside that mask.

    Returns:
        A JSON-ready report keyed by the training parity. Each held-out
        difference has one constant fitted by generalized least squares
        using the same mask and whitener. ``frame_offsets_e_per_s`` gives
        those first-minus-second levels in pair order. ``total_dof`` counts
        all usable pixels less one per pair, including pixels outside the
        bins. Each radial ``dof`` subtracts that bin's share of the squared
        normalized whitened constant. Bins with no residual degrees of
        freedom report null chi2/dof. Row and column means of the profiled
        residuals are scaled by the square root of their usable count.
    """
    edges = np.asarray(radial_bins, dtype=np.float64)
    if (
        edges.ndim != 1
        or edges.size < 2
        or not np.isfinite(edges).all()
        or edges[0] < 0
        or not (np.diff(edges) > 0).all()
    ):
        raise ValueError("radial_bins must be increasing nonnegative finite edges")
    if len(exposures) < 2 or np.shape(center) != (2,) or not np.isfinite(center).all():
        raise ValueError("need two or more exposures and a finite (x, y) center")
    report = {"radial_bins": edges.tolist(), "center": np.asarray(center).tolist()}
    for i, name in enumerate(("train_even", "train_odd")):
        fitted = calibration_fn(exposures[i::2], **calibration_kwargs)
        calibration = fitted[0] if isinstance(fitted, tuple) else fitted
        # The detector's scoring contract requires float64. Only the concrete
        # report is built at that precision, independent of the caller's lane.
        report[name] = host_build(
            _validate_half,
            exposures[1 - i :: 2],
            calibration,
            center,
            edges,
            what="calints validation",
        )
    return report
