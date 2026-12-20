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

from instrumentarium.nircam_observation import NRCALONG_F444W_HEADER

__all__ = [
    "NIRCAM_READ_PATTERNS",
    "SUB320A335R",
    "NIRCamSubarray",
    "ReadNoiseCalibration",
    "estimate_read_offsets",
    "nircam_offset_detector",
    "ramp_readout",
    "validate_read_offsets",
]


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
    ),
)

NIRCAM_READ_PATTERNS = {"MEDIUM8": (8, 2), "DEEP8": (8, 12)}
"""NIRCam MULTIACCUM patterns as (NFRAMES, GROUPGAP)."""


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
        provenance: Program, observation, exposures and estimator version.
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


NIRCAM_READ_NOISE: dict[tuple[str, str, str, str], ReadNoiseCalibration] = {}
"""Add entries only with a validation report, keyed by detector, subarray name,
read pattern and product level.
"""


def nircam_offset_detector(
    calibration: ReadNoiseCalibration, *, header=NRCALONG_F444W_HEADER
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


def _pairs(exposures, shape):
    """Yield finite pair planes in DN units, dropping unpaired integrations."""
    for index, exposure in enumerate(exposures):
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
            (a, b), r, p = (
                np.where(valid, plane[pair], 0).astype(np.float64)
                for plane in (sci, read, poisson)
            )
            rate = np.maximum(a, 0) + np.maximum(b, 0)
            yield index, start, valid, a - b, rate, r.sum(0), p.sum(0)


def _medians(image, valid, axis):
    """Keep empty lines masked without taking a median of an empty slice."""
    return np.ma.median(np.ma.array(image, mask=~valid), axis=axis).filled(np.nan)


def _median_variance(intercept, slope, mean_rate, count):
    """Gaussian sampling variance per line, with empty lines ignored downstream."""
    return (np.pi / 2) * (intercept + slope * mean_rate) / np.maximum(count, 1)


def _line_variances(rows, columns, row_error, column_error):
    """Remove median noise and the independent scatter in the parity contrast."""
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
    return amplitude, (row_var, col_var, amplitude**2 - amplitude_error)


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
            valid &= ~exclude
            if not valid.any():
                continue
            key = (index, start)
            if iteration == 0:
                rows = _medians(delta, valid, fast)
                columns = _medians(delta - np.expand_dims(rows, fast), valid, slow)
                counts = [valid.sum(axis) for axis in (fast, slow)]
                means = [
                    np.where(valid, rate, 0).sum(axis) / np.maximum(n, 1)
                    for axis, n in zip((fast, slow), counts, strict=True)
                ]
                lines[key] = (rows, columns, counts, means)
            rows, columns, counts, means = lines[key]
            residual = (
                delta - np.expand_dims(rows, fast) - np.expand_dims(columns, slow)
            )
            if iteration == 0:
                # A single jump must not set the clipping scale for the first fit.
                sigma = np.median(np.abs(residual[valid])) / NormalDist().inv_cdf(0.75)
            else:
                sigma = np.sqrt(intercept + slope * rate)
            keep = valid & (np.abs(residual) <= clip_sigma * sigma)
            y = residual[keep] ** 2
            if iteration:
                # Undo the in-sample loss 2 Cov(pixel, median) - Var(median).
                # For unequal Gaussian widths the median's linearization is
                # sqrt(pi/2) * sum(sign(pixel)) / sum(1/sigma), so brighter
                # pixels lose more covariance than fainter ones.
                indices = np.nonzero(keep)
                for axis, n, mean in zip((fast, slow), counts, means, strict=True):
                    line = indices[1 - axis]
                    density = np.where(valid, 1 / sigma, 0).sum(axis)
                    error = _median_variance(intercept, slope, mean, n)
                    y += 2 * sigma[keep] / density[line] - error[line]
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
    at each exposure. The static scene cancels in differences, while each
    nonnegative SCI contributes separately to the white variance predictor.
    The first clip uses the median absolute residual. Subsequent fits clip
    against the fitted white law and correct the squared residuals for fitting
    the medians on the same pixels. A negative slope or rank-deficient rate
    fit is refit at zero slope. Pipeline scales are unconstrained diagnostics.

    Args:
        exposures: Sequence of dictionaries with (nints, ny, nx) arrays sci
            (DN/s), dq (integer flags), var_rnoise and var_poisson (DN**2/s**2).
            Optional ``programme``, ``observation`` and ``exposure`` identifiers supply
            provenance. Missing exposure IDs use zero-based sequence indices.
        gain_e_per_dn: Electrons per data number.
        subarray: Native window defining the read direction.
        read_pattern: Name of the common NIRCam read pattern.
        n_groups: Number of groups per ramp.
        exclude: Boolean source mask (ny, nx) omitted from calibration.
        iterations: Number of clipped white fits, including the initial fit.
        clip_sigma: Maximum absolute standardized residual for white fits.

    Returns:
        Calibration and diagnostics in pair order. Row and column medians and
        the signed alternating amplitude are differences in DN/s in readout
        order. Empty lines have zero count and NaN median. Pair indices give
        the exposure and first integration, both zero-based.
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
        "row_counts": [],
        "column_counts": [],
        "pixel_counts": [],
    }
    for rows, columns, counts, means in lines.values():
        row_error, column_error = (
            _median_variance(intercept, slope, mean, n)
            for mean, n in zip(means, counts, strict=True)
        )
        amplitude, estimates = _line_variances(rows, columns, row_error, column_error)
        variances.append(estimates)
        diagnostics["row"].append(rows)
        diagnostics["column"].append(columns)
        diagnostics["alternating"].append(amplitude)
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
    provenance = (
        *metadata.items(),
        ("exposures", ",".join(str(exposures[i].get("exposure", i)) for i in used)),
        ("estimator", "calints-pair-medians-v1"),
    )
    # Both integrations contribute an intercept and an offset draw. The rate
    # predictor and pipeline planes already include both integrations.
    rms = gain_e_per_dn * np.sqrt(np.maximum(np.mean(variances, axis=0), 0) / 2)
    calibration = ReadNoiseCalibration(
        offsets=ReadOffsets(*rms, fast_axis=subarray.fast_axis),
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
    """Use the single-integration whitener on a unit-normalized contrast."""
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
    return detector.whiten(contrast, residual[None], rates)[0], detector.status(
        contrast, rates
    )


def _validate_half(exposures, calibration, center, radial_bins):
    """Accumulate held-out statistics without estimating any held-out offsets."""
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
    dof = np.zeros_like(chi2, dtype=int)
    rows, columns = [], []
    fast = subarray.fast_axis % 2
    for _, _, valid, delta, rate, _, _ in _pairs(exposures, subarray.shape):
        # Var((a-b)/sqrt(2)) is the single-integration covariance at
        # the mean of the two clipped rates, since the white law is affine.
        whitened, status = _whiten_pair(
            detector,
            plan,
            jnp.asarray(valid),
            jnp.asarray(delta * (gain / np.sqrt(2))),
            jnp.asarray(rate * (gain / 2)),
        )
        if int(status):
            raise ValueError(f"invalid pair covariance, detector status {int(status)}")
        z = np.asarray(whitened)
        dof += np.histogram(radius[valid], bins=radial_bins)[0]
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
        A JSON-ready report keyed by the training parity. Each held-out pair
        contributes one degree of freedom per usable pixel. Empty bins report
        null. Row and column means are multiplied by the square root of their
        usable count, so both reference variances are one.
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
