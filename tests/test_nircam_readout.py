"""Synthetic native calints and independent checks of NIRCam read timing."""

import json
from dataclasses import replace
from statistics import NormalDist

import jax
import jax.numpy as jnp
import numpy as np
import optixstuff as ox
import pytest
from chargedup import RampReadout, ReadOffsets
from hwoutils.provenance import build_stamps
from hwoutils.testing import ulps
from test_error_budget_registry import READOUT_CELLS, register

from instrumentarium import (
    NIRCAM_READ_PATTERNS,
    NRCALONG_F444W_MASK335R_HEADER,
    SUB320A335R,
    ReadNoiseCalibration,
    estimate_read_offsets,
    nircam_offset_detector,
    ramp_readout,
    validate_read_offsets,
)

DECISIONS = {
    cell: register(f"readout {cell}", tails=2, level=1e-4 / len(READOUT_CELLS))
    for cell in READOUT_CELLS
}
GAIN = 2.5
PHOTMJSR = 2.486
FRAME_RMS = 4.0  # Four times the faint-level white RMS in DN/s.
FLOOR = 0.9
SLOPE = 0.005
SCALES = (1.5, 0.8)
RMS = (0.55, 0.44, 0.23)
BACKGROUND = 20.0
SOURCE = 500.0
CENTER = (23, 19)
WINDOW = replace(SUB320A335R, name="synthetic", shape=(48, 64))
NY, NX = WINDOW.shape
Y, X = np.indices(WINDOW.shape)
SOURCE_RADIUS = 6
EXCLUDE = np.hypot(X - CENTER[0], Y - CENTER[1]) < SOURCE_RADIUS
SETTINGS = dict(
    gain_e_per_dn=GAIN,
    subarray=WINDOW,
    read_pattern="MEDIUM8",
    n_groups=5,
    exclude=EXCLUDE,
)


def _sigma(name):
    return NormalDist().inv_cdf(1 - DECISIONS[name].tail_level)


def test_subarray_and_group_timing():
    """Fails if drops are counted after the last group or included in averaging."""
    window = SUB320A335R
    assert (window.name, window.detector) == ("SUB320A335R", "NRCALONG")
    assert window.origin == (492, 1502) and window.shape == (320, 320)
    assert window.fast_axis == -1 and window.n_outputs == 1
    assert not window.has_reference_pixels and window.frame_time_s == 1.06904
    for pattern, skipped in (("MEDIUM8", 2), ("DEEP8", 12)):
        assert NIRCAM_READ_PATTERNS[pattern] == (8, skipped)
        ramp = ramp_readout(pattern, 5, window)
        assert isinstance(ramp, RampReadout)
        assert ramp.n_frames_per_group == 8
        # Four spacings between five group centers, plus one group of reads
        # to go from reset to the last frame. Integer frame counts are exact.
        effective = (5 - 1) * (8 + skipped)
        assert ramp.frames_per_ramp == effective + 8
        plan = ox.FramePlan(ramp.frames_per_ramp * window.frame_time_s, 1)
        rates = ox.Rates((ox.Band(4440, 4440),), "electron", planet=jnp.ones(1))
        mean, _ = ramp.charge_moments(rates, plan, dark=0, cic=0, excess=1)
        expected = effective * 1.06904
        # One cast, a division by the ramp length and a multiplication.
        assert abs(mean.item() - expected) <= ulps(3, mean[0])


def _synthetic(pairs, rms=RMS, *, frame_rms=0, photmjsr=None):
    """Draw in DN/s, optionally delivering SCI and both variances in MJy/sr units.

    ``frame_rms`` is the width of a level that each integration has of its own.
    """
    rng = np.random.default_rng(0)
    exposures = []
    n = 2 * pairs + 1
    rate = np.where(EXCLUDE, SOURCE, BACKGROUND)
    for i in range(4):
        read = np.full((n, NY, NX), FLOOR / SCALES[0])
        poisson = np.broadcast_to(rate * SLOPE / SCALES[1], read.shape)
        sci = rate + rng.normal(size=read.shape) * np.sqrt(FLOOR + SLOPE * rate)
        sci += rng.normal(size=(n, NY, 1)) * rms[0]
        sci += rng.normal(size=(n, 1, NX)) * rms[1]
        sci += rng.normal(size=(n, 1, 1)) * rms[2] * (-1) ** X
        if frame_rms:
            sci += rng.normal(size=(n, 1, 1)) * frame_rms
        dq = np.zeros_like(sci, dtype=np.uint32)
        dq[::2, 0, 0] = 1
        dq[1::2, 0, 1:3] = (2, 4)
        dq[:, 1, 0] = 8
        sci[dq & 7 != 0] = 1e6
        read[1::2, 2, 0] = np.nan
        sci[::2, 3, 0] = np.inf
        sci[-1] = 1e6
        units = {}
        if photmjsr is not None:
            units = dict(bunit="MJy/sr", photmjsr=photmjsr)
            sci *= photmjsr
            read *= photmjsr**2
            poisson = poisson * photmjsr**2
        exposures.append(
            dict(
                sci=sci,
                dq=dq,
                var_rnoise=read,
                var_poisson=poisson,
                programme="synthetic",
                observation="trial",
                exposure=str(i),
                **units,
            )
        )
    return exposures


def test_recovery_and_orientation():
    """Fails if either white fit drops the source or mishandles units or axes.

    Sample variances have standard error v sqrt(2/df) including median
    scatter pi v_white/(2 n). The parity contrast averages NX column errors.
    Only the excluded disk supplies high rates. Propagate the errors of
    the two sample variances into slope and intercept, charging the fitted
    lines one degree each against the background pixels used for medians.
    """
    exposures = _synthetic(24, frame_rms=FRAME_RMS, photmjsr=PHOTMJSR)
    # One unflagged jump must be clipped, even on the first white fit.
    exposures[0]["sci"][0, 4, 4] += 1e6
    cal, diag = estimate_read_offsets(exposures, **SETTINGS)
    provenance = dict(cal.provenance)
    assert provenance["exposures"] == "0,1,2,3"
    count = 4 * 24
    pixels = int((~EXCLUDE).sum() - 5)
    np.testing.assert_array_equal(diag["pixel_counts"], np.full(count, pixels))
    white = FLOOR + SLOPE * np.array([BACKGROUND, SOURCE])
    median = np.pi * white[0] / 2
    row, column, alt = np.square(RMS)
    col_total = column + median / NY
    for name, rms, truth, total, df in (
        ("row", cal.offsets.row_rms, row, row + median / NX, count * (NY - 1)),
        ("column", cal.offsets.column_rms, column, col_total, count * (NX - 2)),
        ("alternating", cal.offsets.alternating_rms, alt, alt + col_total / NX, count),
    ):
        assert abs((float(rms) / GAIN) ** 2 - truth) < _sigma(name) * total * np.sqrt(
            2 / df
        )
    background_df = count * (pixels - NY - NX) - 1  # One clipped jump.
    source_df = count * EXCLUDE.sum()
    se_low, se_high = white * np.sqrt(2 / np.array([background_df, source_df]))
    floor_se = np.hypot(SOURCE * se_low, BACKGROUND * se_high) / (SOURCE - BACKGROUND)
    slope_se = np.hypot(se_low, se_high) / (SOURCE - BACKGROUND)
    for name, measured, expected, se in (
        ("slope", cal.variance_slope / GAIN, SLOPE, slope_se),
        ("floor", cal.variance_floor / GAIN**2, FLOOR, floor_se),
        ("rnoise", cal.rnoise_scale, SCALES[0], floor_se * SCALES[0] / FLOOR),
        ("poisson", cal.poisson_scale, SCALES[1], slope_se * SCALES[1] / SLOPE),
    ):
        assert abs(measured - expected) < _sigma(name) * se, name

    assert provenance["bunit"] == "MJy/sr"
    assert float(provenance["photmjsr"]) == PHOTMJSR

    # Transposing the same pixels preserves every signed pair estimate.
    for exp in exposures:
        for key in ("sci", "dq", "var_rnoise", "var_poisson"):
            exp[key] = exp[key].swapaxes(1, 2)
    swapped = replace(WINDOW, shape=(NX, NY), fast_axis=0)
    other, transposed = estimate_read_offsets(
        exposures, **(SETTINGS | dict(subarray=swapped, exclude=EXCLUDE.T))
    )
    assert other.offsets.fast_axis == 0
    for name in diag:
        np.testing.assert_array_equal(diag[name], transposed[name])
    # The fit reorders pixels in each QR reduction.
    for field in ("variance_floor", "variance_slope", "rnoise_scale", "poisson_scale"):
        value = getattr(cal, field)
        assert abs(getattr(other, field) - value) <= ulps(NY * NX, value)
    for field in ("row_rms", "column_rms", "alternating_rms"):
        value = getattr(cal.offsets, field)
        assert abs(getattr(other.offsets, field) - value) <= ulps(NY * NX, value)


def test_exposure_units():
    """Fails if DN/s is rescaled or ambiguous surface brightness is accepted."""
    exposure, second = _synthetic(1)[:2]
    default, _ = estimate_read_offsets([exposure, second], **SETTINGS)
    explicit = dict(exposure, bunit="DN/s", photmjsr=PHOTMJSR)
    # Scaling the second draw by a power of two makes the round trip exact.
    scaled = _synthetic(1, photmjsr=2.0)[1]
    cal, _ = estimate_read_offsets([explicit, scaled], **SETTINGS)
    assert dict(default.provenance)["bunit"] == "DN/s"
    assert dict(cal.provenance)["bunit"] == "DN/s,MJy/sr"
    assert dict(cal.provenance)["photmjsr"] == f"{PHOTMJSR},2.0"
    assert cal.variance_floor == default.variance_floor
    assert cal.rnoise_scale == default.rnoise_scale
    with pytest.raises(ValueError, match="BUNIT"):
        estimate_read_offsets([dict(exposure, bunit="Jy")], **SETTINGS)
    for metadata in ({}, {"photmjsr": 0}, {"photmjsr": np.nan}):
        with pytest.raises(ValueError, match="PHOTMJSR"):
            estimate_read_offsets(
                [dict(exposure, bunit="MJy/sr", **metadata)], **SETTINGS
            )


def test_missing_lines_preserve_parity():
    """Fails if source pixels enter medians or an empty column shifts parity."""
    exposure = _synthetic(1)[0]
    # This row has valid source pixels but no background for its offset.
    row = CENTER[1]
    exposure["dq"][0, row, ~EXCLUDE[row]] = 1
    exposure["dq"][1, :, 0] = 4
    _, diag = estimate_read_offsets([exposure], **SETTINGS)
    # A jump across the source disk must leave both offset medians unchanged.
    exposure["sci"][0, EXCLUDE] = 1e6
    _, changed = estimate_read_offsets([exposure], **SETTINGS)
    for name in diag:
        np.testing.assert_array_equal(diag[name], changed[name])
    assert diag["row_counts"][0, row] == diag["column_counts"][0, 0] == 0
    assert np.isnan(diag["row"][0, row]) and np.isnan(diag["column"][0, 0])
    columns = diag["column"][0]
    # Exact contrast using original column numbers after masking column zero.
    expected = (columns[2::2].mean() - columns[1::2].mean()) / 2
    assert diag["alternating"][0] == expected


@pytest.mark.slow(
    reason="512 independent parity contrasts to resolve median sampling bias"
)
def test_zero_offsets():
    """Fails if median or parity sampling noise is reported as read noise.

    At zero signal in the offset modes, the scatter is the median error
    alone. Use the background white level and shortest lines as an
    upper bound on that variance, then its chi-square standard error over
    the independent lines (one parity contrast per pair).
    """
    count = 512
    cal, diag = estimate_read_offsets(_synthetic(count // 4, (0, 0, 0)), **SETTINGS)
    median = np.pi * (FLOOR + SLOPE * BACKGROUND) / 2
    row = median / diag["row_counts"].min()
    col = median / diag["column_counts"].min()
    for name, rms, variance, df in (
        ("zero row", cal.offsets.row_rms, row, count * (NY - 1)),
        ("zero column", cal.offsets.column_rms, col, count * (NX - 2)),
        ("zero alternating", cal.offsets.alternating_rms, col / NX, count),
    ):
        assert (float(rms) / GAIN) ** 2 < _sigma(name) * variance * np.sqrt(2 / df)


def test_held_out_whitening():
    """Fails for leakage, unprofiled frame offsets or missing column noise.

    The variance ratio has fractional standard error sqrt(2/n_test + 2/n_fit)
    from independent halves. Each line supplies one normalized mean. Each
    annulus uses its retained pixel count and the corresponding training
    sample. A missing column contribution adds at least
    (NY - 5) * column_variance / max_white.
    """
    exposures = _synthetic(16, frame_rms=FRAME_RMS, photmjsr=PHOTMJSR)
    seen = []

    def fit(train, **kwargs):
        seen.append([exp["exposure"] for exp in train])
        return estimate_read_offsets(train, **kwargs)

    options = dict(center=CENTER, radial_bins=[0, SOURCE_RADIUS, 80, 90], **SETTINGS)
    report = validate_read_offsets(exposures, fit, **options)
    assert seen == [["0", "2"], ["1", "3"]]
    json.dumps(report, allow_nan=False)

    def rows_only(train, **kwargs):
        cal, _ = estimate_read_offsets(train, **kwargs)
        return replace(cal, offsets=ReadOffsets(cal.offsets.row_rms, 0))

    control = validate_read_offsets(exposures, rows_only, **options)
    pairs = 2 * 16
    for fold in ("even", "odd"):
        case = report[f"train_{fold}"]
        assert case["chi2_per_dof"][-1] is None
        for axis, size in (("row", NY), ("column", NX)):
            band = _sigma(f"{fold} {axis}") * np.sqrt(4 / (pairs * (size - 2)))
            assert abs(case[f"{axis}_mean_variance"] - 1) < band
        assert len(case["frame_offsets_e_per_s"]) == pairs
        expected = pairs * (NY * NX - 5 - 1)
        assert case["total_dof"] == expected
        # One subtraction per bin and accumulation over pairs.
        assert abs(sum(case["dof"]) - expected) <= ulps(2 * pairs, float(expected))
        fit_counts = pairs * np.array([EXCLUDE.sum(), (~EXCLUDE).sum() - 5 - NY - NX])
        for i, region in enumerate(("inner", "outer")):
            band = _sigma(f"{fold} {region}") * np.sqrt(
                2 / case["dof"][i] + 2 / fit_counts[i]
            )
            assert abs(case["chi2_per_dof"][i] - 1) < band
        excess = (NY - 5) * RMS[1] ** 2 / (FLOOR + SLOPE * SOURCE)
        lower = (1 + excess) * (
            1 - _sigma(f"{fold} control") * np.sqrt(4 / (pairs * NX))
        )
        assert control[f"train_{fold}"]["column_mean_variance"] > lower > 2


def test_detector_covariance():
    """Fails for incorrect stamps, covariance units or unweighted frame fitting.

    Build the dense shared-pixel covariance independently and compare it
    with the detector's marginal variance and mode projections. Allow one
    rounding per term of the mode product and the four diagonal terms.
    """
    subarray = replace(WINDOW, shape=(3, 4))
    cal = ReadNoiseCalibration(
        ReadOffsets(*RMS), FLOOR, SLOPE, *SCALES, GAIN, subarray, "DEEP8", 4
    )
    detector = nircam_offset_detector(cal)
    assert detector.readout_pattern == "DEEP8" and detector.product_level == "calints"
    assert detector.shape == subarray.shape
    plan = ox.RampPlan(20 * subarray.frame_time_s, 4, 2)
    rate = jnp.arange(12, dtype=detector.variance_floor.dtype).reshape(1, 3, 4)
    band = ox.Band(4440, 4440)
    rates = ox.Rates((band,), "electron", planet=rate)
    _, marginal = detector.mean_and_variance(rates, plan)
    row, col = np.indices(subarray.shape).reshape(2, -1)
    expected = (
        np.diag(FLOOR + SLOPE * np.asarray(rate).ravel())
        + RMS[0] ** 2 * (row[:, None] == row)
        + RMS[1] ** 2 * (col[:, None] == col)
        + RMS[2] ** 2 * (-1) ** (col[:, None] + col)
    ) / 2
    modes = jax.vmap(detector.offsets.project)(jnp.eye(12).reshape(12, 3, 4))
    actual = np.asarray(modes @ modes.T) / 2
    np.fill_diagonal(actual, np.asarray(marginal).ravel())
    np.testing.assert_allclose(
        actual, expected, rtol=0, atol=float(ulps(12, marginal.max()))
    )
    header = NRCALONG_F444W_MASK335R_HEADER
    point = ox.ZeroPoint.build(
        band=band,
        aperture=ox.ReferenceAperture("infinite", None, None, "nircam"),
        nodes_nm=jnp.array([4440.0]),
        weights_nm=jnp.ones(1),
        response=jnp.ones(1),
        reference_node_fractions=jnp.ones(1),
        pixel_solid_angle_sr=header.pixar_sr,
        photmjsr=header.photmjsr,
        gain=GAIN,
        data_unit=header.bunit,
    )
    stamps = build_stamps(zero_point_conversion=point.conversion_digest())
    assert set(stamps) <= set(detector.built_at)

    # A masked corner breaks row and column symmetry. Choose rates whose
    # mean and difference both equal the rate used for the dense covariance.
    image = np.asarray(rate[0], dtype=np.float64)
    sci = np.stack((1.5 * image, 0.5 * image)) / GAIN
    dq = np.zeros_like(sci, dtype=np.uint32)
    dq[0, 0, :2] = 1
    exposure = dict(sci=sci, dq=dq, var_rnoise=sci, var_poisson=sci)
    report = validate_read_offsets(
        [exposure, exposure], lambda _: cal, center=(0, 0), radial_bins=[0, 5]
    )["train_even"]
    # A difference has four times the covariance of a two-integration mean.
    covariance = 4 * expected[2:, 2:]
    delta = image.ravel()[2:]
    weights = np.linalg.solve(covariance, np.ones_like(delta))
    level = weights @ delta / weights.sum()
    residual = delta - level
    chi2 = residual @ np.linalg.solve(covariance, residual)
    # Allow a dot product per row of each dense solve and projection.
    ops = 2 * delta.size**2
    assert abs(report["frame_offsets_e_per_s"][0] - level) <= ulps(ops, level)
    reduced = chi2 / (delta.size - 1)
    assert abs(report["chi2_per_dof"][0] - reduced) <= ulps(ops, reduced)


@pytest.mark.parametrize("pattern", sorted(NIRCAM_READ_PATTERNS))
def test_every_read_pattern_is_estimated(pattern):
    """Fails if a calibration cannot be measured from a pattern of the instrument."""
    settings = SETTINGS | {"read_pattern": pattern}
    cal, _ = estimate_read_offsets(_synthetic(2, (0, 0, 0)), **settings)
    assert cal.read_pattern == pattern


@pytest.mark.parametrize("rows", [0.0, RMS[0]])
def test_level_of_each_integration(rows):
    """Fails if a level is taken for rows, or rows for a level, or one is lost.

    The level has 64 pairs, so its variance errs by sqrt(2 / 64) and the offsets of the
    lines, many more, by less. Four standard errors of the level, and no row width
    may grow beyond that of the case without a level.
    """
    rms, level = (rows, *RMS[1:]), 0.4
    cal, diag = estimate_read_offsets(_synthetic(16, rms, frame_rms=level), **SETTINGS)
    found = (cal.level_rms / GAIN) ** 2
    assert abs(found / level**2 - 1) < 4 * np.sqrt(2 / 64)
    plain, _ = estimate_read_offsets(_synthetic(16, rms), **SETTINGS)
    assert (plain.level_rms / GAIN) ** 2 < level**2 / 10
    np.testing.assert_allclose(
        cal.offsets.row_rms, plain.offsets.row_rms, rtol=0.02, atol=0.02 * GAIN
    )
    assert len(diag["level"]) == 64
