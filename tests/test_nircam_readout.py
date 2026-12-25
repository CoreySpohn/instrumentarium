"""Synthetic native calints and independent checks of NIRCam read timing."""

from dataclasses import replace
from statistics import NormalDist

import numpy as np
import optixstuff as ox
import pytest
from chargedup import RampReadout
from hwoutils.testing import ulps
from test_error_budget_registry import READOUT_CELLS, register

from instrumentarium import (
    NIRCAM_READ_PATTERNS,
    SUB320A335R,
    ReadOffsetRms,
    estimate_read_offsets,
    ramp_readout,
)
from instrumentarium.nircam_readout import (
    PART_COLUMNS,
    _line_variances,
    _median_variance,
    _offsets,
    _photon_slope,
)

DECISIONS = {
    cell: register(f"readout {cell}", tails=2, level=1e-4 / len(READOUT_CELLS))
    for cell in READOUT_CELLS
}
GAIN = 2.5
PHOTMJSR = 2.486
FRAME_RMS = 4.0  # Four times the faint-level white RMS in DN/s.
FLOOR = 0.9
READ_SCALE = 1.5
RMS = (0.55, 0.44, 0.23)
BACKGROUND = 20.0
SOURCE = 500.0
CENTER = (23, 19)
WINDOW = replace(SUB320A335R, name="synthetic", shape=(48, 64))
NY, NX = WINDOW.shape
Y, X = np.indices(WINDOW.shape)
SOURCE_RADIUS = 6
EXCLUDE = np.hypot(X - CENTER[0], Y - CENTER[1]) < SOURCE_RADIUS
# The mean of the flat of the file, which makes a count of the file more electrons.
FLAT_MEAN = 1.7
# Photons at this gain, in (DN/s)^2 per DN/s.
SLOPE = _photon_slope(ramp_readout("MEDIUM8", 5, WINDOW), WINDOW) / (GAIN * FLAT_MEAN)
# A flat in patches of four pixels, 6 percent rms, with the mean of one.
FLAT = np.random.default_rng(7).normal(1, 0.06, (NY // 4, NX // 4))
FLAT = np.kron(FLAT / FLAT.mean(), np.ones((4, 4)))
# As the pipeline has it: with a mean of its own, and without a value in one pixel.
FLAT_FILE = FLAT_MEAN * np.where((X == 50) & (Y == 10), np.nan, FLAT)
SETTINGS = dict(
    gain_e_per_dn=GAIN,
    subarray=WINDOW,
    read_pattern="MEDIUM8",
    n_groups=5,
    exclude=EXCLUDE,
    flat=FLAT_FILE,
    sky_e_per_s=GAIN * FLAT_MEAN * BACKGROUND,
    kernel=None,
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
        # The electrons of one ramp at one electron per second.
        mean = ramp.effective_time_fraction * plan.frame_time_s * plan.n_frames
        expected = effective * 1.06904
        # A product and a division by the ramp length.
        assert abs(mean - expected) <= 3 * np.spacing(expected)


def _synthetic(pairs, rms=RMS, *, frame_rms=0, photmjsr=None):
    """Draw in DN/s, optionally delivering SCI and the variance in MJy/sr units.

    ``frame_rms`` is the width of a level that each integration has of its own. Light
    passes the flat, the offsets are added, and the file is divided by the flat.
    """
    rng = np.random.default_rng(0)
    exposures = []
    n = 2 * pairs + 1
    rate = np.where(EXCLUDE, SOURCE, BACKGROUND) * FLAT
    for i in range(4):
        read = np.full((n, NY, NX), FLOOR / READ_SCALE) / FLAT**2
        sci = rate + rng.normal(size=read.shape) * np.sqrt(FLOOR + SLOPE * rate)
        sci += rng.normal(size=(n, NY, 1)) * rms[0]
        sci += rng.normal(size=(n, 1, NX)) * rms[1]
        sci += rng.normal(size=(n, 1, 1)) * rms[2] * (-1) ** X
        if frame_rms:
            sci += rng.normal(size=(n, 1, 1)) * frame_rms
        sci /= FLAT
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
        exposures.append(
            dict(
                sci=sci,
                dq=dq,
                var_rnoise=read,
                s_flat="COMPLETE",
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
    pixels = int((~EXCLUDE).sum() - 6)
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
        ("rnoise", cal.rnoise_scale, READ_SCALE, se_low * READ_SCALE / FLOOR),
        ("photon", cal.photon_scale, 1.0, slope_se / SLOPE),
    ):
        assert abs(measured - expected) < _sigma(name) * se, name

    assert provenance["bunit"] == "MJy/sr"
    assert float(provenance["photmjsr"]) == PHOTMJSR

    # Transposing the same pixels preserves every signed pair estimate.
    for exp in exposures:
        for key in ("sci", "dq", "var_rnoise"):
            exp[key] = exp[key].swapaxes(1, 2)
    swapped = replace(WINDOW, shape=(NX, NY), fast_axis=0)
    other, transposed = estimate_read_offsets(
        exposures,
        **(SETTINGS | dict(subarray=swapped, exclude=EXCLUDE.T, flat=FLAT_FILE.T)),
    )
    assert other.offsets.fast_axis == 0
    for name in diag:
        np.testing.assert_array_equal(diag[name], transposed[name])
    # The fit reorders pixels in each QR reduction.
    for field in ("variance_floor", "variance_slope", "rnoise_scale", "photon_scale"):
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


def test_parts_of_rows_and_noise_of_neighbors():
    """Fails if noise that changes along a row is lost, or taken for read noise or rows.

    64 pairs with an offset of 0.25 for each 16 pixels of a row, and noise that each
    pixel shares with the next one only, which is no offset. The products of the white
    noise give the variance of the parts to 4 percent, and a median, which follows
    large offsets less than a mean does, makes it 4 percent too large. Next pixels
    would add 37 percent, and parts without an end take away 56.
    """
    part, own = 0.25, 0.4
    exposures, rng = _synthetic(16, frame_rms=FRAME_RMS), np.random.default_rng(5)
    for exposure in exposures:
        count = len(exposure["sci"])
        parts = rng.normal(size=(count, NY, NX // PART_COLUMNS)) * part
        drawn = rng.normal(size=(count, NY, NX + 1)) * own / np.sqrt(2)
        more = np.repeat(parts, PART_COLUMNS, axis=2) + drawn[..., 1:] + drawn[..., :-1]
        exposure["sci"] = exposure["sci"] + more / FLAT
    cal, _ = estimate_read_offsets(exposures, **SETTINGS)
    once, _ = estimate_read_offsets(exposures, iterations=1, **SETTINGS)
    np.testing.assert_allclose(once.offsets.part_rms / GAIN, part, rtol=0.2)
    found = np.square([cal.offsets.part_rms, cal.offsets.row_rms]) / GAIN**2
    np.testing.assert_allclose(found, [part**2, RMS[0] ** 2], rtol=0.2)
    read = READ_SCALE * (1 + own**2 / FLOOR)
    np.testing.assert_allclose(cal.rnoise_scale, read, rtol=0.03)


def test_the_sky_is_counted_once():
    """Fails if the read noise keeps photons that the law of a frame adds again.

    The frames say the same with any sky. What the caller names is taken from the read
    noise: twice the light, in both integrations, over twice VAR_RNOISE. The noise of
    the medians follows the fit against the light, and moves this by 7e-6. A pixel that
    couples to its neighbors holds the sum of the squares of the coupling.
    """
    exposures = _synthetic(2, frame_rms=FRAME_RMS)
    dim, bright = (
        estimate_read_offsets(
            exposures, **(SETTINGS | {"sky_e_per_s": GAIN * FLAT_MEAN * sky})
        )[0]
        for sky in (0.0, BACKGROUND)
    )
    taken = SLOPE * BACKGROUND / (FLOOR / READ_SCALE)
    np.testing.assert_allclose(dim.rnoise_scale - bright.rnoise_scale, taken, rtol=1e-4)
    assert dict(bright.provenance)["sky_e_per_s"] == str(GAIN * FLAT_MEAN * BACKGROUND)
    kernel = [[0.0, 0.02, 0.0], [0.02, 0.92, 0.02], [0.0, 0.02, 0.0]]
    coupled, _ = estimate_read_offsets(exposures, **(SETTINGS | {"kernel": kernel}))
    less = (dim.rnoise_scale - coupled.rnoise_scale) / taken
    np.testing.assert_allclose(less, 0.92**2 + 4 * 0.02**2, rtol=1e-4)


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        ({"sky_e_per_s": None}, "that the model of the fit has"),
        ({"sky_e_per_s": -0.1}, "that the model of the fit has"),
        ({"sky_e_per_s": np.nan}, "that the model of the fit has"),
        ({"flat": None}, "divided by a flat"),
        ({"flat": FLAT.T}, "expected a flat of shape"),
    ],
)
def test_the_sky_and_the_flat_have_to_be_said(bad, message):
    """Fails if a noise is measured without the sky of the model or beside the flat."""
    with pytest.raises(ValueError, match=message):
        estimate_read_offsets(_synthetic(1), **(SETTINGS | bad))


def test_uneven_noise_and_unequal_column_counts():
    """A pure alternating pattern has no common level, even with a column missing."""
    zero = np.zeros(3)
    halves = np.stack([2.0 * (-1.0) ** np.arange(7)] * 2)
    (_, level), _ = _line_variances(zero, halves, zero)
    assert level == 0
    # Equal groups with widths one and three have harmonic mean width 1.5.
    assert _median_variance(50 + 50 / 3, 100) == pytest.approx(np.pi * 1.5**2 / 200)


def test_noise_and_columns_alone_have_no_level():
    """The mean of the estimate is zero if what lines and pixels put there is taken off.

    The noise puts pi / (2 * 192) = 8.2e-3 into the mean of 12 x 16 pixels. That
    law is for long lines, and 2e-3 of it is left here. Columns that scatter by 0.5 put
    0.25 / 16 = 1.6e-2 there.
    """
    rng = np.random.default_rng(0)
    noise = rng.normal(size=(2000, 12, 16)) + 0.5 * rng.normal(size=(2000, 1, 16))
    use, error = np.ones((12, 16), bool), np.full(12, _median_variance(16, 16))
    levels = [_line_variances(*_offsets(d, use), error)[1][3] for d in noise]
    assert abs(np.mean(levels)) < 4e-3


@pytest.mark.parametrize(
    ("shape", "scatter", "shared", "most"),
    [
        ((128, 16), 0.03, 0.0, 1.4e-4),
        ((24, 12), 0.0, 0.0, 4e-4),
        ((128, 16), 0.03, 0.5, 1.4e-4),
    ],
)
def test_the_scatter_of_columns_beside_noise(shape, scatter, shared, most):
    """Fails if the noise of the pixels takes from the scatter of the columns, or adds.

    The mean of 300 pairs with pixels of 0.2 may err by four of its standard errors. In
    the first window columns less rows that their own pixels set are 3.3e-4 too low. In
    the second one two sets of columns that are centered as one are 4.9e-4 off. In the
    third each pixel shares half of its noise with the next row, which makes the
    product of alternate rows 6.4e-4 too large.
    """
    rng, (ny, nx) = np.random.default_rng(1), shape
    error, found = np.full(ny, 0.04 * _median_variance(nx, nx)), []
    for _ in range(300):
        noise = rng.normal(size=(ny + 1, nx))
        noise = np.sqrt(1 - shared) * noise[1:] + np.sqrt(shared) * noise[:-1]
        pair = 0.2 * noise + scatter * rng.normal(size=nx)
        lines = _offsets(pair, np.ones(shape, bool))
        found.append(_line_variances(*lines, error)[1][1])
    assert abs(np.mean(found) - scatter**2) < most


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
    only_background, changed = estimate_read_offsets([exposure], **SETTINGS)
    assert only_background.rnoise_scale > 0
    for name in diag:
        np.testing.assert_array_equal(diag[name], changed[name])
    assert diag["row_counts"][0, row] == diag["column_counts"][0, 0] == 0
    assert np.isnan(diag["row"][0, row]) and np.isnan(diag["column"][0, 0])
    columns = diag["column"][0]
    # Exact contrast using original column numbers after masking column zero.
    even, odd = ([columns[i::4].mean() for i in at] for at in ((4, 2), (1, 3)))
    expected = (sum(even) - sum(odd)) / 4
    np.testing.assert_allclose(diag["alternating"][0], expected, rtol=1e-13)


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


@pytest.mark.parametrize(
    "bad",
    [dict(row_rms=-1.0), dict(column_rms=np.nan), dict(fast_axis=2)],
    ids=["negative", "not-finite", "no-axis"],
)
def test_offset_widths_that_cannot_be_are_refused(bad):
    with pytest.raises(ValueError, match=r"rms|fast_axis"):
        ReadOffsetRms(**(dict(row_rms=1.0, column_rms=1.0) | bad))
