"""Synthetic ramps, sampled read by read and fitted as the pipeline does.

``fit_ramps`` follows the source of the pipeline's own fit and shares nothing with the
library: weights from the recorded signal, a median rate, and one variance per piece.
"""

import dataclasses
from statistics import NormalDist

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from astropy.io import fits
from chargedup import RampReadout, RowCoadd
from chargedup import ReadOffsets as RateOffsets
from chargedup.coupling import apply_kernel
from hwoutils.status import BLUR_LEFT_OUT, DISK_LEFT_OUT, REJECTED, is_unknown
from hwoutils.testing import ulps
from optixstuff import Band, FramePlan
from optixstuff.light import BandRule, Image
from optixstuff.spectral import Transmission
from priorities import Gaussian, SetLaw
from scipy.stats import multivariate_normal
from test_error_budget_registry import SLOPE_CELLS, register

from instrumentarium import (
    NRCALONG_F444W_HEADER,
    SUB320A335R,
    ReadNoiseCalibration,
    nircam_frames,
)
from instrumentarium.nircam_frames import (
    NIRCAM_FLAGS,
    _slope_factors,
    nircam_detector,
    nircam_zero_point,
    open_nircam_file,
    read_nircam_frame,
)

DECISIONS = {
    cell: register(f"slope scatter {cell}", tails=2, level=1e-4 / len(SLOPE_CELLS))
    for cell in SLOPE_CELLS
}
SHAPE = (16, 18)
ORIGIN, WINDOW = (3, 2), (11, 13)
SUBARRAY = dataclasses.replace(SUB320A335R, name="synthetic", shape=SHAPE)
CALIBRATION = dataclasses.replace(NRCALONG_F444W_HEADER, diffusion_sigma_um=2.0)
GAIN, PHOTMJSR = CALIBRATION.gain_e_per_dn, CALIBRATION.photmjsr
N_GROUPS, N_FRAMES, GAP, N_INTS = 8, 4, 1, 3
FRAME_TIME_S = SUBARRAY.frame_time_s
GROUP_TIME_S = (N_FRAMES + GAP) * FRAME_TIME_S
TIME_S = N_INTS * ((N_GROUPS - 1) * GROUP_TIME_S + N_FRAMES * FRAME_TIME_S)
UNUSABLE, SATURATED, JUMP = 1, 2, 4
HEADER = {
    "NGROUPS": N_GROUPS,
    "NINTS": N_INTS,
    "NFRAMES": N_FRAMES,
    "GROUPGAP": GAP,
    "TGROUP": GROUP_TIME_S,
    "TFRAME": FRAME_TIME_S,
    "READPATT": "SHALLOW4",
    "FASTAXIS": -1,
    "BUNIT": "MJy/sr",
    "PHOTMJSR": PHOTMJSR,
    "S_FLAT": "COMPLETE",
    "CAL_VER": "3.0.0",
    "EXPSTART": 60252.25,
    "ROLL_REF": 71.0,
    "V3I_YANG": -0.1,
    "VPARITY": -1,
}
NAMES = dict(identity="roll 1", target="star", instrument="F444W")
OFFSETS_E_PER_S = (0.10, 0.14, 0.06)


def flat_map():
    y, x = np.indices(SHAPE)
    return 1.03 * (1 + 0.04 * np.sin(1.7 * x + 0.9 * y))


def read_map():
    """Read noise of a group in electrons. It varies by 10 percent between pixels."""
    y, x = np.indices(SHAPE)
    return 9.4 / np.sqrt(N_FRAMES) * (1 + 0.1 * np.sin(2.3 * x + 1.1 * y**2))


def light_map():
    """Electrons/s of light in each pixel, before the flat: a spot on a background."""
    y, x = np.indices(SHAPE)
    return 2.0 + 4000 * np.exp(-((y - 8.2) ** 2 + (x - 7.6) ** 2) / 4.5)


def flag_map():
    """Flags of every group, (integration, group, y, x), inside the window."""
    flags = np.zeros((N_INTS, N_GROUPS, *SHAPE), dtype=int)
    flags[:, 5:, 8, 8] = SATURATED
    flags[:, 3:, 8, 7] = SATURATED
    flags[0, 4, 5, 5] = JUMP  # one integration of three
    flags[1, 3, 4, 12] = JUMP  # a faint pixel with 9 percent more read noise
    flags[1, 2, 10, 4:9] = JUMP
    flags[0, 3, 11, 9] = flags[0, 6, 11, 9] = JUMP
    flags[2, :, 6, 11] = SATURATED  # one integration without a slope
    for i, group in enumerate((2, 4, 5)):  # no integration kept all its groups
        flags[i, group, 9, 9] = JUMP
    flags[1, 3, 9, 6], flags[:, 6:, 9, 6] = JUMP, SATURATED
    flags[0, :, 7, 8], flags[1:, 4:, 7, 8] = SATURATED, SATURATED
    return flags


def damaged():
    """Recorded pixels that lost a part of their ramps."""
    y, x = (slice(o, o + n) for o, n in zip(ORIGIN, WINDOW, strict=True))
    return np.any(flag_map() != 0, axis=(0, 1))[y, x]


def draw_ramps(rng, repeats, light, *, offsets=None):
    """Recorded groups in counts, (repeat, integration, group, y, x)."""
    collected = light * flat_map() * FRAME_TIME_S
    kernel = jnp.asarray(CALIBRATION.coupling_kernel())
    groups = np.zeros((repeats, N_INTS, N_GROUPS, *SHAPE))
    level = np.zeros((repeats, N_INTS, *SHAPE))
    for g in range(N_GROUPS):
        level += rng.poisson(collected * GAP * (g > 0), level.shape)
        for _ in range(N_FRAMES):
            level += rng.poisson(collected, level.shape)
            groups[:, :, g] += level / N_FRAMES
    groups = np.array(apply_kernel(jnp.asarray(groups), kernel))
    groups += rng.normal(size=groups.shape) * read_map()
    if offsets is not None:
        # An offset is new in every group. This makes its slope as wide as asked.
        in_a_group = GROUP_TIME_S * np.sqrt((N_GROUPS**3 - N_GROUPS) / 12)
        signs = 1 - 2 * (np.arange(SHAPE[1]) % 2)
        lines = (((SHAPE[0], 1), 1), ((1, SHAPE[1]), 1), ((1, 1), signs))
        for width, (size, pattern) in zip(offsets, lines, strict=True):
            drawn = rng.normal(size=(repeats, N_INTS, N_GROUPS, *size))
            groups += drawn * pattern * width * in_a_group
    return groups / GAIN


def pieces_of(flags):
    """Start and stop of the pieces of one ramp: a jump begins the next piece."""
    pieces, start = [], None
    if flags[0] & SATURATED:
        return pieces
    for g, flag in enumerate((*flags, UNUSABLE)):
        if flag == 0 and start is None:
            start = g - 1 if g and flags[g - 1] == JUMP else g
        elif flag != 0 and start is not None:
            pieces.append((start, g))
            start = None
    return [(a, b) for a, b in pieces if b - a > 1]


def fit_ramps(groups, flags, *, old_weights=False):
    """Slopes and their variances in counts/s, (repeat, integration, y, x)."""
    flags = np.moveaxis(flags, 1, -1)
    good = np.moveaxis(groups, 2, -1)
    steps = np.diff(good, axis=-1) / GROUP_TIME_S
    dropped = (flags[..., 1:] != 0) | (flags[..., :-1] & SATURATED != 0)
    steps = np.where(dropped, np.nan, steps)
    some = ~dropped.all(axis=-1)
    median = np.zeros(steps.shape[:-1])
    median[:, some] = np.nanmedian(steps[:, some], axis=-1)
    median = np.maximum(median.mean(axis=1), 0)
    top, by_read, by_photons, by_both = np.zeros((4, *groups[:, :, 0].shape))
    for i in range(N_INTS):
        patterns, which = np.unique(
            flags[i].reshape(-1, N_GROUPS), axis=0, return_inverse=True
        )
        which = which.reshape(SHAPE)
        for k, pattern in enumerate(patterns):
            at = which == k
            for a, b in pieces_of(pattern):
                y, m, noise = good[:, i, at, a:b], b - a, read_map()[at]
                signal = np.maximum((y[..., -1] - y[..., 0]) * GAIN, 0)
                ratio = signal / np.sqrt(noise**2 + signal)
                power = np.select(
                    [ratio < limit for limit in (5, 10, 20, 50, 100)],
                    [0, 0.4, 1, 3, 6],
                    10,
                )
                x = np.arange(m) - (m - 1) / 2
                w = np.abs(x) ** power[..., None]
                slope = np.sum(w * x * y, -1) / np.sum(w * x * x, -1) / GROUP_TIME_S
                read = 12 * (noise / GAIN / GROUP_TIME_S) ** 2 / (m**3 - m)
                photons = median[:, at] / (GROUP_TIME_S * GAIN * (m - 1))
                weight = 1 / (read + photons) if old_weights else 1 / read
                top[:, i, at] += slope * weight
                by_both[:, i, at] += weight
                by_read[:, i, at] += 1 / read
                with np.errstate(divide="ignore"):
                    by_photons[:, i, at] += np.where(photons > 0, 1 / photons, 0)
    return top, by_both, by_read, by_photons


def files(groups, flags, *, average=False, old_weights=False):
    """Yield the planes of one calibrated file for each repeat."""
    top, both, read, photons = fit_ramps(groups, flags, old_weights=old_weights)
    dq = np.bitwise_or.reduce(flags, axis=1)
    lost = np.all(flags & SATURATED, axis=1)
    dq = dq | np.where(lost, UNUSABLE, 0)
    if average:
        top, both, read, photons = (
            x.sum(1, keepdims=True) for x in (top, both, read, photons)
        )
        merged = np.bitwise_or.reduce(dq, axis=0) & ~UNUSABLE
        dq = (merged | np.where(lost.all(axis=0), UNUSABLE, 0))[None]
    flat = flat_map()
    with np.errstate(all="ignore"):
        slope = top / both / flat * PHOTMJSR
        read, photons = (
            np.where(x > 0, 1 / x, 0) * (PHOTMJSR / flat) ** 2 for x in (read, photons)
        )
    for k in range(len(slope)):
        planes = dict(sci=slope[k], var_rnoise=read[k], var_poisson=photons[k])
        planes = {name: np.float32(plane) for name, plane in planes.items()}
        planes["dq"] = np.uint32(dq)
        yield {n: p[0] for n, p in planes.items()} if average else planes


def one_file(flags, **options):
    """The planes of one frame, the same at every call."""
    groups = draw_ramps(np.random.default_rng(0), 1, light_map())
    return next(files(groups, flags, **options))


def offsets_calibration():
    """The offsets as they are measured, in counts divided by the flat."""
    widths = np.array(OFFSETS_E_PER_S) / flat_map().mean()
    return ReadNoiseCalibration(
        RateOffsets(*widths), 1, 0, 1, 1, GAIN, SUBARRAY, "SHALLOW4", N_GROUPS
    )


def detector_of(**changes):
    settings = dict(flat=flat_map(), origin_yx=ORIGIN, shape=WINDOW) | changes
    return nircam_detector(CALIBRATION, SUBARRAY, **settings)


def read(planes, detector, header=HEADER, **options):
    return read_nircam_frame(planes, header, detector, **(NAMES | options))


def light_on(detector):
    """The electrons of ``light_map`` on the charge grid of a detector."""
    (ny, nx), (y, x) = detector.charge_grid.shape, detector.origin_yx
    margin = (ny - detector.grid.shape[0]) // 2
    image = np.pad(light_map() * flat_map(), margin)[y : y + ny, x : x + nx]
    return jnp.asarray(image * TIME_S)


def dense(noise):
    """The covariance that a ``GridNoise`` of one exposure stands for."""
    ny, nx = noise.after.shape[1:]
    margin = (noise.before.shape[1] - ny) // 2
    pixels = jnp.eye(noise.before[0].size).reshape(-1, *noise.before.shape[1:])
    if noise.kernel is not None:
        pixels = apply_kernel(pixels, noise.kernel)
    pixels = pixels[:, margin : margin + ny, margin : margin + nx]
    spread = np.asarray(pixels).reshape(len(pixels), -1).T
    covariance = (spread * np.ravel(noise.before)) @ spread.T
    covariance += np.diag(np.ravel(noise.after))
    if noise.offsets is not None:
        o = noise.offsets
        size = o.integrations * (ny + nx + 1)
        lines = o.images(jnp.eye(size)[None], (ny, nx))[0].reshape(-1, size)
        covariance += np.asarray(lines @ lines.T)
    return covariance


@pytest.mark.medium(reason="draws 1.9e7 reads and fits 600 frames")
def test_scatter_of_sampled_ramps_is_the_noise():
    """Fails if the noise is not the scatter of frames that a pipeline would deliver.

    600 frames of three ramps with jumps, saturation, a lost integration,
    a flat, coupling and offsets. A variance over ``R`` frames errs by sqrt(2 / R), and
    a mean over ``k`` pixels or lines by that over sqrt(k).
    """
    rng = np.random.default_rng(0)
    detector, flags = detector_of(), flag_map()
    options = dict(offsets=offsets_calibration())
    data = []
    for _ in range(3):
        groups = draw_ramps(rng, 200, light_map(), offsets=OFFSETS_E_PER_S)
        for planes in files(groups, flags):
            exposure, frame, noise = read(planes, detector, **options)
            data.append(np.asarray(frame.data))
    data = np.array(data)
    charge = light_on(detector)
    covariance = dense(noise(detector, charge, exposure.plan))

    # The two variances of the file give back every piece of every ramp.
    y, x = ORIGIN
    for at in np.ndindex(WINDOW):
        for i in range(N_INTS):
            truth = pieces_of(flags[i, :, y + at[0], x + at[1]])
            found = noise.pieces[i, :, at[0] + 1, at[1] + 1]
            assert sorted(b - a for a, b in truth) == sorted(found[found > 0].tolist())
    # The mean of the flat is in the gain of the detector and not in the file's.
    assert abs(float(noise.pipeline_gain_ratio) - 1) < 0.01

    def check(cell, ratios):
        z = NormalDist().inv_cdf(1 - DECISIONS[cell].tail_level)
        error = np.sqrt(2 / len(data) / np.size(ratios))
        assert abs(np.mean(ratios) - 1) < z * error, cell

    mean = np.asarray(detector.read_out(charge, exposure.plan))
    pulls = (data.mean(0) - mean).ravel() / np.sqrt(np.diag(covariance) / len(data))
    check("mean", 1 + pulls * np.sqrt(2 / len(data)))
    variance = data.var(0, ddof=1).ravel() / np.diag(covariance)
    lossy = damaged().ravel()
    assert lossy.sum() == 14
    check("whole", variance[~lossy])
    check("lossy", variance[lossy])
    rows, columns = np.indices(WINDOW)
    apertures = [np.hypot(rows - 5, columns - 5.6) <= radius for radius in (2.5, 4)]
    sums = dict(
        row=[rows == k for k in range(WINDOW[0])],
        column=[columns == k for k in range(WINDOW[1])],
        core=apertures[:1],
        aperture=apertures[1:],
    )
    for cell, masks in sums.items():
        weights = np.array(masks).reshape(len(masks), -1) * 1.0
        totals = (data.reshape(len(data), -1) @ weights.T).var(axis=0, ddof=1)
        check(cell, totals / np.sum(weights @ covariance * weights, axis=1))


def weights_by_hand(flags, rate, noise, old_weights):
    """Weights of an average slope on each electron, by read, and its read variance."""
    step = N_FRAMES + GAP
    parts, shares = [], []
    for i in range(N_INTS):
        slope, total = np.zeros((N_INTS, N_GROUPS)), 0
        for a, b in pieces_of(flags[i]):
            m = b - a
            signal = rate * GROUP_TIME_S * (m - 1)
            ratio = signal / np.sqrt(noise**2 + signal)
            power = (0, 0.4, 1, 3, 6, 10)[int(np.sum(ratio >= [5, 10, 20, 50, 100]))]
            x = np.arange(m) - (m - 1) / 2
            w = np.abs(x) ** power * x
            share = m**3 - m
            if old_weights:
                share = 1 / (12 * noise**2 / share + signal / (m - 1) ** 2)
            slope[i, a:b] += share * w / (w @ x)
            total += share
        parts.append(slope / max(total, 1e-300))
        shares.append(sum((b - a) ** 3 - (b - a) for a, b in pieces_of(flags[i])))
    groups = np.tensordot(np.array(shares) / sum(shares), parts, 1) / GROUP_TIME_S
    electrons = np.zeros((N_INTS, (N_GROUPS - 1) * step + N_FRAMES))
    for g in range(N_GROUPS):
        for read in range(N_FRAMES):
            electrons[:, : g * step + read + 1] += groups[:, g, None] / N_FRAMES
    return electrons.ravel(), np.sum(groups**2) * noise**2


@pytest.mark.parametrize("version", ["2.0.1", "3.0.0"])
def test_covariance_of_coupled_slopes(version):
    """Fails if a jump, a weight or the coupling enters the covariance wrongly.

    The covariance is written out from the weights of each pixel's slope on every
    electron. The library lets a pixel's charge carry that pixel's weights to its
    neighbors, which costs up to 1.2 percent of the variance of a sum around saturated
    pixels, and nothing where neighbors weight their ramps alike.
    """
    old = version < "3"
    flags, detector = flag_map(), detector_of(origin_yx=(0, 0), shape=None)
    planes = one_file(flags, old_weights=old)
    exposure, _, noise = read(planes, detector, HEADER | {"CAL_VER": version})
    ours = dense(noise(detector, light_on(detector), exposure.plan))

    kernel = detector.hardware.ipc.kernel
    rate = light_map() * flat_map()
    seen = np.asarray(apply_kernel(jnp.asarray(rate), kernel))
    weights, read_noise = zip(
        *(
            weights_by_hand(flags[:, :, y, x], seen[y, x], read_map()[y, x], old)
            for y, x in np.ndindex(SHAPE)
        ),
        strict=True,
    )
    weights = np.array(weights)
    coupled = apply_kernel(jnp.eye(rate.size).reshape(-1, *SHAPE), kernel)
    coupled = np.asarray(coupled).reshape(rate.size, -1).T
    truth = (coupled * rate.ravel()) @ coupled.T * (weights @ weights.T) * FRAME_TIME_S
    truth = (truth + np.diag(read_noise)) * TIME_S**2

    ratio = np.diag(ours) / np.diag(truth)
    assert abs(ratio - 1).max() < 5e-4
    rows, columns = np.indices(SHAPE)
    lines = [rows == k for k in range(SHAPE[0])]
    lines += [columns == k for k in range(SHAPE[1])]
    lines += [np.hypot(rows - 8.2, columns - 7.6) <= radius for radius in (1.5, 4)]
    for mask in lines:
        w = mask.ravel() * 1.0
        assert abs(w @ ours @ w / (w @ truth @ w) - 1) < 0.013


def test_average_of_the_pipeline():
    """Fails if a file with one plane is read as if it held one integration.

    Its slopes are those of the average made here. A pixel that lost nothing has the
    same noise. In the others the likeliest loss is guessed, against the read noise of
    the array. Here that puts the variance off by 18 percent at most, and by a third
    where one integration is lost and the others saturate.
    """
    detector, flags = detector_of(), flag_map()
    options = dict(offsets=offsets_calibration())
    split = read(one_file(flags), detector, **options)
    whole = read(one_file(flags, average=True), detector, **options)
    np.testing.assert_allclose(whole.frame.data, split.frame.data, rtol=1e-6)
    np.testing.assert_array_equal(whole.frame.status, split.frame.status)

    charge, plan = light_on(detector), split.exposure.plan
    ours, theirs = (
        part.noise(detector, charge, plan, one_set_of_offsets=True)
        for part in (whole, split)
    )
    ratio = np.asarray(ours.variance / theirs.variance)[0]
    clean = ~damaged()
    # A guess reaches the neighbors through the square of the coupling.
    np.testing.assert_allclose(ratio[clean], 1, rtol=1e-4)
    for y, x in np.argwhere(~clean):
        limit = 0.35 if (y + ORIGIN[0], x + ORIGIN[1]) == (7, 8) else 0.2
        assert abs(ratio[y, x] - 1) < limit


def test_offsets_are_those_of_a_coadd():
    """Fails if the offsets of the integrations do not average as in chargedup.

    ``RowCoadd`` has the exact density of a coadd with row offsets and different weights
    in every pixel, in e/s. Coupling and the other offsets are switched off.
    """
    detector = eqx.tree_at(lambda d: d.hardware.ipc, detector_of(), None)
    planes = one_file(flag_map())
    row = 0.3
    calibration = dataclasses.replace(
        offsets_calibration(), offsets=RateOffsets(row, 0)
    )
    exposure, frame, noise = read(planes, detector, offsets=calibration)
    charge = light_on(detector_of())[1:-1, 1:-1]
    grid = noise(detector, charge, exposure.plan)
    # The gain of the detector holds the mean of the flat.
    row *= float(detector.hardware.gain_e_per_dn) / GAIN

    y, x = (slice(o, o + n) for o, n in zip(ORIGIN, WINDOW, strict=True))
    lost, read_noise = planes["dq"] & UNUSABLE != 0, planes["var_rnoise"]
    weights = np.where(lost, 0, 1 / np.where(lost, 1, read_noise))[:, y, x]
    independent = (grid.before + grid.after)[0] / TIME_S**2
    coadd = RowCoadd(weights, independent, row**2)
    np.testing.assert_allclose(grid.offsets.weights[0], coadd.weights, rtol=1e-6)
    mean = detector.read_out(charge, exposure.plan)
    law = law_of(mean, frame.status, grid)
    score = law.given(frame.data[None], frame.status[None])
    expected = coadd.log_prob((frame.data - mean) / TIME_S)
    expected -= mean.size * np.log(TIME_S)
    np.testing.assert_allclose(score.log_prob, expected, rtol=1e-7)

    # Without light the weights are even. A jump in the middle of 8 groups makes the
    # offsets of that integration (8^3 - 8) / 2 / (4^3 - 4) times as large in variance.
    y, x = (a - o for a, o in zip((5, 5), ORIGIN, strict=True))
    quiet = dataclasses.replace(noise, offsets_e_per_s=None)
    more = noise(detector, 0 * charge, exposure.plan).after
    more = (more - quiet(detector, 0 * charge, exposure.plan).after)[0, y, x]
    h = weights[:, y, x] / weights[:, y, x].sum()
    expected = h[0] ** 2 * (504 / 120 - 1) * (row * TIME_S) ** 2
    assert abs(more / expected - 1) < 1e-5

    # One set for all integrations keeps each variance and each covariance with a pixel
    # that lost nothing.
    pooled = noise(detector, charge, exposure.plan, one_set_of_offsets=True)
    full, short = dense(grid), dense(pooled)
    lossy = damaged().ravel()
    apart = (lossy[:, None] & lossy) & ~np.eye(lossy.size, dtype=bool)
    np.testing.assert_allclose(short[~apart], full[~apart], rtol=1e-6)
    assert abs(short - full).max() < 0.5 * (row * TIME_S) ** 2


def law_of(mean, status, noise):
    """The law of one frame that shares nothing with another."""
    nobody = Gaussian((), jnp.zeros(0), jnp.zeros((0, 0)))
    response = jnp.zeros((1, *mean.shape, 0))
    return SetLaw(mean[None], status[None], noise, None, response, nobody, ((),))


def test_a_flagged_pixel_still_feeds_its_neighbors():
    """Fails if rejecting a read also removes the charge that couples to the next one.

    The score is that of the dense covariance of the recorded pixels.
    """
    detector, bright = detector_of(), (8 - ORIGIN[0], 9 - ORIGIN[1])
    planes = one_file(0 * flag_map())
    exposure, _, noise = read(planes, detector)
    planes["dq"][:, 8, 9] = UNUSABLE
    planes["sci"][:, 8, 9] = np.nan
    planes["var_rnoise"][:, 8, 9] = planes["var_poisson"][:, 8, 9] = 0
    _, hurt, after = read(planes, detector)
    charge = light_on(detector)
    before, after = (n(detector, charge, exposure.plan) for n in (noise, after))
    np.testing.assert_allclose(after.before, before.before, rtol=1e-12)
    others = np.ones(WINDOW, dtype=bool)
    others[bright] = False
    np.testing.assert_allclose(
        after.after[0][others], before.after[0][others], rtol=1e-12
    )
    np.testing.assert_array_equal(is_unknown(hurt.status), ~others)

    mean = detector.read_out(charge, exposure.plan)
    score = law_of(mean, jnp.zeros(WINDOW, int), after).given(
        hurt.data[None], hurt.status[None]
    )
    use = others.ravel()
    covariance = dense(after)[np.ix_(use, use)]
    expected = multivariate_normal(np.ravel(mean)[use], covariance).logpdf(
        np.ravel(hurt.data)[use]
    )
    assert abs(float(score.log_prob) - expected) < 1e-5 + 2 * float(score.error)


def test_a_star_of_known_flux():
    """Fails if gain, flat, pixel area or PHOTMJSR enters twice or not at all.

    By hand: 3 mJy over the solid angle of a pixel is a brightness in MJy/sr, divided by
    PHOTMJSR counts/s, times the gain electrons/s. The same star as a photon flux, with
    h written out, goes through the zero point.
    """
    flux_jy = 3e-3
    counts_per_s = flux_jy / CALIBRATION.pixar_sr / 1e6 / PHOTMJSR
    electrons = counts_per_s * GAIN * TIME_S

    detector = detector_of(flat=None, origin_yx=(0, 0), shape=None)
    y, x = np.indices(SHAPE)
    spot = np.exp(-((y - 8) ** 2 + (x - 8) ** 2) / 3)
    spot /= spot.sum()
    image = spot * flux_jy / 1e6 / CALIBRATION.pixar_sr
    planes = dict(sci=image, dq=np.zeros(SHAPE, np.uint32))
    planes |= dict(var_rnoise=np.ones(SHAPE), var_poisson=image)
    frame = read(planes, detector).frame
    assert abs(float(frame.data.sum()) / electrons - 1) < 1e-6

    curve = Transmission([3880.0, 4300.0, 5000.0], [0.4, 1.0, 0.7])
    rule = BandRule.from_band(Band(3880.0, 5000.0), curve)
    zero_point = nircam_zero_point(CALIBRATION, detector, curve, fraction_passed=None)
    photons_per_s_m2_nm = flux_jy * 1e-26 / (6.62607015e-34 * rule.nodes_nm)
    rate = rule.weights_nm * photons_per_s_m2_nm
    rate = rate @ zero_point.electrons_per_photon_m2(rule.nodes_nm)
    assert abs(float(rate) * TIME_S / electrons - 1) < 1e-6

    # That light through the detector is the image, and the file of it gives it back.
    detector = detector_of(oversample=2, origin_yx=(0, 0), shape=None)
    cells = detector.cells()
    u, v = cells.coordinates()
    width = 1.2 * detector.grid.basis[0][0]
    density = np.exp(-(u**2 + v**2) / 2 / width**2) / (2 * np.pi * width**2)
    light = Image(
        jnp.asarray(density) * electrons,
        jnp.zeros(cells.shape, jnp.int32),
        cells,
        (),
        "density",
        0.99 / detector.grid.basis[0][0],
    )
    plan = FramePlan(TIME_S / N_INTS, N_INTS)
    recorded = np.asarray(detector.read_out(detector.gather(light).data, plan))
    flat = np.asarray(detector.hardware.flat)
    # The coupling does not commute with the flat.
    assert abs((recorded / flat).sum() / electrons - 1) < 1e-4
    gain = float(detector.hardware.gain_e_per_dn)
    planes["sci"] = recorded / flat / gain / TIME_S * PHOTMJSR
    np.testing.assert_allclose(read(planes, detector).frame.data, recorded, rtol=1e-12)


def test_a_file_becomes_an_exposure(tmp_path):
    """Fails if a keyword, an extension or the byte order of a file is misread.

    515.4 s is the time of five groups of MEDIUM8 on the full detector in the table of
    readout patterns in the NIRCam documentation. The roll is the angle in the rotation
    matrix of the pipeline, ROLL_REF - VPARITY * V3I_YANG.
    """
    frame_time_s = 10.73677
    timing = dict(NGROUPS=5, NINTS=2, NFRAMES=8, GROUPGAP=2, TFRAME=frame_time_s)
    header = HEADER | timing | {"TGROUP": 10 * frame_time_s}
    rng = np.random.default_rng(0)
    planes = {
        name: rng.uniform(1, 2, (2, *SHAPE)).astype(">f4")
        for name in ("sci", "var_poisson", "var_rnoise")
    }
    planes["dq"] = np.zeros((2, *SHAPE), np.uint32)
    planes["dq"][:, 5, 5] = 1 << NIRCAM_FLAGS["REFERENCE_PIXEL"]
    in_sci = ("BUNIT", "PHOTMJSR", "ROLL_REF", "V3I_YANG", "VPARITY")
    hdus = [fits.PrimaryHDU()]
    hdus += [fits.ImageHDU(plane, name=name) for name, plane in planes.items()]
    file = fits.HDUList(hdus)
    for key, value in header.items():
        file["SCI" if key in in_sci else 0].header[key] = value
    file.writeto(tmp_path / "calints.fits")

    exposure, frame, noise = read_nircam_frame(
        *open_nircam_file(tmp_path / "calints.fits"), detector_of(), **NAMES
    )
    direct = read(planes, detector_of(), header)
    np.testing.assert_array_equal(frame.data, direct.frame.data)
    assert abs(float(exposure.plan.frame_time_s) - 515.4) < 0.05
    assert int(exposure.plan.n_frames) == 2
    assert float(exposure.pointing.roll_deg) == pytest.approx(70.9)
    assert exposure.start.scale == "utc"
    assert exposure.start.jd1 + exposure.start.jd2 == 2460252.75
    assert (exposure.identity, exposure.target) == ("roll 1", "star")
    assert bool(is_unknown(frame.status[5 - ORIGIN[0], 5 - ORIGIN[1]]))
    assert int(is_unknown(frame.status).sum()) == 1
    assert noise.pieces.shape[0] == 2


def test_flags_are_unknown_or_reported(monkeypatch):
    """Fails if a rejected value reaches a fit, or a good slope with a flag is lost.

    Two marks of the register stand in for the two reasons that the reader reports.
    """
    monkeypatch.setattr(nircam_frames, "GROUPS_LEFT_OUT", DISK_LEFT_OUT)
    monkeypatch.setattr(nircam_frames, "SUSPECT", BLUR_LEFT_OUT)
    detector = detector_of(origin_yx=(0, 0), shape=None)
    planes = one_file(flag_map())
    names = ("DO_NOT_USE", "UNRELIABLE_SLOPE", "HOT", "JUMP_DET", "REFERENCE_PIXEL")
    for x, name in enumerate(names):
        planes["dq"][:, 0, x] = 1 << NIRCAM_FLAGS[name]
    status = np.asarray(read(planes, detector).frame.status)
    assert is_unknown(status[0, :5]).tolist() == [True, True, False, False, True]
    assert status[0, 0] & REJECTED and status[0, 2] == BLUR_LEFT_OUT
    # A jump that cost nothing is not reported. One that did is, and a lost integration.
    assert status[0, 3] == 0
    assert status[5, 5] == status[6, 11] == DISK_LEFT_OUT
    chosen = read(planes, detector, unknown_flags=("DO_NOT_USE", "HOT")).frame.status
    assert is_unknown(chosen[0, :5]).tolist() == [True, False, True, False, False]


def test_noise_follows_the_light_it_is_given():
    """Fails if a compiled, mapped or differentiated noise is another one."""
    detector = detector_of()
    planes = one_file(flag_map())
    exposure, _, noise = read(planes, detector, offsets=offsets_calibration())
    plan, charge = exposure.plan, light_on(detector)
    plain = noise(detector, charge, plan)
    compiled = eqx.filter_jit(lambda n, d, q, p: n(d, q, p))
    batch = jnp.stack([charge, 1.01 * charge])
    mapped = eqx.filter_vmap(lambda q: noise(detector, q, plan))(batch)
    for other in (
        compiled(noise, detector, charge, plan),
        jax.tree.map(lambda leaf: leaf[0], mapped),
    ):
        for a, b in zip(jax.tree.leaves(other), jax.tree.leaves(plain), strict=True):
            np.testing.assert_allclose(a, b, rtol=0, atol=float(ulps(16, jnp.max(b))))

    # Between two powers of the weights the photon variance is linear in the light.
    _, slope = jax.jvp(lambda q: noise(detector, q, plan).before, (charge,), (charge,))
    np.testing.assert_allclose(slope, plain.before, rtol=1e-12)
    scaled = read(planes, detector, read_variance_scale=0.7).noise(
        detector, charge, plan
    )
    calm = dataclasses.replace(noise, offsets_e_per_s=None)(detector, charge, plan)
    np.testing.assert_allclose(scaled.after, 0.7 * calm.after, rtol=1e-12)
    np.testing.assert_allclose(scaled.before, calm.before, rtol=1e-12)
    dark = dataclasses.replace(noise, dark_e_per_s=noise.dark_e_per_s + 0.03)
    extra = dark(detector, 0 * charge, plan).before
    np.testing.assert_allclose(
        extra, noise(detector, 0 * charge + 0.03 * TIME_S, plan).before, rtol=1e-12
    )


@pytest.mark.parametrize("pattern", [(5, 1, 0), (10, 8, 2), (6, 8, 12)])
def test_factors_of_an_unbroken_ramp(pattern):
    """Fails if averaged or skipped reads enter the variances wrongly.

    With equal weights the slope is that of ``chargedup.RampReadout``, which carries the
    covariance of the reads.
    """
    n_groups, n_frames, gap = pattern
    photon, read_noise = _slope_factors(n_groups, n_frames, n_frames + gap)
    ramp = RampReadout(n_groups, n_frames, gap)
    plan = FramePlan(1.0, 1)
    # The record there is the slope times the time between the outer groups.
    scale = (n_groups - 1) ** 2 * (n_frames + gap) / ramp.frames_per_ramp
    expected = ramp.variance_per_electron(plan) / ramp.frames_per_ramp
    np.testing.assert_allclose(
        photon[-1, 0] * scale / ramp.frames_per_ramp, expected, rtol=1e-12
    )
    expected = ramp.read_variance(plan, jnp.ones(()), jnp.sqrt(n_frames * 1.0))
    np.testing.assert_allclose(
        read_noise[-1, 0] * (n_groups - 1) ** 2, expected, rtol=1e-12
    )


def test_refusals():
    """Fails if a frame that does not fit its header or detector gives numbers."""
    detector, bare = detector_of(), detector_of(flat=None)
    planes = one_file(flag_map())
    other = dataclasses.replace(offsets_calibration(), n_groups=5)
    cut = {name: plane[:, 1:] for name, plane in planes.items()}
    cases = [
        ("not 5 frames", planes, detector, {"TGROUP": 9.0}, {}),
        ("one group", planes, detector, {"NGROUPS": 1}, {}),
        ("3 planes for 4", planes, detector, {"NINTS": 4}, {}),
        ("not divided", planes, detector, {"S_FLAT": "SKIPPED"}, {}),
        ("BUNIT", planes, detector, {"BUNIT": "Jy"}, {}),
        ("east left", planes, detector, {"VPARITY": 1}, {}),
        ("measured with", planes, detector, {}, {"offsets": other}),
        ("expected planes", cut, detector, {}, {}),
        ("kept all", planes | {"dq": planes["dq"] | JUMP}, detector, {}, {}),
    ]
    for message, arrays, camera, changes, options in cases:
        with pytest.raises(ValueError, match=message):
            read(arrays, camera, HEADER | changes, **options)
    read(planes, bare, HEADER | {"S_FLAT": "SKIPPED"})
