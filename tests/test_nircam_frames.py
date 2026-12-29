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
from chargedup import RampReadout
from chargedup.coupling import apply_kernel
from hwoutils.constants import arcsec2rad
from hwoutils.status import GROUPS_LEFT_OUT, REJECTED, SUSPECT, is_unknown
from hwoutils.testing import ulps
from optixstuff import Band, FramePlan
from optixstuff.light import BandRule, Image
from optixstuff.spectral import Transmission
from priorities import Gaussian, SetLaw
from scipy.stats import multivariate_normal
from test_error_budget_registry import SLOPE_CELLS, register

from instrumentarium import (
    NRCALONG_F444W_MASK335R_HEADER,
    SUB320A335R,
    ReadNoiseCalibration,
    nircam_frames,
)
from instrumentarium.nircam_flags import NIRCAM_FLAGS
from instrumentarium.nircam_frames import (
    NIRCamHeader,
    _slope_factors,
    nircam_detector,
    nircam_zero_point,
    open_nircam_file,
    read_nircam_frame,
)
from instrumentarium.nircam_readout import (
    NIRCAM_FULL_WELL_E,
    ReadOffsetRms,
    _photon_slope,
)

DECISIONS = {
    cell: register(f"slope scatter {cell}", tails=2, level=1e-4 / len(SLOPE_CELLS))
    for cell in SLOPE_CELLS
}
SHAPE = (16, 18)
ORIGIN, WINDOW = (3, 2), (11, 13)
CRPIX = (9.2, 7.6)
SUBARRAY = dataclasses.replace(
    SUB320A335R, name="synthetic", shape=SHAPE, mask_crpix=CRPIX
)
# The reads that are drawn here get their noise after the coupling.
CALIBRATION = dataclasses.replace(
    NRCALONG_F444W_MASK335R_HEADER, diffusion_sigma_um=2.0, read_noise_couples=False
)
GAIN, PHOTMJSR = CALIBRATION.gain_e_per_dn, CALIBRATION.photmjsr
N_GROUPS, N_FRAMES, GAP, N_INTS = 8, 4, 1, 3
FRAME_TIME_S = SUBARRAY.frame_time_s
GROUP_TIME_S = (N_FRAMES + GAP) * FRAME_TIME_S
TIME_S = N_INTS * ((N_GROUPS - 1) * GROUP_TIME_S + N_FRAMES * FRAME_TIME_S)
UNUSABLE, SATURATED, JUMP = 1, 2, 4
HEADER = {
    "CRPIX1": CRPIX[0],
    "CRPIX2": CRPIX[1],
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
LEVEL_E_PER_S = 0.25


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
        # An offset is a rate that lasts an integration, new in the next one.
        elapsed = GROUP_TIME_S * np.arange(N_GROUPS)[:, None, None]
        signs = 1 - 2 * (np.arange(SHAPE[1]) % 2)
        lines = (((SHAPE[0], 1), 1), ((1, SHAPE[1]), 1), ((1, 1), signs))
        lines += (((1, 1), 1),)
        for width, (size, pattern) in zip(offsets, lines, strict=False):
            drawn = rng.normal(size=(repeats, N_INTS, 1, *size))
            groups += drawn * pattern * width * elapsed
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


def files(groups, flags, *, old_weights=False):
    """Yield the planes of one calibrated file for each repeat."""
    top, both, read, photons = fit_ramps(groups, flags, old_weights=old_weights)
    dq = np.bitwise_or.reduce(flags, axis=1)
    lost = np.all(flags & SATURATED, axis=1)
    dq = dq | np.where(lost, UNUSABLE, 0)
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
        yield planes


def one_file(flags, **options):
    """The planes of one frame, the same at every call."""
    groups = draw_ramps(np.random.default_rng(0), 1, light_map())
    return next(files(groups, flags, **options))


def offsets_calibration():
    """The offsets as they are measured, in counts times the flat over its mean."""
    widths = np.array(OFFSETS_E_PER_S) / flat_map().mean()
    level = LEVEL_E_PER_S / flat_map().mean()
    known = (GAIN, SUBARRAY, "SHALLOW4", N_GROUPS)
    return ReadNoiseCalibration(
        ReadOffsetRms(*widths), 1, 0, 1, 1, *known, level_rms=level
    )


def detector_of(**changes):
    settings = dict(flat=flat_map(), origin_yx=ORIGIN, shape=WINDOW) | changes
    return nircam_detector(CALIBRATION, SUBARRAY, **settings)


def read(planes, detector, header=HEADER, **options):
    known = (detector, CALIBRATION, SUBARRAY)
    options = {"noise_calibration": "file"} | NAMES | options
    return read_nircam_frame(planes, header, *known, **options)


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
        size = o.integrations * o.count((ny, nx))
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
    options = dict(noise_calibration=offsets_calibration())
    data = []
    for _ in range(3):
        widths = (*OFFSETS_E_PER_S, LEVEL_E_PER_S)
        groups = draw_ramps(rng, 200, light_map(), offsets=widths)
        for planes in files(groups, flags):
            exposure, frame = read(planes, detector, **options)
            data.append(np.asarray(frame.data))
    data = np.array(data)
    charge = light_on(detector)
    noise = exposure.noise
    covariance = dense(noise(detector, charge, exposure.plan))

    # The two variances of the file give back every piece of every ramp.
    y, x = ORIGIN
    for at in np.ndindex(WINDOW):
        for i in range(N_INTS):
            truth = pieces_of(flags[i, :, y + at[0], x + at[1]])
            found = noise.pieces[i, :, at[0] + 1, at[1] + 1]
            assert sorted(b - a for a, b in truth) == sorted(found[found > 0].tolist())

    def check(cell, ratios):
        z = NormalDist().inv_cdf(1 - DECISIONS[cell].tail_level)
        error = np.sqrt(2 / len(data) / np.size(ratios))
        assert abs(np.mean(ratios) - 1) < z * error, cell

    mean = np.asarray(detector.read_out(charge, exposure.plan))
    sigma = np.sqrt(np.diag(covariance))
    pulls = (data.mean(0) - mean).ravel() / (sigma / np.sqrt(len(data)))
    # The offsets are shared, so the pulls of the pixels are not independent.
    together = np.sqrt(np.sum(covariance / np.outer(sigma, sigma))) / pulls.size
    check("mean", 1 + pulls.mean() / together * np.sqrt(2 / len(data)))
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


def slope_by_hand(flags, rate, noise, old_weights=False):
    """Weights of an average slope on every group, (integration, group), per second."""
    parts, shares = [], []
    for i in range(N_INTS):
        slope, total = np.zeros(N_GROUPS), 0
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
            slope[a:b] = share * w / (w @ x)
            total += share
        parts.append(slope / max(total, 1e-300))
        shares.append(sum((b - a) ** 3 - (b - a) for a, b in pieces_of(flags[i])))
    return np.array(shares)[:, None] / sum(shares) * parts / GROUP_TIME_S


def slopes_by_hand(shape, origin, light, old_weights=False):
    """``slope_by_hand`` of the pixels of a window, (pixel, integration, group)."""
    kernel = jnp.asarray(CALIBRATION.coupling_kernel())
    seen = np.asarray(apply_kernel(jnp.asarray(light * flat_map()), kernel))
    at = [(y + origin[0], x + origin[1]) for y, x in np.ndindex(shape)]
    flags, noise = flag_map(), read_map()
    return np.array(
        [slope_by_hand(flags[:, :, *p], seen[p], noise[p], old_weights) for p in at]
    )


@pytest.mark.parametrize("version", ["2.0.1", "3.0.0rc1"])
def test_covariance_of_coupled_slopes(version):
    """Fails if a jump, a weight or the coupling enters the covariance wrongly.

    The covariance is written out from the weights of each pixel's slope on every
    electron. The library lets a pixel's charge carry that pixel's weights to its
    neighbors, which costs up to 1.2 percent of the variance of a sum around saturated
    pixels, and nothing where neighbors weight their ramps alike.
    """
    old = version == "2.0.1"  # the last one with the old weights
    flags, detector = flag_map(), detector_of(origin_yx=(0, 0), shape=None)
    planes = one_file(flags, old_weights=old)
    exposure, _ = read(planes, detector, HEADER | {"CAL_VER": version})
    ours = dense(exposure.noise(detector, light_on(detector), exposure.plan))

    slopes = slopes_by_hand(SHAPE, (0, 0), light_map(), old)
    step = N_FRAMES + GAP
    electrons = np.zeros((*slopes.shape[:2], (N_GROUPS - 1) * step + N_FRAMES))
    for g, k in np.ndindex(N_GROUPS, N_FRAMES):
        electrons[..., : g * step + k + 1] += slopes[:, :, g, None] / N_FRAMES
    electrons = electrons.reshape(len(slopes), -1)
    rate = (light_map() * flat_map()).ravel()
    pixels = jnp.eye(rate.size).reshape(-1, *SHAPE)
    coupled = np.asarray(apply_kernel(pixels, detector.hardware.ipc.kernel))
    coupled = coupled.reshape(rate.size, -1).T
    truth = (coupled * rate) @ coupled.T * (electrons @ electrons.T) * FRAME_TIME_S
    truth += np.diag(np.sum(slopes**2, axis=(1, 2)) * read_map().ravel() ** 2)
    truth *= TIME_S**2

    ratio = np.diag(ours) / np.diag(truth)
    assert abs(ratio - 1).max() < 5e-4
    rows, columns = np.indices(SHAPE)
    lines = [rows == k for k in range(SHAPE[0])]
    lines += [columns == k for k in range(SHAPE[1])]
    lines += [np.hypot(rows - 8.2, columns - 7.6) <= radius for radius in (1.5, 4)]
    for mask in lines:
        w = mask.ravel() * 1.0
        assert abs(w @ ours @ w / (w @ truth @ w) - 1) < 0.013


def test_coupled_read_has_no_negative_remainder():
    """Fails if equal integration weights give a negative offset variance."""
    detector = detector_of()
    shape = detector.charge_grid.shape
    noise = nircam_frames.SlopeNoise(
        jnp.full((6, 1, *shape), 4, dtype=jnp.int32),
        jnp.ones(shape),
        jnp.zeros(()),
        {
            name: jnp.asarray(value, dtype=jnp.ones(()).dtype)
            for name, value in {"row": 0.35, "column": 0.0, "alternating": 0.0}.items()
        },
        jnp.ones(()),
        *map(jnp.asarray, _slope_factors(4, 1, 1)),
        False,
        read_couples=True,
    )
    found = eqx.filter_jit(type(noise).__call__)(
        noise, detector, jnp.zeros(shape), FramePlan(4.0, 6)
    )
    assert jnp.all(found.after >= 0)


def test_read_noise_that_passes_the_coupling():
    """Fails if a pixel does not keep its read noise, or neighbors share another part.

    By hand, the noise in front of the coupling is the read noise over ``sum(K^2)``, and
    two pixels share what the kernel brings them from the same ones. A detector of which
    nobody says so keeps independent reads.
    """
    detector, planes = detector_of(), one_file(0 * flag_map())
    coupled = dataclasses.replace(CALIBRATION, read_noise_couples=True)
    dark, plan = 0 * light_on(detector), FramePlan(TIME_S / N_INTS, N_INTS)
    options = dict(noise_calibration="file") | NAMES
    noises = [
        read_nircam_frame(planes, HEADER, detector, known, SUBARRAY, **options)[0].noise
        for known in (coupled, CALIBRATION)
    ]
    ours, alone = (dense(noise(detector, dark, plan)) for noise in noises)
    assert NIRCamHeader.read_noise_couples is False
    np.testing.assert_array_equal(alone, np.diag(np.diag(alone)))
    kernel, read = CALIBRATION.coupling_kernel(), np.asarray(noises[1].read_variance_e2)
    y, x = np.indices(WINDOW).reshape(2, -1, 1)
    # The charge has a margin of one pixel.
    from_y, from_x = np.indices(read.shape).reshape(2, 1, -1) - 1
    dy, dx = y - from_y, x - from_x
    near = (abs(dy) <= 1) & (abs(dx) <= 1)
    taken = np.where(near, kernel[near * dy + 1, near * dx + 1], 0) / np.sqrt(
        np.sum(kernel**2)
    )
    read = read * alone[0, 0] / read[1, 1]
    expected = (taken * read.ravel()) @ taken.T
    np.testing.assert_allclose(ours, expected, rtol=0, atol=1e-6 * read.max())


@pytest.mark.parametrize("light", [0, 1])
def test_offsets_of_lines(light, monkeypatch):
    """Fails if a variance, or a covariance with a whole faint pixel, is not exact.

    By hand, each integration has its own offsets, rates that a slope takes up in full
    whatever its weights on the groups, by the share that the integration has in the
    slope of the pixel. Two pixels that both lost groups are given the
    covariance of whole ones, and share none if they have no integration in common.
    """
    detector, planes = detector_of(), one_file(flag_map())
    measured, part = offsets_calibration(), 0.08
    offsets = dataclasses.replace(measured.offsets, part_rms=part / flat_map().mean())
    measured = dataclasses.replace(measured, offsets=offsets)
    monkeypatch.setattr(nircam_frames, "PART_COLUMNS", 4)
    exposure, _ = read(planes, detector, noise_calibration=measured)
    noise = exposure.noise
    quiet = dataclasses.replace(noise, offsets_e_per_s=None)
    charge = light * light_on(detector)
    with pytest.raises(ValueError, match="part_columns"):
        dataclasses.replace(noise, part_columns=0)(detector, charge, exposure.plan)
    ours, others = (dense(n(detector, charge, exposure.plan)) for n in (noise, quiet))
    y, x = np.indices(WINDOW).reshape(2, -1)
    signs = 1 - 2 * (x % 2)
    row, column, alternating = (np.array(OFFSETS_E_PER_S) * TIME_S) ** 2
    shared = row * (y == y[:, None]) + column * (x == x[:, None])
    shared = shared + alternating * signs * signs[:, None]
    shared = shared + (LEVEL_E_PER_S * TIME_S) ** 2
    same_part = (y == y[:, None]) & (x // 4 == x[:, None] // 4)
    shared = shared + (part * TIME_S) ** 2 * same_part

    slopes = slopes_by_hand(WINDOW, ORIGIN, light * light_map())
    elapsed = GROUP_TIME_S * np.arange(N_GROUPS)
    shares = slopes.reshape(y.size, N_INTS, N_GROUPS) @ elapsed
    overlap = shares @ shares.T
    whole = ~damaged().ravel() & (light == 0)
    exact = whole | whole[:, None] | np.eye(y.size, dtype=bool)
    expected = shared * np.where(exact, overlap, 1 / N_INTS)
    np.testing.assert_allclose(ours - others, expected, rtol=0, atol=1e-6 * row)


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
    exposure, _ = read(planes, detector)
    planes["dq"][:, 8, 9] = UNUSABLE
    planes["sci"][:, 8, 9] = np.nan
    planes["var_rnoise"][:, 8, 9] = planes["var_poisson"][:, 8, 9] = 0
    other, hurt = read(planes, detector)
    charge = light_on(detector)
    before, after = (e.noise(detector, charge, e.plan) for e in (exposure, other))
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

    By hand: 3 mJy over the PIXAR_SR of the calibration is a brightness in MJy/sr,
    divided by PHOTMJSR counts/s, times the gain electrons/s. In a file the light of a
    pixel is over the area of that pixel, because the flat has it. The same star as a
    photon flux, with h written out, goes through the zero point.
    """
    flux_jy = 3e-3
    counts_per_s = flux_jy / CALIBRATION.pixar_sr / 1e6 / PHOTMJSR
    electrons = counts_per_s * GAIN * TIME_S

    detector = detector_of(flat=None, origin_yx=(0, 0), shape=None)
    y, x = np.indices(SHAPE)
    spot = np.exp(-((y - 8) ** 2 + (x - 8) ** 2) / 3)
    spot /= spot.sum()
    pixel_sr = abs(np.linalg.det(detector.grid.basis)) * arcsec2rad**2
    image = spot * flux_jy / 1e6 / pixel_sr
    planes = dict(sci=image, dq=np.zeros(SHAPE, np.uint32))
    planes |= dict(var_rnoise=np.ones(SHAPE), var_poisson=image)
    planes = {name: np.stack([plane] * N_INTS) for name, plane in planes.items()}
    _, frame = read(planes, detector)
    assert abs(float(frame.data.sum()) / electrons - 1) < 1e-6
    # A file made with an older PHOTMJSR differs by that factor, which is undone.
    older = read(planes, detector, HEADER | {"PHOTMJSR": 1.1 * PHOTMJSR})[1].data
    np.testing.assert_allclose(1.1 * older, frame.data, rtol=1e-12)

    curve = Transmission([3880.0, 4300.0, 5000.0], [0.4, 1.0, 0.7])
    rule = BandRule.from_band(Band(3880.0, 5000.0), curve)
    zero_point = nircam_zero_point(
        CALIBRATION, detector, curve, stop_at_calibration=None
    )
    photons_per_s_m2_nm = flux_jy * 1e-26 / (6.62607015e-34 * rule.nodes_nm)
    rate = rule.weights_nm * photons_per_s_m2_nm
    rate = rate @ zero_point.electrons_per_photon_m2(rule)
    assert abs(float(rate) * TIME_S / electrons - 1) < 1e-6
    # A rate measured behind a stop that passes a quarter is four times that of no stop.
    behind = nircam_zero_point(CALIBRATION, detector, curve, stop_at_calibration=0.25)
    np.testing.assert_allclose(
        behind.electrons_per_photon_m2(rule),
        4 * zero_point.electrons_per_photon_m2(rule),
        rtol=1e-12,
    )

    # That light through the detector is the image, and the file of it gives it back.
    detector = detector_of(oversample=2, origin_yx=(0, 0), shape=None)
    cells = detector.cells()
    u, v = cells.coordinates()
    # The longer side of a pixel, which is not square.
    side = np.linalg.norm(detector.grid.basis, axis=0).max()
    width = 1.2 * side
    density = np.exp(-(u**2 + v**2) / 2 / width**2) / (2 * np.pi * width**2)
    light = Image(
        jnp.asarray(density) * electrons,
        jnp.zeros(cells.shape, jnp.int32),
        cells,
        (),
        "density",
        0.99 / side,
    )
    plan = FramePlan(TIME_S / N_INTS, N_INTS)
    recorded = np.asarray(detector.read_out(detector.gather(light).data, plan))
    # The coupling does not commute with the flat.
    flat = np.asarray(detector.hardware.flat)
    assert abs((recorded / flat).sum() / electrons - 1) < 1e-4
    image = recorded / flat_map() / GAIN / TIME_S * PHOTMJSR
    planes["sci"] = np.stack([image] * N_INTS)
    np.testing.assert_allclose(read(planes, detector)[1].data, recorded, rtol=1e-12)


def test_an_even_sky_is_the_reading_of_the_detector():
    """Fails if the area of a pixel is in the light and in the flat, or in neither.

    The pipeline divides by a flat that makes an even sky even, so a file of 1 MJy/sr is
    what the detector reads under that sky, with a flat and without one. A pixel behind
    335R has 0.55 percent less area than PIXAR_SR.
    """
    planes = one_file(0 * flag_map()) | {"sci": np.ones((N_INTS, *SHAPE))}
    for flat in (None, np.full(SHAPE, 0.9)):
        detector = detector_of(flat=flat)
        cells = detector.cells()
        curve = Transmission([3880.0, 5000.0], [1.0, 1.0])
        gain = nircam_zero_point(CALIBRATION, detector, curve, stop_at_calibration=None)
        sky = jnp.full(cells.shape, gain.electrons_per_s_per_jy * 1e6 * arcsec2rad**2)
        light = Image(sky, 0, cells, (), "density", 1.0)
        exposure, frame = read(planes, detector)
        charge = detector.gather(light).data * exposure.plan.live_time_s
        recorded = detector.read_out(charge, exposure.plan)
        np.testing.assert_allclose(frame.data, recorded, rtol=1e-10)


def suspects(frame):
    """The pixels that a frame marks as suspect."""
    marked = np.argwhere(np.asarray(frame.status) & SUSPECT)
    return {tuple(at) for at in marked.tolist()}


def test_one_bad_value_spoils_no_other_pixel():
    """Fails if a NaN, or a ramp in too many pieces, changes what is known elsewhere.

    The pixel with four pieces in one integration keeps the read noise of its other two,
    and its slopes are averaged by VAR_RNOISE. No way to lose groups fits it exactly.
    """
    flags, many = flag_map(), (4, 6)
    flags[1, [2, 4, 6], *many] = JUMP
    planes = one_file(flags)
    planes["var_poisson"][0, 12, 3] = np.nan
    exposure, frame = read(planes, detector_of())
    pieces = np.asarray(exposure.noise.pieces)[:, :, 1:-1, 1:-1]
    y, x = ORIGIN
    for at in np.ndindex(WINDOW):
        there = (at[0] + y, at[1] + x)
        if there != many:
            truth = [[b - a for a, b in pieces_of(f[:, *there])] for f in flags]
            found = [[m for m in p[:, *at].tolist() if m] for p in pieces]
            assert found == [sorted(p, reverse=True) for p in truth]
    at = (many[0] - y, many[1] - x)
    assert at in suspects(frame)
    read_e2 = float(exposure.noise.read_variance_e2[at[0] + 1, at[1] + 1])
    assert read_e2 == pytest.approx(read_map()[many] ** 2, rel=1e-6)
    slope, weight = planes["sci"][:, *many], 1 / planes["var_rnoise"][:, *many]
    electrons = slope @ weight / weight.sum() / PHOTMJSR * flat_map()[many] * GAIN
    assert float(frame.data[at]) == pytest.approx(electrons * TIME_S, rel=1e-6)


@pytest.mark.parametrize("header", [HEADER, HEADER | {"BUNIT": "DN/s", "S_FLAT": None}])
def test_electrons_are_the_recorded_ones(header):
    """Fails if a file before or after the flat field does not match its detector.

    Without a flat in the detector the frame of a divided file is the light itself, but
    for the area of a pixel, which the flat had. The pipeline divides by one where its
    flat has no value.
    """
    flat = flat_map()
    flat[5, 5], flat[6, 9] = 1, 1
    light = light_map() * flat * TIME_S
    counts = light / TIME_S / GAIN
    if header["S_FLAT"]:
        counts = counts / flat * PHOTMJSR
    planes = one_file(0 * flag_map()) | {"sci": np.stack([counts] * N_INTS)}
    y, x = (slice(o, o + n) for o, n in zip(ORIGIN, WINDOW, strict=True))
    if header["S_FLAT"]:
        _, even = read(planes, detector_of(flat=None), header)
        area = abs(np.linalg.det(SUBARRAY.pixel_basis_arcsec)) * arcsec2rad**2
        wanted = light / flat * area / CALIBRATION.pixar_sr
        np.testing.assert_allclose(even.data, wanted[y, x], rtol=1e-12)
    flat[5, 5], flat[6, 9] = 0, np.nan
    detector = detector_of(flat=flat)
    assert nircam_frames.nircam_timing(header, detector, SUBARRAY) == (
        N_FRAMES,
        N_FRAMES + GAP,
        GROUP_TIME_S,
        FRAME_TIME_S,
    )
    scale = nircam_frames.nircam_electron_rate_scale(header, detector, CALIBRATION)
    np.testing.assert_allclose(counts * scale * TIME_S, light, rtol=1e-12)
    _, frame = read(planes, detector, header)
    np.testing.assert_allclose(frame.data, light[y, x], rtol=1e-12)


def test_a_file_becomes_an_exposure(tmp_path):
    """Fails if a keyword, an extension or the byte order of a file is misread.

    515.4 s is the time of five groups of MEDIUM8 on the full detector in the table of
    readout patterns in the NIRCam documentation. The roll is the angle in the rotation
    matrix of the pipeline, ROLL_REF - VPARITY * V3I_YANG.
    """
    frame_time_s = 10.73677
    timing = dict(NGROUPS=5, NINTS=2, NFRAMES=8, GROUPGAP=2, READPATT="MEDIUM8")
    header = HEADER | timing | {"TFRAME": frame_time_s, "XOFFSET": 0.005}
    header["TGROUP"] = 10 * frame_time_s
    rng = np.random.default_rng(0)
    planes = {
        name: rng.uniform(1, 2, (2, *SHAPE)).astype(">f4")
        for name in ("sci", "var_poisson", "var_rnoise")
    }
    planes["dq"] = np.zeros((2, *SHAPE), np.uint32)
    planes["dq"][:, 5, 5] = 1 << NIRCAM_FLAGS["REFERENCE_PIXEL"]
    in_sci = (
        "BUNIT",
        "CRPIX1",
        "CRPIX2",
        "PHOTMJSR",
        "ROLL_REF",
        "V3I_YANG",
        "VPARITY",
    )
    hdus = [fits.PrimaryHDU()]
    hdus += [fits.ImageHDU(plane, name=name) for name, plane in planes.items()]
    file = fits.HDUList(hdus)
    for key, value in header.items():
        file["SCI" if key in in_sci else 0].header[key] = value
    file.writeto(tmp_path / "calints.fits")

    detector = eqx.tree_at(
        lambda d: d.hardware.read_time_s, detector_of(), jnp.asarray(frame_time_s)
    )
    options = NAMES | dict(pointing_offset_mas=(5, -3), settings=("stop moved",))
    options["noise_calibration"] = "file"
    exposure, frame = read_nircam_frame(
        *open_nircam_file(tmp_path / "calints.fits"),
        *(detector, CALIBRATION, SUBARRAY),
        **options,
    )
    _, direct = read(planes, detector, header, **options)
    np.testing.assert_array_equal(frame.data, direct.data)
    assert abs(float(exposure.plan.frame_time_s) - 515.4) < 0.05
    assert int(exposure.plan.n_frames) == 2
    assert float(exposure.pointing.roll_deg) == pytest.approx(70.9)
    assert exposure.pointing.offset_mas.tolist() == [5, -3]
    assert exposure.settings == ("stop moved",)
    assert exposure.start.scale == "utc"
    assert exposure.start.jd1 + exposure.start.jd2 == 2460252.75
    assert (exposure.identity, exposure.target) == ("roll 1", "star")
    assert bool(is_unknown(frame.status[5 - ORIGIN[0], 5 - ORIGIN[1]]))
    assert int(is_unknown(frame.status).sum()) == 1
    assert exposure.noise.pieces.shape[0] == 2


def test_flags_are_unknown_or_reported():
    """Fails if a rejected value reaches a fit, or a good slope with a flag is lost."""
    detector = detector_of(origin_yx=(0, 0), shape=None)
    planes = one_file(flag_map())
    # DO_NOT_USE, HOT, WARM, JUMP_DET and REFERENCE_PIXEL in the table of the pipeline.
    for x, flag in enumerate((1, 2048, 4096, 4, 2147483648)):
        planes["dq"][:, 0, x] = flag
    planes["dq"][1:, 0, 3] = 0
    status = np.asarray(read(planes, detector)[1].status)
    assert is_unknown(status[0, :5]).tolist() == [True, True, False, False, True]
    assert status[0, 0] & REJECTED and status[0, 2] == SUSPECT
    # A jump that cost nothing is not reported. One that did is, and a lost integration.
    assert status[0, 3] == 0
    assert status[5, 5] == status[6, 11] == GROUPS_LEFT_OUT
    _, chosen = read(planes, detector, unknown_flags=("DO_NOT_USE", "WARM"))
    assert is_unknown(chosen.status[0, :5]).tolist() == [
        True,
        False,
        True,
        False,
        False,
    ]


def test_a_pixel_without_a_whole_integration():
    """Fails if a guess at the lost groups goes unmarked, or the reference file is not
    used in its own units: counts between two reads.

    The hurt pixels have twice the read noise of the array, and the gain of the pipeline
    is a fifth higher than that of the detector.
    """
    flags, detector = flag_map(), detector_of(origin_yx=(0, 0), shape=None)
    hurt = [(8, 8), (8, 7), (9, 9), (9, 6), (7, 8)]
    planes, noise_dn = one_file(flags), read_map() * np.sqrt(2 * N_FRAMES) / GAIN
    planes["var_poisson"] /= 1.2
    for at in hurt:
        planes["var_rnoise"][:, *at] *= 4
        noise_dn[at] *= 2
    _, frame = read(planes, detector)
    assert suspects(frame) == set(hurt)

    exposure, frame = read(planes, detector, read_noise_dn=noise_dn)
    assert not suspects(frame)
    for at in hurt:
        truth = [b - a for f in flags for a, b in pieces_of(f[:, *at])]
        found = exposure.noise.pieces[:, :, *at]
        assert sorted(found[found > 0].tolist()) == sorted(truth)
        read_e2 = float(exposure.noise.read_variance_e2[at])
        assert read_e2 == pytest.approx(4 * read_map()[at] ** 2, rel=1e-6)

    # One integration may come without its axis.
    single = {name: plane[1] for name, plane in planes.items()}
    once = HEADER | {"NINTS": 1}
    exposure, frame = read(single, detector, once, read_noise_dn=noise_dn)
    found = exposure.noise.pieces[0, :, 9, 6]
    assert sorted(found[found > 0].tolist()) == [3, 3]
    assert frame.data[9, 6] / exposure.plan.live_time_s == pytest.approx(
        float(planes["sci"][1, 9, 6] / PHOTMJSR * flat_map()[9, 6] * GAIN), rel=1e-6
    )


def test_two_ways_to_lose_the_same_groups():
    """Fails if a ramp cut in 5 and 5 groups of 11 is told from one in 6, 3 and 2.

    Both have the sums 240 of m^3 - m and 8 of m - 1. For 9 and 2 groups there is no
    other way. Each flag that takes groups out is one to look behind. The bright pixel
    without a whole integration tells 4 and 4 groups from 5 by its light, also in a
    faint field with a NaN.
    """
    cubes, steps = np.full((2, *SHAPE), 1320.0), np.full((2, *SHAPE), 10.0)
    dq = np.zeros((2, *SHAPE), np.uint32)
    dq[1, 5, 5:7] = [1 << NIRCAM_FLAGS[name] for name in ("AD_FLOOR", "CHARGELOSS")]
    cubes[1, 5, 5:7], steps[1, 5, 5:7] = (240, 726), (8, 9)
    dq[:, 5, 8], cubes[:, 5, 8], steps[:, 5, 8] = JUMP, 120, 6
    light = np.full(cubes.shape, 0.5)
    light[:, 5, 8] = 500
    planes = dict(sci=light, dq=dq, var_rnoise=1 / cubes, var_poisson=2 * light / steps)
    planes["var_poisson"][0, 0, 0] = np.nan
    noise_dn = np.sqrt(N_FRAMES / 6) * GROUP_TIME_S * flat_map() / PHOTMJSR
    header = HEADER | {"NGROUPS": 11, "NINTS": 2}
    detector = detector_of(origin_yx=(0, 0), shape=None)
    exposure, frame = read(planes, detector, header, read_noise_dn=noise_dn)
    assert sorted(exposure.noise.pieces[1, :, 5, 6].tolist()) == [0, 2, 9]
    assert sorted(exposure.noise.pieces[1, :, 5, 8].tolist()) == [0, 4, 4]
    assert suspects(frame) == {(5, 5)}


def test_noise_follows_the_light_it_is_given():
    """Fails if a compiled, mapped or differentiated noise is another one."""
    detector = detector_of()
    planes = one_file(flag_map())
    exposure, _ = read(planes, detector, noise_calibration=offsets_calibration())
    noise, plan, charge = exposure.noise, exposure.plan, light_on(detector)
    plain = noise(detector, charge, plan)
    compiled = eqx.filter_jit(lambda e, d, q: e.noise(d, q, e.plan))
    batch = jnp.stack([charge, 1.01 * charge])
    mapped = eqx.filter_vmap(lambda q: noise(detector, q, plan))(batch)
    for other in (
        compiled(exposure, detector, charge),
        jax.tree.map(lambda leaf: leaf[0], mapped),
    ):
        for a, b in zip(jax.tree.leaves(other), jax.tree.leaves(plain), strict=True):
            np.testing.assert_allclose(a, b, rtol=0, atol=float(ulps(16, jnp.max(b))))

    assert not np.any(noise(detector, -charge, plan).before)
    # Between two powers of the weights the photon variance is linear in the light.
    _, slope = jax.jvp(lambda q: noise(detector, q, plan).before, (charge,), (charge,))
    np.testing.assert_allclose(slope, plain.before, rtol=1e-12)
    measured = dataclasses.replace(offsets_calibration(), rnoise_scale=0.7)
    options = dict(noise_calibration=measured)
    scaled = read(planes, detector, **options)[0].noise(detector, charge, plan)
    calm = dataclasses.replace(noise, read_variance_e2=0.7 * noise.read_variance_e2)
    calm = calm(detector, charge, plan)
    for a, b in zip(jax.tree.leaves(scaled), jax.tree.leaves(calm), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-12)
    dark = read(planes, detector, dark_e_per_s=0.03)[0].noise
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
    # The read noise is measured beside the same photon noise.
    window = dataclasses.replace(SUBARRAY, frame_time_s=2.0)
    group_time_s = 2.0 * (n_frames + gap)
    np.testing.assert_allclose(
        _photon_slope(ramp, window), photon[-1, 0] / group_time_s, rtol=1e-12
    )
    expected = ramp.read_variance(plan, jnp.ones(()), jnp.sqrt(n_frames * 1.0))
    np.testing.assert_allclose(
        read_noise[-1, 0] * (n_groups - 1) ** 2, expected, rtol=1e-12
    )


def test_refusals():
    """Fails if a frame that does not fit its header or detector gives numbers."""
    detector, bare = detector_of(), detector_of(flat=None)
    # It would throw away the pixels whose full groups the pipeline left out.
    fills = detector_of(full_well_e=NIRCAM_FULL_WELL_E["long"])
    planes = one_file(flag_map())
    offsets = offsets_calibration()
    fewer = dataclasses.replace(offsets, n_groups=5)
    negative = dataclasses.replace(offsets, rnoise_scale=-0.1)
    measured = {"noise_calibration": offsets}
    elsewhere = dataclasses.replace(SUBARRAY, name="SUB320A430R")
    elsewhere = dataclasses.replace(offsets, subarray=elsewhere)
    full = {"TFRAME": 10.73677, "TGROUP": 5 * 10.73677}
    short = planes | {"var_rnoise": planes["var_rnoise"][:1]}
    cut = {name: plane[:, 1:] for name, plane in planes.items()}
    averaged = {name: plane[0] for name, plane in planes.items()}
    cases = [
        ("TGROUP is", planes, detector, {"TGROUP": 1.01 * GROUP_TIME_S}, {}),
        ("one group", planes, detector, {"NGROUPS": 1}, {}),
        ("build it without", planes, fills, {}, {}),
        ("rateints or calints", averaged, detector, {}, {}),
        ("still has its flat", planes, bare, {"S_FLAT": "SKIPPED"}, {}),
        ("was the offset that each frame", planes, bare, {}, measured),
        ("BUNIT", planes, detector, {"BUNIT": "Jy"}, {}),
        ("east left", planes, detector, {"VPARITY": 1}, {}),
        ("measured with", planes, detector, {}, {"noise_calibration": fewer}),
        ("measured with", planes, detector, {}, {"noise_calibration": elsewhere}),
        ("rows along", planes, detector, {"FASTAXIS": 2}, measured),
        ("TFRAME is", planes, detector, full, {}),
        ("SUBARRAY is", planes, detector, {"SUBARRAY": "SUB320A430R"}, {}),
        ("DETECTOR is", planes, detector, {"DETECTOR": "NRCA2"}, {}),
        # A flat that was cut at the origin of the subarray is that of other pixels.
        ("SUBSTRT1 is", planes, detector, {"SUBSTRT1": 493}, {}),
        ("SUBSTRT2 is", planes, detector, {"SUBSTRT2": 1}, {}),
        ("build it with crpix", planes, detector, {"CRPIX1": CRPIX[0] + 0.1}, {}),
        ("frames and gap", planes, detector, {"NFRAMES": 7, "GROUPGAP": -2}, {}),
        ("frames and gap", planes, detector, {"READPATT": "DEEP8"}, {}),
        ("dithered", planes, detector, {"YOFFSET": -0.015}, {}),
        ("expected planes", short, detector, {}, {}),
        ("expected planes", cut, detector, {}, {}),
        ("must be positive", planes, detector, {}, {"noise_calibration": negative}),
        ('or "file"', planes, detector, {}, {"noise_calibration": "header"}),
        ("kept all", planes | {"dq": planes["dq"] | JUMP}, detector, {}, {}),
    ]
    for message, arrays, camera, changes, options in cases:
        with pytest.raises(ValueError, match=message):
            read(arrays, camera, HEADER | changes, **options)


def test_the_read_noise_has_no_default():
    """Fails if a frame is read without a word on where its read noise comes from."""
    detector = detector_of()
    planes = one_file(flag_map())
    with pytest.raises(TypeError, match="noise_calibration"):
        read_nircam_frame(planes, HEADER, detector, CALIBRATION, SUBARRAY, **NAMES)
    for name in ("read_noise_e_rms", "dark_current_e_per_pixel_s"):
        with pytest.raises(TypeError, match=name):
            dataclasses.replace(CALIBRATION, **{name: 1.0})


def test_the_error_of_the_flat_enters_the_variance():
    """Fails if VAR_FLAT of a file is dropped, or is divided by the integrations.

    A pixel whose flat has no error in the file is no pixel with a perfect flat.
    """
    planes, detector, part = one_file(flag_map()), detector_of(), 0.02
    with_flat = planes | {"var_flat": (part * planes["sci"]) ** 2}
    with_flat["var_flat"][:, 10, 12] = np.nan
    exposure, known = read(planes, detector)
    other, frame = read(with_flat, detector)
    lost = is_unknown(frame.status) & ~is_unknown(known.status)
    assert np.argwhere(lost).tolist() == [[10 - ORIGIN[0], 12 - ORIGIN[1]]]
    charge = light_on(detector)
    plain, flat = (e.noise(detector, charge, e.plan) for e in (exposure, other))
    window = tuple(
        slice((o - i) // 2, (o - i) // 2 + i)
        for o, i in zip(charge.shape, detector.grid.shape, strict=True)
    )
    used = np.isfinite(planes["sci"]).all(0) & (np.abs(planes["sci"]) > 0).any(0)
    used[10, 12] = False
    y, x = ORIGIN
    used = used[y : y + WINDOW[0], x : x + WINDOW[1]]
    assert used.sum() > used.size / 2
    np.testing.assert_allclose(
        np.asarray(flat.after - plain.after)[0][used],
        np.asarray((part * charge) ** 2)[window][used],
        rtol=1e-5,
    )
