"""Bad pixels that several exposures of one detector show, and what they spoil.

One exposure cannot tell a dead pixel from one that a cosmic ray hit, nor the charge
that a bad pixel leaves beside it from noise. Both stay at one address of the detector,
and the sky, the hits and the noise do not. All arrays here have the axes (exposure,
row, column) on one window of the detector, whatever the telescope pointed at. This is
data reduction on the host, in NumPy: what it returns is a choice of pixels and has no
derivative.
"""

import numpy as np
from hwoutils.leaves import require_range
from jaxtyping import ArrayLike

__all__ = ["lasting_bad_pixels", "spoiled_neighbors"]

_LEAST_EXPOSURES = 3  # two hits on one pixel do not make it dead

# A pixel couples alike to the four at its sides, and far less to those at its corners.
_SIDES = ((-1, 0), (1, 0), (0, -1), (0, 1))
_CORNERS = ((-1, -1), (-1, 1), (1, -1), (1, 1))
_AROUND = tuple(
    (y, x)
    for y in range(-4, 5)
    for x in range(-4, 5)
    if 4 <= y * y + x * x <= 16  # beyond the neighbors, near enough for the same light
)
_MARGIN = 4
_AT_ONCE = 1 << 16  # places whose surroundings are held in memory together


def lasting_bad_pixels(bad: ArrayLike, seen: ArrayLike | None = None) -> np.ndarray:
    """Return the pixels that are bad for good, and not by a hit in one exposure.

    A pixel counts if it is bad in at least half of the exposures that saw it, and in
    three at least. If rays hit 3 percent of the pixels in every exposure, that takes at
    most 5 good pixels in 10,000, with six exposures, and fewer with any other number.

    A star that saturates the same pixels in every exposure makes them bad for good too.

    Args:
        bad: Whether a pixel is unusable in an exposure, by any of its flags.
        seen: Whether the exposure read the pixel at all. None if all read all of them.

    Returns:
        A mask of shape (row, column).
    """
    bad = _planes("bad", bad, bool)
    seen = np.ones_like(bad) if seen is None else _planes("seen", seen, bool, bad.shape)
    times = np.sum(bad & seen, axis=0)
    return (times >= _LEAST_EXPOSURES) & (2 * times >= np.sum(seen, axis=0))


def spoiled_neighbors(
    leftover: ArrayLike,
    sigma: ArrayLike,
    bad: ArrayLike,
    lasting: ArrayLike,
    *,
    source: ArrayLike | None = None,
    false_rate: float = 1e-3,
) -> np.ndarray:
    """Return the good pixels beside a bad one that hold charge which is not their own.

    The four pixels at the sides of a bad one are judged together, and so are the four
    at its corners. What counts is their mean leftover less the median of the good
    pixels 2 to 4 pixels away, which takes out a model that is a little off. The
    exposures are averaged with their errors. The average has to hold without any one of
    them, so a hit or a badly drawn star in a single exposure spoils nothing.

    How large it has to be is measured and not assumed: the same number is worked out
    around every pixel without a bad one near it, and the largest of these, a share
    ``false_rate``, set the line. ``sigma`` may therefore be wrong by a common factor.

    Args:
        leftover: Data less the model, in any unit. NaN where an exposure saw nothing.
        sigma: Standard deviation of each, with what the model may be wrong by.
        bad: Whether a pixel is unusable in an exposure, by any of its flags.
        lasting: The pixels that are bad for good, from ``lasting_bad_pixels``.
        source: One label for each exposure, such as the star. Every source then has an
            average of its own, over two exposures or more, and their strengths are added
            in squares. Give it if the model was fitted to some of these sources: a
            leftover can then have one sign in one of them and the other in the next,
            and a common average would cancel. None for one average of all.
        false_rate: Share of the clean sides, and of the clean corners, that are called
            spoiled by chance.

    Returns:
        A mask of shape (row, column) of pixels to leave out, without the bad ones.

    Raises:
        ValueError: There are fewer than two exposures, or fewer clean places than it
            takes to see one false alarm at ``false_rate``.
    """
    leftover = _planes("leftover", leftover, float)
    shape = leftover.shape
    sigma = _planes("sigma", sigma, float, shape)
    lasting = np.asarray(lasting, dtype=bool)
    if lasting.shape != shape[1:]:
        raise ValueError(f"expected lasting of shape {shape[1:]}, got {lasting.shape}")
    if len(leftover) < 2:
        raise ValueError("one exposure cannot tell a spoiled pixel from a hit")
    require_range("false_rate", false_rate, 0.0, 1.0, open_low=True, open_high=True)
    source = np.zeros(len(leftover)) if source is None else np.asarray(source)
    if source.shape != (len(leftover),):
        raise ValueError(f"expected {len(leftover)} labels, got {source.shape}")
    sets = [source == label for label in np.unique(source)]
    used = ~_planes("bad", bad, bool, shape) & ~lasting
    used &= np.isfinite(leftover) & np.isfinite(sigma) & (sigma > 0)
    value = _framed(np.where(used, leftover, np.nan), np.nan)
    variance = _framed(np.where(used, sigma, np.nan) ** 2, np.nan)
    dead = _framed(lasting, False)

    near_bad = np.zeros_like(dead)
    for y in range(-2, 3):
        for x in range(-2, 3):
            near_bad |= np.roll(dead, (y, x), axis=(0, 1))
    inside = _framed(np.ones(shape[1:], dtype=bool), False)
    clean = np.argwhere(inside & ~near_bad)
    judged = np.argwhere(dead)
    spoiled = np.zeros_like(dead)
    for group in (_SIDES, _CORNERS):
        usual = _together(value, variance, sets, clean, group)
        usual = usual[np.isfinite(usual)]
        if false_rate * usual.size < 1:
            raise ValueError(
                f"{usual.size} clean places cannot show a false rate of {false_rate}"
            )
        line = np.quantile(usual, 1 - false_rate)
        # Without good pixels the strength is NaN, which is not above the line.
        found = judged[_together(value, variance, sets, judged, group) > line]
        for y, x in group:
            spoiled[found[:, 0] + y, found[:, 1] + x] = True
    middle = slice(_MARGIN, -_MARGIN)
    return spoiled[middle, middle] & ~lasting


def _together(value, variance, sets, places, group):
    """Add the strengths of the sources in squares, NaN where none has one."""
    each = np.stack([_strength(value[i], variance[i], places, group) for i in sets])
    total = np.sqrt(np.nansum(each**2, axis=0))
    return np.where(np.isfinite(each).any(axis=0), total, np.nan)


def _strength(value, variance, places, group):
    """Return how many sigma a group stands out with its most telling exposure left out.

    It is zero if the sign depends on one exposure, and NaN without two that saw it.
    """
    found = np.full(len(places), np.nan)
    for start in range(0, len(places), _AT_ONCE):
        part = slice(start, start + _AT_ONCE)
        weight, pull = (np.zeros((len(value), len(places[part]))) for _ in range(2))
        for i, (image, errors) in enumerate(zip(value, variance, strict=True)):
            near, ring = (
                _at(image, places[part], group),
                _at(image, places[part], _AROUND),
            )
            count = np.isfinite(near).sum(axis=0)
            use = (count > 0) & np.isfinite(ring).any(axis=0)
            near, ring, count = near[:, use], ring[:, use], count[use]
            mean = np.nansum(near, axis=0) / count
            spread = np.nansum(_at(errors, places[part][use], group), axis=0) / count**2
            weight[i, use] = 1 / spread
            pull[i, use] = (mean - np.nanmedian(ring, axis=0)) / spread
        others = weight.sum(axis=0) - weight
        known = (weight > 0).sum(axis=0) >= 2
        score = (pull.sum(axis=0) - pull)[:, known] / np.sqrt(others[:, known])
        low, high = score.min(axis=0), score.max(axis=0)
        found[part][known] = np.maximum(np.maximum(low, -high), 0.0)
    return found


def _at(image, places, steps):
    """Return the values some steps away from places, shape (step, place)."""
    steps = np.asarray(steps)
    return image[
        places[:, 0] + steps[:, 0, None],
        places[:, 1] + steps[:, 1, None],
    ]


def _framed(image, value):
    """Put a margin around the last two axes."""
    pad = [(0, 0)] * (image.ndim - 2) + [(_MARGIN, _MARGIN)] * 2
    return np.pad(image, pad, constant_values=value)


def _planes(name, values, dtype, shape=None):
    """Return an array of three axes, of the shape of the others."""
    values = np.asarray(values, dtype=dtype)
    if values.ndim != 3 or shape not in (None, values.shape):
        wanted = "(exposure, row, column)" if shape is None else shape
        raise ValueError(f"expected {name} of shape {wanted}, got {values.shape}")
    return values
