"""Made-up exposures of one detector with planted bad pixels."""

import numpy as np
import pytest

from instrumentarium.bad_pixels import lasting_bad_pixels, spoiled_neighbors

SIDES = ((-1, 0), (1, 0), (0, -1), (0, 1))
BLOCK = [(y, x) for y in (-1, 0, 1) for x in (-1, 0, 1) if (y, x) != (0, 0)]


def test_a_cosmic_ray_makes_no_pixel_dead():
    """Fails if one hit counts for all exposures, or a dead pixel keeps its neighbors.

    A healthy pixel is flagged in 2 of 24 exposures, and in one of them a star that the
    model misses by 60 sigma stands on it. The pixel that is always bad leaves 4 sigma
    in each of its eight neighbors. Another is bad in 8 exposures, which is too few, and
    the last in both that saw it.
    """
    noise = np.random.default_rng(0).normal(size=(24, 60, 60))
    bad = np.zeros(noise.shape, dtype=bool)
    seen = np.ones_like(bad)
    bad[[3, 11], 40, 15] = True
    bad[3:11, 10, 10] = True
    bad[:, 20, 30] = True
    seen[2:, 50, 50], bad[:, 50, 50] = False, True
    noise[11, 38:43, 13:18] += 60.0
    expected = np.zeros((60, 60), dtype=bool)
    for y, x in BLOCK:
        noise[:, 20 + y, 30 + x] += 4.0
        expected[20 + y, 30 + x] = True
    lasting = lasting_bad_pixels(bad, seen)
    assert np.argwhere(lasting).tolist() == [[20, 30]]
    noise = np.where(seen, noise, np.nan)
    spoiled = spoiled_neighbors(noise, np.ones_like(noise), bad, lasting)
    np.testing.assert_array_equal(spoiled, expected)


def test_spoiled_neighbors_stand_out_from_clean_ones():
    """Fails if a hit, a smooth error or a wrong sigma decides, or a loss is missed.

    Of 220 dead pixels 20 change their four sides by 1.5 sigma in 8 exposures, half of
    them downward. Without one exposure their mean is 1.5 * 2 * sqrt(7) = 7.9 sigma from
    zero. The line for one false alarm in 1000 is near 3.3, so each is missed with a
    chance of 1e-5. The 200 others have two groups each, so 0.4 false alarms are
    expected, and more than 3 have a chance of 1e-3. ``sigma`` is given three times too
    small, the model is off by a slope and a level, and one exposure has a hit of 100
    sigma at a side of each clean pixel.
    """
    rng = np.random.default_rng(0)
    data = rng.normal(size=(8, 200, 200))
    place = np.array([(y, x) for y in range(5, 196, 13) for x in range(5, 196, 13)])
    place = rng.permutation(place)[:220]
    lasting = np.zeros(data.shape[1:], dtype=bool)
    lasting[tuple(place.T)] = True
    expected = np.zeros_like(lasting)
    for i, (y, x) in enumerate(place[:20]):
        for dy, dx in SIDES:
            data[:, y + dy, x + dx] += 1.5 * (-1) ** i
            expected[y + dy, x + dx] = True
    data[5, place[20:, 0] + 1, place[20:, 1]] += 100.0
    data += 4.0 + 0.05 * np.arange(200)
    data[:, lasting] = 1e6
    bad = np.broadcast_to(lasting, data.shape)
    spoiled = spoiled_neighbors(data, np.full(data.shape, 1 / 3), bad, lasting)
    assert spoiled[expected].all()
    # A second star in which everything has the other sign: 1.5 * 2 * sqrt(3) = 5.2
    # sigma in each, 7.3 together.
    data[4:] *= -1
    options = dict(source=["a"] * 4 + ["b"] * 4)
    apart = spoiled_neighbors(data, np.full(data.shape, 1 / 3), bad, lasting, **options)
    assert apart[expected].all()
    false = {
        tuple(np.round((at - 5) / 13).astype(int))
        for at in np.argwhere(spoiled & ~expected)
    }
    assert len(false) <= 3


def test_too_little_to_judge_is_refused():
    """Fails if a single exposure, or a stamp without clean pixels, gives an answer."""
    data, none = np.zeros((3, 20, 20)), np.zeros((20, 20), dtype=bool)
    bad = np.zeros(data.shape, dtype=bool)
    with pytest.raises(ValueError, match="one exposure"):
        spoiled_neighbors(data[:1], data[:1] + 1, bad[:1], none)
    with pytest.raises(ValueError, match="clean places"):
        spoiled_neighbors(data, data + 1, bad, none)
