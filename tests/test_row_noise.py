"""Frames with noise that near pixels share, drawn here."""

import numpy as np
import pytest
from hwoutils.testing import ulps
from scipy.signal import convolve2d

from instrumentarium.row_noise import row_mean_covariance, shared_read_noise

pytestmark = pytest.mark.float64_only(reason="errors of data")

# What one draw leaves in the pixels (row, column) beside its own.
SPREAD = np.array([[0.8, 0.0], [0.5, 0.3], [0.0, 0.4]])


def by_hand():
    """The mean products of two pixels, summed over what both have in common."""
    table = np.zeros((4, 7))
    for d in range(4):
        for k in range(-3, 4):
            for (y, x), a in np.ndenumerate(SPREAD):
                if 0 <= y + d < 3 and 0 <= x + k < 2:
                    table[d, 3 + k] += a * SPREAD[y + d, x + k]
    return table


def test_drawn_frames_return_what_was_put_in():
    """Fails if rows and columns are exchanged, a distance has the wrong sign or a gap
    counts.

    300 frames of 20 by 40 pixels have 2e5 products for each distance, so an entry
    scatters by sqrt(sum of the squared table, both halves / 2e5) = 0.0035. A tenth of
    the pixels is left out and holds 1e3, and the variance differs from row to row.
    """
    rng = np.random.default_rng(0)
    draws = rng.normal(size=(300, 22, 41))
    noise = np.stack([convolve2d(each, SPREAD, mode="valid") for each in draws])
    variance = np.broadcast_to(np.linspace(0.5, 4.0, 20)[:, None], noise.shape)
    gone = rng.random(noise.shape) < 0.1
    seen = np.where(gone, 1e3, noise * np.sqrt(variance))
    found = shared_read_noise(seen, np.where(gone, 0.0, variance), (3, 3))
    np.testing.assert_allclose(found, by_hand(), rtol=0, atol=5 * 0.0035)
    with pytest.raises(Exception, match="that far apart"):
        shared_read_noise(seen[:, :2], variance[:, :2], (3, 3))


def test_the_means_of_rows_err_together():
    """Fails if a distance is turned around or the weights of one row serve another.

    Every mean is a sum over independent draws. Their weights, collected draw by draw,
    give the covariance without any table of distances.
    """
    rng = np.random.default_rng(0)
    weights, variance = rng.random((4, 4)), rng.uniform(0.5, 2.0, (4, 4))
    weights[2, 1] = 0.0
    collected = np.zeros((4, 7, 6))
    for (r, c), w in np.ndenumerate(weights * np.sqrt(variance)):
        for (y, x), a in np.ndenumerate(SPREAD):
            collected[r, r - y + 2, c - x + 1] += w * a
    expected = np.einsum("rij,sij->rs", collected, collected)
    found = row_mean_covariance(weights, variance, by_hand())
    np.testing.assert_allclose(found, expected, rtol=0, atol=ulps(64, expected.max()))
    with pytest.raises(ValueError, match="reaches 2 rows"):
        row_mean_covariance(weights, variance, by_hand()[:3])
