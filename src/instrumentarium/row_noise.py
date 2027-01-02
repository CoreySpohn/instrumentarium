"""Read noise that near pixels share, and the errors of the means of rows with it.

An amplifier reads pixels one after the other while its level drifts, so near pixels
have a part of their noise in common. NIRSpec reads along the columns of the pipeline's
images, which makes neighboring rows alike. The mean of a row over some columns then has
another error than that of independent pixels, and errs together with the next rows.

Nothing here knows the size of it. Measure it on pixels without light in the exposures
themselves, such as those between the slices.
"""

import jax.numpy as jnp
from hwoutils.leaves import as_float64, refuse_if, require_range
from jaxtyping import Array, ArrayLike


def shared_read_noise(
    dark: ArrayLike, variance: ArrayLike, reach: tuple[int, int]
) -> Array:
    """Measure how alike the noise of two pixels is, by their distance.

    Args:
        dark: Noise of pixels without light, mean zero, (frame, row, column). The
            difference of two exposures has no fixed pattern in it. A level that
            the whole frame shares stays in the answer, as a floor at every distance.
        variance: Variance that the files give each value, and 0 for a pixel to leave
            out. For a difference, the sum of both.
        reach: Largest distance in rows and in columns.

    Returns:
        The mean product of two values, each over the root of its variance, of shape
        (rows + 1, 2 columns + 1). Entry ``[d, columns + k]`` is for a pixel and the one
        d rows up and k columns to the right. Entry ``[0, columns]`` is the variance of
        a pixel over that of the files, and is 1 only if they are right.

    Raises:
        ValueError: No two pixels are that far apart, or the shapes do not fit.
    """
    dark, variance = as_float64(dark), as_float64(variance)
    if dark.ndim != 3 or variance.shape != dark.shape:
        raise ValueError("expected dark and variance on (frame, row, column)")
    require_range("variance", variance, 0.0)
    rows, columns = reach
    good = variance > 0
    value = jnp.where(good, dark, 0.0) / jnp.sqrt(jnp.where(good, variance, 1.0))
    # Room beside the frame, so that no pixel meets another around its edge.
    size = dark.shape[1] + rows, dark.shape[2] + columns

    def products(plane):
        waves = jnp.fft.rfft2(plane, size)
        power = jnp.sum(jnp.abs(waves) ** 2, axis=0)
        by_lag = jnp.roll(jnp.fft.irfft2(power, size), columns, axis=1)
        return by_lag[: rows + 1, : 2 * columns + 1]

    pairs = jnp.round(products(good * 1.0))
    shared = products(value) / jnp.where(pairs > 0, pairs, 1.0)
    why = "no two dark pixels are that far apart: shorten reach, or take a wider gap"
    return refuse_if(pairs == 0, shared, why)


def row_mean_covariance(
    weights: ArrayLike, variance: ArrayLike, shared: ArrayLike
) -> Array:
    """Return the read noise covariance of weighted sums over the columns of rows.

    With the weight 1/n in n columns the sums are means. Independent noise would give
    ``sum(weights**2 * variance)`` on the diagonal and zero beside it. Add the photon
    noise of the light, which pixels do not share, to the diagonal.

    Args:
        weights: Weight of every pixel in the sum of its row, (row, column), and 0 for a
            pixel that is left out.
        variance: Variance of the read noise that the files give, (row, column).
        shared: From ``shared_read_noise``, over the distances between these pixels.

    Returns:
        The covariance, (row, row), in the unit of ``variance``.

    Raises:
        ValueError: ``shared`` ends before the distance of two of these pixels.
    """
    weights, variance = as_float64(weights), as_float64(variance)
    shared = as_float64(shared)
    if weights.ndim != 2 or variance.shape != weights.shape or shared.ndim != 2:
        raise ValueError("expected weights and variance on (row, column)")
    n_rows, n_columns = weights.shape
    middle = shared.shape[1] // 2
    if shared.shape[0] < n_rows or middle < n_columns - 1:
        raise ValueError(
            f"shared reaches {shared.shape[0] - 1} rows and {middle} columns, and the "
            f"pixels are up to {n_rows - 1} and {n_columns - 1} apart"
        )
    require_range("variance", variance, 0.0)
    pull = weights * jnp.sqrt(variance)
    row, column = jnp.arange(n_rows), jnp.arange(n_columns)
    by_column = shared[:n_rows, middle + column - column[:, None]]
    by_row = jnp.einsum("rc,dck,sk->drs", pull, by_column, pull)
    upper = by_row[jnp.abs(row - row[:, None]), row[:, None], row]
    return jnp.triu(upper) + jnp.triu(upper, 1).T
