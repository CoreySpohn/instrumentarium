"""Slopes and column offsets for one calibrated NISRAPID integration."""

import jax
import jax.numpy as jnp
from chargedup import RampReadout
from hwoutils.leaves import as_float64, refuse_if, require_range
from jaxtyping import Array, ArrayLike
from optixstuff import FramePlan
from priorities import Factor, Gaussian


def rapid_slopes(
    readout: RampReadout,
    reads_e: ArrayLike,
    *,
    group_time_s: float,
    expected_e_per_group: ArrayLike,
    read_noise_e_rms: ArrayLike,
) -> tuple[Array, Array]:
    """Fit intact NISRAPID ramps with the detector's fixed weights in float64.

    Args:
        readout: The detector's ramp readout, one frame per group without gaps.
        reads_e: Calibrated samples (group, row, column) before flat correction.
            Exclude pixels with jumps, missing groups or saturation upstream.
        group_time_s: Seconds between successive samples.
        expected_e_per_group: Expected charge including sky and dark per group,
            scalar or one value per pixel.
        read_noise_e_rms: Standard deviation per read, scalar or one per pixel.

    Returns:
        Rate in electrons/s and its variance in (electrons/s)^2, both (row, column).
        The variance includes photon and independent read noise.
    """
    if readout.n_frames_per_group != 1 or readout.n_drops:
        raise ValueError("NISRAPID needs one read per group without gaps")
    reads = as_float64(reads_e)
    n = readout.n_groups
    if reads.ndim != 3 or reads.shape[0] != n:
        raise ValueError(f"expected {n} reads on axes (group, row, column)")
    require_range("group_time_s", group_time_s, 0, open_low=True)
    require_range("expected_e_per_group", expected_e_per_group, 0)
    require_range("read_noise_e_rms", read_noise_e_rms, 0)
    plan = FramePlan(n * group_time_s, 1)
    # The first increment predates the first read. The weights average to one.
    weights = readout.interval_weights(plan)[0, 0, 1:, 0, 0] / n
    slope = jnp.einsum("g,gyx->yx", weights, jnp.diff(reads, axis=0)) / group_time_s
    # chargedup reports charge over the first-to-last span, but counts
    # incident photons over the whole ramp, including the first group.
    photons = n * as_float64(expected_e_per_group) * readout.variance_per_electron(plan)
    read = readout.read_variance(plan, slope, read_noise_e_rms)
    variance = (photons + read) / (readout.effective_frames * group_time_s) ** 2
    return slope, jnp.broadcast_to(variance, slope.shape)


def column_offsets(
    side_e_per_s: ArrayLike, precision: ArrayLike, *, width_e_per_s: float
) -> tuple[Array, Array]:
    """Condition one Gaussian offset per column on independent off-source rows.

    Args:
        side_e_per_s: Slopes minus predicted sky before flat correction, (row, column).
        precision: Independent inverse variances on those pixels. Zero omits a pixel.
        width_e_per_s: Prior standard deviation of one offset about zero.

    Returns:
        Posterior means and variances, each a vector over columns in float64.
        The uncertainty in each offset is shared by every row of that column.
    """
    side, weight = as_float64(side_e_per_s), as_float64(precision)
    if side.ndim != 2 or weight.shape != side.shape:
        raise ValueError("expected matching (row, column) slopes and precision")
    require_range("width_e_per_s", width_e_per_s, 0)
    require_range("precision", weight, 0)
    side = jnp.where(weight > 0, side, 0.0)
    side = refuse_if(~jnp.isfinite(side), side, "nonfinite off-source slope")
    prior = Gaussian(("column",), jnp.zeros(1), as_float64(width_e_per_s).reshape(1, 1))

    def condition(values, scale):
        data = Factor(prior.names, prior.mean, scale[:, None], scale * values, 0.0)
        posterior, _ = prior.given(data)
        return posterior.mean[0], posterior.root[0, 0] ** 2

    return jax.vmap(condition, in_axes=1)(side, jnp.sqrt(weight))
