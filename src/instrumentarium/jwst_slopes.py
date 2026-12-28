"""Noise of the slopes that the JWST pipeline fits, also to broken ramps."""

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from chargedup.integration import IntegratingDetector
from jaxtyping import Array
from optixstuff import FramePlan
from priorities import GridNoise, ReadOffsets

# Exponent of the weights |group - middle|^P of a slope, against the signal to noise of
# the difference between the last and the first group of the piece.
_POWERS = (0.0, 0.4, 1.0, 3.0, 6.0, 10.0)
_POWER_STARTS_AT = (5.0, 10.0, 20.0, 50.0, 100.0)


class SlopeNoise(eqx.Module):
    """How the slopes of one frame scatter around the light that made them.

    A compiled function of it serves every frame of one shape. Arrays with the axes
    (y, x) lie on ``detector.charge_grid``.

    Attributes:
        pieces: Groups in each unbroken piece of the ramps, 0 for none, integers of
            shape (integrations, pieces, y, x). A pixel without a slope counts as
            unbroken, because its charge still reaches its neighbors.
        read_variance_e2: Variance of the read noise of one group, (y, x).
        dark_e_per_s: Dark current that the pipeline subtracted.
        offsets_e_per_s: Standard deviations of the offsets that pixels share, in the
            slope of one unbroken faint ramp, by their names in ``ReadOffsets``: row,
            column, alternating, and level and part if they were measured. Or None.
        group_time_s: Time from one group to the next.
        photon_factors: Photon variance of a slope times the group time, over the rate,
            by groups in the piece and by power of the weights, (n_groups + 1, 6).
        read_factors: Read variance of a slope times the group time squared, over that
            of one group, same shape.
        photons_share_pieces: Whether the pipeline weighted the pieces of a ramp by
            their photon noise too, as it did before version 3.0.0.
        read_couples: Whether the read noise passes the coupling of the detector. Noise
            that arises in a pixel before its charge couples does, such as that of its
            dark current and of its charge traps, and noise of the amplifier does not.
            It was measured on NIRCam's long-wavelength detector in F444W, with two
            stars.
        flat_error: Standard deviation of the flat over the flat, (y, x), or None. It
            is the same in every integration and every dither, so averaging does not
            reduce it. Frames are given it one by one, as if it were their own.
        part_columns: Columns that share an offset of the name "part". None takes the
            number of ``ReadOffsets``.
    """

    pieces: Array
    read_variance_e2: Array
    dark_e_per_s: Array
    offsets_e_per_s: dict[str, Array] | None
    group_time_s: Array
    photon_factors: Array
    read_factors: Array
    photons_share_pieces: bool = eqx.field(static=True)
    read_couples: bool = eqx.field(static=True, default=False)
    flat_error: Array | None = None
    part_columns: int | None = eqx.field(static=True, default=None)

    def __call__(
        self, detector: IntegratingDetector, charge_e: Array, plan: FramePlan
    ) -> GridNoise:
        """Return the noise of the frame for a given light, as a set of one exposure.

        The photon noise is that of ``charge_e`` and never of the recorded value. The
        charge of a pixel carries the weights of that pixel to its neighbors, which
        beside a star that saturates overstates the variance of an aperture by about 1
        percent.

        With offsets the variance of each pixel is exact, and so is its covariance with
        a faint pixel that lost nothing. Two pixels of a line that lost different
        integrations are given the covariance of two whole ones, where the truth is a
        part of it, or none if they have no integration in common.

        Args:
            detector: The detector of the frame. A fit may have moved its values.
            charge_e: Electrons that light leaves in each pixel in the time of the plan,
                before coupling, as ``detector.gather`` returns them.
            plan: The plan of the exposure.

        Returns:
            Variances of shape (1, y, x) in electrons squared, the first with the margin
            of the coupling, with the kernel and the offsets.
        """
        time_s = plan.live_time_s
        dark = detector.dark_charge(plan) + self.dark_e_per_s * time_s
        charge = jnp.where(charge_e < 0, 0.0, charge_e) + dark
        groups = time_s / self.group_time_s

        m = self.pieces
        steps, cubes = jnp.maximum(m - 1, 0), m**3 - m
        read, per_group = self.read_variance_e2, charge / groups
        ipc = detector.hardware.ipc
        # The pipeline takes the power from the signal that it reads, after coupling.
        signal = (per_group if ipc is None else ipc.couple(per_group)) * steps
        ratio = signal / jnp.sqrt(jnp.where(signal + read > 0, signal + read, 1.0))
        power = jnp.searchsorted(jnp.array(_POWER_STARTS_AT), ratio, side="right")

        weight = cubes * 1.0
        if self.photons_share_pieces:
            used = cubes > 0
            some_steps, some_cubes = (jnp.where(used, x, 1) for x in (steps, cubes))
            variance = 12 * read / some_cubes + per_group / some_steps
            weight = jnp.where(used, 1 / jnp.where(used, variance, 1.0), 0.0)
        planes = _normalized(jnp.sum(cubes, axis=1), axis=0)
        share = planes[:, None] * _normalized(weight, axis=1)
        photon = jnp.sum(share**2 * self.photon_factors[m, power], axis=(0, 1))
        spread = jnp.sum(share**2 * self.read_factors[m, power], axis=(0, 1))

        before, after = charge * photon * groups, read * spread * groups**2
        if self.read_couples and ipc is not None:
            # Each pixel keeps its variance: the coupling takes this share of it away.
            before, after = before + after / jnp.sum(ipc.kernel**2), 0 * after
        after = detector.recorded(after)
        if self.flat_error is not None:
            flat = self.flat_error * jnp.maximum(charge_e, 0)
            after = after + detector.recorded(flat) ** 2
        offsets = None
        if self.offsets_e_per_s is not None:
            # One set of offsets stands for the average of those of all integrations.
            shared = 1 / len(self.pieces)
            widths = {name: rms * time_s for name, rms in self.offsets_e_per_s.items()}
            # An offset is a rate that lasts an integration, so any weights on its
            # groups take it up alike. A pixel that lost integrations averages fewer
            # of them than the whole frame does.
            own = detector.recorded(jnp.sum(planes**2, axis=0))
            total = sum(width**2 for width in widths.values())
            # Equal weights minimize the sum of squares. Roundoff can move
            # it below that bound and invalidate an otherwise exact read.
            after = after + jnp.maximum(own - shared, 0.0) * total
            scaled = {k: (v * jnp.sqrt(shared))[None] for k, v in widths.items()}
            part = self.part_columns
            offsets = ReadOffsets(**scaled, **({"part_columns": part} if part else {}))
        return GridNoise(
            before[None],
            after[None],
            None if ipc is None else ipc.kernel,
            offsets,
        )


def _normalized(weights, axis):
    total = jnp.sum(weights, axis=axis, keepdims=True)
    return weights / jnp.where(total > 0, total, 1)


def _slope_factors(n_groups, n_frames, step):
    """Variances of the slope of one piece, by its groups and the power of its weights.

    The slope is a sum over the differences between groups. A difference holds all the
    electrons between two groups and, because each group averages ``n_frames`` reads, a
    part of those within them, which two differences share.
    """
    photon = np.zeros((n_groups + 1, len(_POWERS)))
    read = np.zeros_like(photon)
    shared = (n_frames**2 - 1) / (6 * n_frames * step)
    for m in range(2, n_groups + 1):
        x = np.arange(m) - (m - 1) / 2
        for k, power in enumerate(_POWERS):
            weights = np.abs(x) ** power * x
            weights /= weights @ x
            differences = np.cumsum(weights[::-1])[::-1][1:]
            photon[m, k] = (1 - 2 * shared) * differences @ differences
            photon[m, k] += 2 * shared * differences[1:] @ differences[:-1]
            read[m, k] = weights @ weights
    return photon, read
