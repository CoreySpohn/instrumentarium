"""Correlated Gaussian noise in single-band NIRCam detector-coordinate products."""

from dataclasses import replace
from typing import ClassVar, Literal, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import numpy as np
from hwoutils.leaves import as_float_leaf, require_range
from hwoutils.precision import float_dtype
from hwoutils.provenance import Stamps, build_stamps, check_stamps, merge_stamps
from jaxtyping import Array
from optixstuff import (
    AbstractDetector,
    AbstractInformation,
    Observation,
    RampPlan,
    ZeroPoint,
    moment_rate,
    per_pixel_rate,
)
from optixstuff.status import INFEASIBLE_RATE

__all__ = ["NIRCamPipelineDetector"]

# NIRCamPipelineDetector is importable from this module and deliberately not
# exported from the package: its noise law has not been validated against
# measured NIRCam calibration products yet.


class _Readout(eqx.Module):
    """Implicit row/column indicators U, each pixel touching exactly two columns.

    Attributes:
        row: RMS of a row offset in the averaged exposure.
        column: RMS of a column offset in the averaged exposure.
    """

    row: Array
    column: Array

    def project(self, image):
        """Apply U.T by summing within each row and column.

        Args:
            image: Pixel values on the detector grid.

        Returns:
            Concatenated row and column projections.
        """
        return jnp.concatenate((self.row * image.sum(1), self.column * image.sum(0)))

    def expand(self, vector, ny):
        """Apply U by indexing one row and one column per pixel.

        Args:
            vector: Row coefficients followed by column coefficients.
            ny: Number of detector rows.

        Returns:
            Offset image on the detector grid.
        """
        return self.row * vector[:ny, None] + self.column * vector[None, ny:]

    def gram(self, weight):
        """Build U.T diag(weight) U from row sums, column sums and their overlap.

        Args:
            weight: Diagonal pixel weights on the detector grid.

        Returns:
            Square matrix in the row and column basis.
        """
        cross = self.row * self.column * weight
        return jnp.block(
            [
                [jnp.diag(self.row**2 * weight.sum(1)), cross],
                [cross.T, jnp.diag(self.column**2 * weight.sum(0))],
            ]
        )

    def pixel_diagonal(self, matrix, ny):
        """Extract diag(U matrix U.T) for a symmetric row/column matrix.

        Args:
            matrix: Symmetric matrix on row and column coefficients.
            ny: Number of detector rows.

        Returns:
            Pixel diagonal on the detector grid.
        """
        diagonal = jnp.diag(matrix)
        return (
            self.row**2 * diagonal[:ny, None]
            + self.column**2 * diagonal[None, ny:]
            + 2 * self.row * self.column * matrix[:ny, ny:]
        )


def _weighted_capacitance(readout, diagonal, use):
    """Return weights and capacitance given unit variances on excluded pixels."""
    weight = jnp.where(use, 1.0 / diagonal, 0.0)
    cap = jnp.eye(sum(weight.shape), dtype=weight.dtype) + readout.gram(weight)
    return weight, cap


def _capacitance_is_singular(cap):
    """Return whether Cholesky factorization fails at the working precision."""
    return ~jnp.all(jnp.isfinite(jnp.linalg.cholesky(jax.lax.stop_gradient(cap))))


def _guarded_cholesky(cap):
    """Factor the capacitance, or the identity where it rounds to singular.

    A capacitance that rounds to singular is a wall: factoring the identity
    there keeps values and gradients finite, and the flag lets the caller mark
    the result infeasible.

    Args:
        cap: Symmetric positive definite capacitance matrix.

    Returns:
        ``(chol, singular)``: the lower Cholesky factor and whether the
        capacitance was replaced by the identity.
    """
    singular = _capacitance_is_singular(cap)
    identity = jnp.eye(cap.shape[0], dtype=cap.dtype)
    return jnp.linalg.cholesky(jnp.where(singular, identity, cap)), singular


def _whitening_spectrum(cap):
    """Evaluate the mode correction and retain its spectral factors for the JVP.

    The capacitance is the identity plus a positive semidefinite Gram matrix,
    so every exact eigenvalue is at least 1. Rounding in ``eigh`` can return a
    smaller value, even a negative one, when the capacitance is large, so the
    eigenvalues are clamped at 1.
    """
    values, vectors = jnp.linalg.eigh(cap)
    values = jnp.maximum(values, 1.0)
    roots = jnp.sqrt(values)
    factors = 1.0 / (values + roots)
    return (vectors * factors) @ vectors.T, vectors, roots, factors


@jax.custom_jvp
def _whitening_correction(cap):
    """Apply f(s) = 1 / (s + sqrt(s)) to the capacitance eigenvalues.

    Since (sqrt(a) - sqrt(b)) / (a - b) = 1 / (sqrt(a) + sqrt(b)), the
    divided difference of f is -f(a) f(b) (1 + 1 / (sqrt(a) + sqrt(b))).
    """
    return _whitening_spectrum(cap)[0]


@_whitening_correction.defjvp
def _whitening_correction_jvp(primals, tangents):
    """Differentiate the matrix function, including at repeated eigenvalues."""
    (cap,), (d_cap,) = primals, tangents
    correction, vectors, roots, factors = _whitening_spectrum(cap)
    phi = -(factors[:, None] * factors[None, :]) * (
        1.0 + 1.0 / (roots[:, None] + roots[None, :])
    )
    projected = vectors.T @ (0.5 * (d_cap + d_cap.T)) @ vectors
    return correction, vectors @ (phi * projected) @ vectors.T


class _Retained(NamedTuple):
    """Finite inputs on the detector grid, with zero weight outside the mask.

    Attributes:
        readout: Row and column offset amplitudes.
        capacitance: Identity plus the inverse-variance-weighted indicator Gram matrix.
        weight: Retained inverse white variance.
        diagonal: White variance with unit placeholders on excluded pixels.
        residual: Retained data minus the offset-inclusive mean.
        active: Pixels where the rate passes the floor and has a mean derivative.
        rate: Floored rate before adding the electronic offset.
        status: Trial status at the base.
    """

    readout: _Readout
    capacitance: Array
    weight: Array
    diagonal: Array
    residual: Array
    active: Array
    rate: Array
    status: Array


class _ReadoutInformation(AbstractInformation):
    """Gaussian information at fixed rates and mask, using the Woodbury identity.

    The inherited status word combines the input and model status.

    Attributes:
        readout: Row and column indicators.
        weight: Retained inverse diagonal variance, zero elsewhere.
        inverse: Inverse of the capacitance matrix.
        active: Pixels where the mean changes with rate.
        slope: Pixel variance derivative with respect to rate.
    """

    readout: _Readout = eqx.field(kw_only=True)
    weight: Array = eqx.field(kw_only=True)
    inverse: Array = eqx.field(kw_only=True)
    active: Array = eqx.field(kw_only=True)
    slope: Array = eqx.field(kw_only=True)

    def product(self, d_rate, d_offset=None) -> tuple[Array, Array]:
        """Apply mean and covariance information to image tangents.

        Args:
            d_rate: Change of total electron rate, broadcastable to the image.
            d_offset: Change of the electronic offset, or None for zero.

        Returns:
            Rate and offset cotangents in band image shape.
        """
        w = self.weight
        ny = w.shape[0]
        rate = jnp.where(self.active, d_rate, 0.0).reshape(w.shape)
        offset = 0.0 if d_offset is None else d_offset
        mean = rate + jnp.where(w > 0, offset, 0.0).reshape(w.shape)
        modes = self.inverse @ self.readout.project(w * mean)
        mean_part = w * (mean - self.readout.expand(modes, ny))

        # P = W - W U K^-1 U.T W. Expand diag(P diag(d) P) in three terms.
        d = self.slope * rate
        leverage = self.readout.pixel_diagonal(self.inverse, ny)
        middle = self.readout.gram(w**2 * d)
        correction = self.readout.pixel_diagonal(
            self.inverse @ middle @ self.inverse, ny
        )
        variance_part = w**2 * (d * (1 - 2 * w * leverage) + correction)
        rate_part = (
            jnp.where(self.active, mean_part, 0.0) + 0.5 * self.slope * variance_part
        )
        return rate_part[None], mean_part[None]


class NIRCamPipelineDetector(AbstractDetector):
    """Gaussian rate image with independent pixel, row and column fluctuations.

    This is the uncalibrated form of the noise law: it has not yet been
    validated against measured NIRCam calibration products, so its scores are
    provisional until that validation is reported.

    Calibration parameters are scalar leaves for one readout pattern and product
    level. A ramp averages independent integrations. The photon conversion has
    unit quantum efficiency, appropriate for an already calibrated response.

    Attributes:
        observable: Rate in electron/s.
        law: Exact Gaussian density for the physical draw.
        pixels_independent: False because detector offsets couple pixels.
        plan_type: Ramp acquisition plan.
        variance_sources: Modeled covariance.
        aperture_reducible: False because the readout modes require pixel geometry.
        has_information: Provides local expected information.
        has_factor: Provides the information product only.
        count_law: The observed rate has continuous support.
        variance_floor_e2_per_s2: Positive per-integration white variance at zero rate.
        variance_slope_e_per_s: Nonnegative slope of white variance versus rate.
        row_rms_e_per_s: Per-integration RMS of each independent row offset.
        column_rms_e_per_s: Per-integration RMS of each independent column offset.
        readout_pattern: Calibrated readout pattern.
        product_level: Calibrated pipeline product level.
        built_at: Calibration provenance, including the zero_point_conversion
            fact from the calibration zero point's conversion_digest().
    """

    observable: ClassVar[str] = "electron/s"
    law: ClassVar[Literal["exact"]] = "exact"
    pixels_independent: ClassVar[bool] = False
    plan_type: ClassVar[type] = RampPlan
    variance_sources: ClassVar[tuple[str, ...]] = ("model",)
    aperture_reducible: ClassVar[bool] = False
    has_information: ClassVar[bool] = True
    has_factor: ClassVar[bool] = False
    count_law: ClassVar[bool] = False

    variance_floor_e2_per_s2: Array = eqx.field(kw_only=True, converter=as_float_leaf)
    variance_slope_e_per_s: Array = eqx.field(kw_only=True, converter=as_float_leaf)
    row_rms_e_per_s: Array = eqx.field(kw_only=True, converter=as_float_leaf)
    column_rms_e_per_s: Array = eqx.field(kw_only=True, converter=as_float_leaf)
    readout_pattern: str = eqx.field(static=True, kw_only=True)
    product_level: str = eqx.field(static=True, kw_only=True)
    built_at: Stamps = eqx.field(static=True, kw_only=True)

    def __check_init__(self):
        """Require finite calibration coefficients and a recorded conversion."""
        for field in (
            "variance_floor_e2_per_s2",
            "variance_slope_e_per_s",
            "row_rms_e_per_s",
            "column_rms_e_per_s",
        ):
            value = getattr(self, field)
            if value.ndim:
                raise ValueError(f"{field} must be scalar")
            require_range(
                field, value, 0.0, open_low=field == "variance_floor_e2_per_s2"
            )
        if dict(self.built_at).get("zero_point_conversion") in (
            None,
            "unknown",
            "str:unknown",
            "absent",
        ):
            raise ValueError("built_at requires a known zero_point_conversion digest")

    def quantum_efficiency(self, wavelength_nm):
        """Return the unit efficiency of the calibrated response.

        Args:
            wavelength_nm: Wavelengths in nanometers.

        Returns:
            Unit efficiencies of the same shape.
        """
        return jnp.ones_like(wavelength_nm, dtype=self.variance_slope_e_per_s.dtype)

    def spectral_breaks_nm(self):
        """Return the breaks in the constant response.

        Returns:
            Empty array of wavelength breaks.
        """
        return np.empty(0)

    def bind(
        self, data, plan, *, variance_source="model", zero_point=None, pedestal=None
    ) -> Observation:
        """Bind a native product with matching calibration and acquisition facts.

        Args:
            data: ExposureData with build_stamps facts product_level,
                readout_pattern and resampled (False for native detector pixels).
            plan: Ramp acquisition plan.
            variance_source: Must be "model".
            zero_point: Optional conversion from surface brightness to electron/s.
            pedestal: A continuous exposure takes its pedestal as a scoring offset.

        Returns:
            Bound single-band observation on the detector grid.

        Raises:
            ValueError: If an acquisition fact is missing or incompatible, if
                neither the data nor a zero_point records the conversion, or if
                the exposure violates the detector binding requirements.
            StampMismatchError: If the conversion differs from the calibration.
        """
        expected = build_stamps(
            product_level=self.product_level,
            readout_pattern=self.readout_pattern,
            resampled=False,
        )
        facts = dict(data.built_at)
        for field, stamp in expected:
            if facts.get(field) != stamp:
                raise ValueError(f"expected {field}={stamp}, got {facts.get(field)!r}")
        if len(data.exposure.bands) != 1:
            raise ValueError("bands must contain one calibrated band")
        if isinstance(zero_point, ZeroPoint) and zero_point.band != next(
            iter(data.exposure.bands)
        ):
            raise ValueError("zero_point band differs from the exposure band")
        obs = super().bind(
            data,
            plan,
            variance_source=variance_source,
            zero_point=zero_point,
            pedestal=pedestal,
        )
        recorded = data.exposure.plan
        if type(recorded) is not type(plan) or not all(
            np.array_equal(a, b)
            for a, b in zip(
                jax.tree_util.tree_leaves(recorded),
                jax.tree_util.tree_leaves(plan),
                strict=True,
            )
        ):
            raise ValueError("plan differs from the plan recorded on the exposure")
        conversion = obs.built_at
        if zero_point is not None and "zero_point_conversion" not in dict(conversion):
            if not isinstance(zero_point, ZeroPoint):
                raise ValueError("zero_point must be an optixstuff.ZeroPoint")
            conversion = build_stamps(
                zero_point_conversion=zero_point.conversion_digest()
            )
        unverified = [
            bool(
                check_stamps(
                    self.built_at,
                    provenance,
                    what="calibration",
                    labels=("zero_point_conversion",),
                )
            )
            for provenance in (data.built_at, conversion)
        ]
        if all(unverified):
            raise ValueError(
                "zero_point_conversion is not recorded on the data and no "
                "zero_point was given, so the calibration cannot be verified"
            )
        known = (
            ("zero_point_conversion", dict(self.built_at)["zero_point_conversion"]),
        )
        return replace(obs, built_at=merge_stamps(obs.built_at, known))

    def _rate_image(self, rates, variance, *, sampling=False):
        """Expand a single band of per-pixel electron rates onto the detector."""
        if variance is not None:
            raise ValueError("variance is supplied by the detector model")
        if len(rates.bands) != 1 or rates.carrier != "electron" or rates.spectral:
            raise ValueError("rates must be one band of integrated electron/s")
        if rates.n_pix is not None or rates.variance is not None:
            raise ValueError("rates must be per pixel")
        # Components are summed at the scoring precision, as log_prob does.
        if sampling:
            image = per_pixel_rate(rates, dtype=float_dtype())
        else:
            image = moment_rate(rates, dtype=float_dtype())
        if image.ndim not in (1, 3):
            raise ValueError("rates must broadcast to (band, ny, nx)")
        return jnp.broadcast_to(
            image.reshape((1, 1, 1)) if image.ndim == 1 else image, (1, *self.shape)
        )

    def _noise(self, rate, plan):
        """Scale the three variance sources for the integration average."""
        count = plan.n_integrations.astype(rate.dtype).reshape(())
        diagonal = (
            self.variance_floor_e2_per_s2
            + self.variance_slope_e_per_s * jnp.where(rate > 0, rate, 0.0)
        ) / count
        root = jnp.sqrt(count)
        return diagonal, _Readout(
            self.row_rms_e_per_s / root, self.column_rms_e_per_s / root
        )

    def _electronic(self, rate, offset):
        """Add an electronic pedestal the way scoring reads it."""
        if offset is None:
            return rate
        offset = jnp.asarray(offset)
        if offset.ndim == 1:
            offset = offset.reshape((-1, 1, 1))
        if jnp.broadcast_shapes(offset.shape, rate.shape) != rate.shape:
            raise ValueError(
                f"offset of shape {offset.shape} would enlarge the image of "
                f"shape {rate.shape}; give a scalar, band or image offset"
            )
        return rate + offset

    def mean_and_variance(
        self, rates, plan, *, offset=None, variance=None, sum_bands=False
    ):
        """Return the pixel mean and the diagonal of the full covariance.

        Args:
            rates: One band of electron rates.
            plan: Ramp integration plan.
            offset: Electronic pedestal in electron/s.
            variance: Reserved for delivered-variance laws. Must be None.
            sum_bands: Band summation is unsupported.

        Returns:
            Band images of the mean and marginal variance.

        Raises:
            ValueError: If band summation, delivered variance or incompatible rates
                are supplied.
        """
        if sum_bands:
            raise ValueError("sum_bands=True is unsupported for a calibrated band")
        rate = self._rate_image(rates, variance)
        diagonal, readout = self._noise(rate, plan)
        mean = self._electronic(rate, offset)
        return mean, diagonal + readout.row**2 + readout.column**2

    def draw(self, key, rates, plan, *, offset=None, variance=None):
        """Sample independent pixel noise and one offset per row and column.

        Args:
            key: JAX random key for this exposure.
            rates: One band of per-pixel electron rates.
            plan: Ramp integration plan.
            offset: Electronic pedestal in electron/s.
            variance: Reserved for delivered-variance laws. Must be None.

        Returns:
            Simulated rate image with a leading band axis.
        """
        rate = self._rate_image(rates, variance, sampling=True)
        diagonal, readout = self._noise(rate, plan)
        pixel_key, row_key, column_key = jax.random.split(key, 3)
        ny, nx = self.shape
        mean = self._electronic(rate, offset)
        return (
            mean
            + jnp.sqrt(diagonal) * jax.random.normal(pixel_key, rate.shape, rate.dtype)
            + readout.row * jax.random.normal(row_key, (ny, 1), rate.dtype)
            + readout.column * jax.random.normal(column_key, (1, nx), rate.dtype)
        )

    def _retained(self, observation, rates, offset):
        """Sanitize the retained problem before factorization, division or logs."""
        if observation.valid.shape != (1, *self.shape):
            raise ValueError("observation must contain one band on the detector shape")
        prepared, observed, pedestal, bits, active = self._scoring_inputs(
            observation, rates, offset
        )
        rate = prepared.planet[0]
        diag, readout = self._noise(rate, observation.plan)
        residual = observed[0] - (rate + pedestal[0])
        bad = (
            ~((self.variance_floor_e2_per_s2 > 0) & (self.variance_slope_e_per_s >= 0))
            | ~((self.row_rms_e_per_s >= 0) & (self.column_rms_e_per_s >= 0))
            | (diag <= 0)
            | ~jnp.isfinite(diag)
            | ~jnp.isfinite(residual)
            | ~jnp.isfinite(readout.row**2 + readout.column**2)
        )
        valid = observation.valid[0]
        word = rates.status | jnp.bitwise_or.reduce(
            jnp.where(
                valid, bits[0] | jnp.where(bad, jnp.int32(INFEASIBLE_RATE), 0), 0
            ),
            axis=None,
        )
        use = valid & (word == 0)
        diag = jnp.where(use, diag, 1.0)
        readout = _Readout(
            jnp.where(jnp.any(use), readout.row, 0.0),
            jnp.where(jnp.any(use), readout.column, 0.0),
        )
        w, capacitance = _weighted_capacitance(readout, diag, use)
        return _Retained(
            readout,
            capacitance,
            w,
            diag,
            jnp.where(use, residual, 0.0),
            use & active[0],
            rate,
            word,
        )

    def _joint_score(self, observation, rates, offset):
        """Use the matrix determinant lemma and the Woodbury quadratic form."""
        base = self._retained(observation, rates, offset)
        # A capacitance matrix that rounds to singular is a wall. Factor an
        # identity there so the value and gradient stay finite before the wall.
        chol, singular = _guarded_cholesky(base.capacitance)
        modes = jsl.cho_solve(
            (chol, True), base.readout.project(base.weight * base.residual)
        )
        # This sum of squares avoids subtraction of two large quadratic forms.
        fitted = base.readout.expand(modes, self.shape[0])
        remainder = base.residual - jnp.where(base.weight > 0, fitted, 0.0)
        quadratic = jnp.sum((jnp.sqrt(base.weight) * remainder) ** 2) + modes @ modes
        log_det = jnp.log(base.diagonal).sum() + 2 * jnp.log(jnp.diag(chol)).sum()
        value = -0.5 * (
            quadratic + log_det + observation.valid.sum() * np.log(2 * np.pi)
        )
        return value, base.status | jnp.where(
            jnp.isfinite(value) & ~singular, 0, jnp.int32(INFEASIBLE_RATE)
        )

    def information(self, observation, rates, *, offset=None):
        """Build the expected information at fixed rates and electronic offset.

        Args:
            observation: Bound single-band exposure.
            rates: Per-pixel electron rates at the base.
            offset: Base electronic pedestal.

        Returns:
            Information operator on rate and offset image tangents. If the
            capacitance rounds to singular, the status word includes
            ``INFEASIBLE_RATE`` and the operator uses an identity factor as a
            placeholder.
        """
        base = self._retained(observation, rates, offset)
        cap = base.capacitance
        chol, singular = _guarded_cholesky(cap)
        inverse = jsl.cho_solve((chol, True), jnp.eye(cap.shape[0], dtype=cap.dtype))
        slope = jnp.where(
            base.active & (base.rate > 0),
            self.variance_slope_e_per_s.astype(base.rate.dtype)
            / observation.plan.n_integrations.astype(base.rate.dtype).reshape(()),
            0.0,
        )
        return _ReadoutInformation(
            readout=base.readout,
            weight=base.weight,
            inverse=inverse,
            active=base.active,
            slope=slope,
            status=base.status | jnp.where(singular, jnp.int32(INFEASIBLE_RATE), 0),
        )

    def whiten(self, observation, residual, rates, *, offset=None):
        """Apply the symmetric standardization W = (I + B B.T)^(-1/2) D^(-1/2).

        With B = D^(-1/2) U, W.T W = C^-1 on retained pixels and W is
        invariant to the ordering of the readout modes.

        Args:
            observation: Bound single-band exposure.
            residual: Residual image in electron/s.
            rates: Electron rates defining the covariance.
            offset: Base electronic pedestal.

        Returns:
            Dimensionless whitened image with zeros on excluded pixels. If the
            capacitance rounds to singular, the values are a zero placeholder
            with zero gradient. The caller must check ``status()``, which carries
            ``INFEASIBLE_RATE`` there.
        """
        base = self._retained(observation, rates, offset)
        singular = _capacitance_is_singular(base.capacitance)
        keep = (base.weight > 0) & ~singular
        # Use unit variances before differentiating reciprocals on the wall.
        # The zero weights then give an identity capacitance for the eigensolve.
        diagonal = jnp.where(keep, base.diagonal, 1.0)
        _, cap = _weighted_capacitance(base.readout, diagonal, keep)
        inv_std = jnp.where(keep, jax.lax.rsqrt(diagonal), 0.0)
        standardized = inv_std * jnp.where(keep, residual, 0.0).reshape(keep.shape)
        modes = base.readout.project(inv_std * standardized)
        correction = _whitening_correction(cap) @ modes
        image = base.readout.expand(correction, self.shape[0])
        return jnp.where(keep, standardized - inv_std * image, 0.0)[None]
