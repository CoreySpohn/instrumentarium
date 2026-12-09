"""N2, N3 and N5 of the noise-law spec against dense NumPy references.

- N2: ``test_n2_density_against_dense`` (12 by 12, full and a masked third, and
  the restricted-precision mutant)
- N3: ``test_n3_information_against_dense_trace`` (flux, background and two
  single-pixel directions, with a mask and the cross term)
- N5: ``test_n5_two_masks_compile_once``, ``test_n5_independent_limit``; the
  masked bright pixel is in ``test_nircam_noise_contract.py``
"""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import optixstuff as ox
import pytest
from hwoutils.testing import ulps
from test_nircam_noise_contract import FLOAT64, make_detector, measurement, rates

pytestmark = FLOAT64


def covariance(det, base, count):
    """Construct the dense covariance directly from shared row and column indices."""
    row, col = np.indices(det.shape).reshape(2, -1)
    white = float(det.variance_floor_e2_per_s2) + float(
        det.variance_slope_e_per_s
    ) * np.maximum(base.ravel(), 0)
    return (
        np.diag(white)
        + float(det.row_rms_e_per_s) ** 2 * (row[:, None] == row)
        + float(det.column_rms_e_per_s) ** 2 * (col[:, None] == col)
    ) / count


@pytest.fixture
def density_case():
    det = make_detector((12, 12))
    plan = ox.RampPlan(2.0, 4, 3)
    rng = np.random.default_rng(2603)
    base = rng.uniform(0.05, 6.0, (1, *det.shape))
    observed = rng.normal(size=base.shape)
    offset = 0.375
    obs = det.bind(measurement(det, observed, plan), plan)
    valid = np.ones(base.size, bool)
    valid[rng.choice(base.size, base.size // 3, replace=False)] = False
    return det, obs, base, offset, valid.reshape(base.shape)


def dense_score(matrix, residual, valid):
    keep = valid.ravel()
    cov = matrix[np.ix_(keep, keep)]
    delta = residual.ravel()[keep]
    sign, log_det = np.linalg.slogdet(cov)
    assert sign == 1
    return -0.5 * (
        delta @ np.linalg.solve(cov, delta) + log_det + len(delta) * np.log(2 * np.pi)
    )


def test_n2_density_against_dense(density_case, record_property):
    """Allow a pixel reduction and two triangular solves of modal order."""
    det, obs, base, offset, mask = density_case
    matrix = covariance(det, base, 3)
    residual = np.asarray(obs.observed) - base - offset
    score = jax.jit(
        lambda valid: det.log_prob(
            replace(obs, valid=valid), rates(base), offset=offset
        )
    )
    for name, valid in (("full", np.ones_like(mask)), ("retained", mask)):
        ref = dense_score(matrix, residual, valid)
        error = abs(float(score(valid)) - ref)
        tol = float(ulps(base.size + 2 * sum(det.shape), ref))
        assert error <= tol
        record_property(f"{name}_density_error", float(error))
        print(f"{name} density absolute error {error:.12g}")
    keep = mask.ravel()
    delta = residual.ravel()[keep]
    restricted = np.linalg.inv(matrix)[np.ix_(keep, keep)]
    mutant_gap = abs(
        0.5
        * (
            delta @ restricted @ delta
            - delta @ np.linalg.solve(matrix[np.ix_(keep, keep)], delta)
        )
    )
    assert mutant_gap > tol
    record_property("restricted_precision_gap", float(mutant_gap))
    print("restricted precision gap", mutant_gap)


def test_n5_two_masks_compile_once(density_case, record_property):
    """Two masks of one shape share a compilation and each match the dense score."""
    det, obs, base, offset, _ = density_case
    matrix = covariance(det, base, 3)
    residual = np.asarray(obs.observed) - base - offset
    rng = np.random.default_rng(88)
    masks = []
    for fraction in (4, 2):
        valid = np.ones(base.size, bool)
        valid[rng.choice(base.size, base.size // fraction, replace=False)] = False
        masks.append(valid.reshape(base.shape))
    assert masks[0].shape == masks[1].shape and (masks[0] != masks[1]).any()
    traces = 0

    @jax.jit
    def score(valid):
        nonlocal traces
        traces += 1
        return det.log_prob(replace(obs, valid=valid), rates(base), offset=offset)

    for valid in masks:
        ref = dense_score(matrix, residual, valid)
        error = abs(float(score(valid)) - ref)
        assert error <= float(ulps(base.size + 2 * sum(det.shape), ref))
        record_property(f"mask_{int(valid.sum())}_error", float(error))
    assert traces == 1
    assert score._cache_size() == 1
    record_property("trace_count", traces)


@pytest.mark.medium(reason="compiles information, score derivatives and whitening")
def test_n3_information_against_dense_trace(record_property):
    """Compare rate/offset basis and mixed directions at a masked base."""
    det = make_detector((3, 4))
    plan = ox.RampPlan(0.75, 4, 3)
    base = np.linspace(0.2, 1.8, 12).reshape(1, *det.shape)
    rng = np.random.default_rng(614)
    keep = rng.permutation([True] * 8 + [False] * 4)
    obs = det.bind(measurement(det, base, plan, valid=keep.reshape(base.shape)), plan)
    full = covariance(det, base, 3)
    cov = full[np.ix_(keep, keep)]
    precision = np.linalg.inv(cov)
    condition = np.linalg.cond(cov)
    n = base.size
    flat = np.eye(2 * n)
    flux = np.r_[base.ravel(), np.zeros(n)]
    background = np.r_[np.ones(n), np.zeros(n)]
    p, q = next(
        (i, j)
        for i in np.flatnonzero(keep)
        for j in np.flatnonzero(keep)
        if i // 4 != j // 4 and i % 4 != j % 4
    )
    dirs = np.vstack(
        [flux, background, flat[p], flat[q], flat, rng.normal(size=(3, 2 * n))]
    )
    d_mean = (dirs[:, :n] + dirs[:, n:])[:, keep]
    d_cov = np.stack(
        [np.diag(d[:n][keep] * float(det.variance_slope_e_per_s) / 3) for d in dirs]
    )
    weighted = precision @ d_cov
    variance_term = 0.5 * np.einsum("iab,jba->ij", weighted, weighted)
    ref = d_mean @ precision @ d_mean.T + variance_term
    info = det.information(obs, rates(base), offset=0.5)

    def product(direction):
        return jnp.stack(info.product(*direction.reshape(2, *base.shape))).ravel()

    actual = np.asarray(jax.jit(jax.vmap(product))(dirs)) @ dirs.T
    error = np.max(abs(actual - ref))
    tol = 32 * condition * np.finfo(float).eps
    assert error <= tol * np.linalg.norm(ref, np.inf)
    # Subtract the pure mean block for the two disjoint pixels. The variance
    # contribution alone detects an implementation that drops their coupling.
    cross = actual[2, 3] - actual[2, 4 + n + q]
    assert variance_term[2, 3] > 0
    assert abs(cross - variance_term[2, 3]) <= tol * abs(ref[2, 3])
    for key, value in (
        ("information_max_error", error),
        ("condition", condition),
        ("pixel_cross", actual[2, 3]),
        ("variance_cross", cross),
    ):
        record_property(key, float(value))
        print(key, value)

    # Differentiate the actual score at the same base. The Gaussian score
    # has one mean term and a diagonal covariance derivative.
    dr, do = jax.grad(
        lambda x, o: det.log_prob(obs, rates(x), offset=o), argnums=(0, 1)
    )(jnp.asarray(base), jnp.full(base.shape, 0.5))
    projected = precision @ np.full(keep.sum(), -0.5)
    rate_score = projected + (0.5 * float(det.variance_slope_e_per_s) / 3) * (
        projected**2 - np.diag(precision)
    )
    np.testing.assert_allclose(
        np.asarray(dr).ravel()[keep], rate_score, atol=tol, rtol=tol
    )
    np.testing.assert_allclose(
        np.asarray(do).ravel()[keep], projected, atol=tol, rtol=tol
    )
    assert np.all(np.asarray(dr).ravel()[~keep] == 0)
    assert np.all(np.asarray(do).ravel()[~keep] == 0)

    def whiten(v):
        return det.whiten(
            obs, jnp.where(obs.valid, v.reshape(base.shape), jnp.nan), rates(base)
        ).ravel()

    transform = np.asarray(jax.jit(jax.vmap(whiten))(np.eye(n))).T
    assert np.all(transform[~keep] == 0) and np.all(transform[:, ~keep] == 0)
    w = transform[np.ix_(keep, keep)]
    whitening_error = np.max(abs(w @ cov @ w.T - np.eye(keep.sum())))
    assert whitening_error <= tol
    record_property("whitening_error", float(whitening_error))
    print("whitening error", whitening_error)


def test_n5_independent_limit(density_case, record_property):
    """Zero common mode amplitudes recover the independent Gaussian log density."""
    _, obs, base, offset, valid = density_case
    det = make_detector(base.shape[1:], row_rms_e_per_s=0.0, column_rms_e_per_s=0.0)
    obs = replace(obs, valid=jnp.asarray(valid))
    rate = rates(base)
    mean, variance = det.mean_and_variance(rate, obs.plan, offset=offset)
    diag = (0.75 + 0.5 * base) / 3
    np.testing.assert_array_max_ulp(mean, base + offset, maxulp=1)
    np.testing.assert_array_max_ulp(variance, diag, maxulp=2)
    e = np.asarray(obs.observed)[valid] - (base[valid] + offset)
    ref = -0.5 * np.sum(e**2 / diag[valid] + np.log(2 * np.pi * diag[valid]))
    error = abs(float(det.log_prob(obs, rate, offset=offset)) - ref)
    assert error <= ulps(len(e) + 6, ref)
    record_property("independent_density_error", float(error))
    print("independent limit error", error)
    with pytest.raises(ValueError, match="sum_bands"):
        det.mean_and_variance(rate, obs.plan, sum_bands=True)
