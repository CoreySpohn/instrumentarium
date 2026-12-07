"""Draw moments for single pixels and native detector rows and columns."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optixstuff as ox
import pytest
from hwoutils.testing import ulps
from scipy.stats import chi2, norm
from test_nircam_noise_contract import make_detector, rates

N_DRAW = 20000
MOMENT_DRAW_COUNT = 2**17


@eqx.filter_jit
def _draw(det, keys, rate, plan, offset):
    return jax.vmap(lambda k: det.draw(k, rate, plan, offset=offset))(keys)


@pytest.fixture(scope="module")
def variance_ratios():
    """Each statistic has 20000 independent exposures and a scaled chi-square law."""
    ny, nx = 3, 4
    det = make_detector((ny, nx))
    plan = ox.RampPlan(1.0, 4, 3)
    base = np.arange(1.0, ny * nx + 1).reshape(1, ny, nx)
    samples = np.asarray(
        _draw(
            det,
            jax.random.split(jax.random.key(2791), N_DRAW),
            rates(base),
            plan,
            jnp.asarray(0.25),
        ),
        dtype=float,
    )[:, 0]
    white = (0.75 + 0.5 * base[0]) / 3
    row, col = 0.875**2 / 3, 0.625**2 / 3
    # A row mean retains its own row offset and averages nx column offsets.
    return {
        "row": samples.mean(axis=2).var(axis=0, ddof=1)
        / (white.mean(1) / nx + row + col / nx),
        "column": samples.mean(axis=1).var(axis=0, ddof=1)
        / (white.mean(0) / ny + col + row / ny),
        "pixel": samples.var(axis=0, ddof=1).ravel() / (white + row + col).ravel(),
    }


def test_draw_standardized_variances(variance_ratios, record_property):
    """The Gaussian fourth cumulant is zero, giving SE(s^2)/v = sqrt(2/(n-1))."""
    for name, ratios in variance_ratios.items():
        z = (ratios - 1) * np.sqrt((N_DRAW - 1) / 2)
        assert np.all(np.isfinite(z))
        record_property(f"{name}_variance_z", z.tolist())
        print(f"{name} variance z {np.array2string(z, precision=6)}")


@pytest.fixture
def allocated_level(request):
    """Two-sided level per statistic from the shared stochastic allocation."""
    try:
        return request.getfixturevalue("allocated_level")
    except pytest.FixtureLookupError as error:
        if error.argname != "allocated_level":
            raise
        pytest.skip(
            "Pending a shared stochastic registry allocation for draw statistics"
        )


def test_draw_variances_at_allocated_level(allocated_level, variance_ratios):
    """Use exact marginal sample-variance intervals at each allocated level."""
    df = N_DRAW - 1
    lower, upper = chi2.ppf(allocated_level / 2, df), chi2.isf(allocated_level / 2, df)
    for ratios in variance_ratios.values():
        assert np.all((lower <= df * ratios) & (df * ratios <= upper))


@pytest.fixture(scope="module")
def moment_errors():
    """Sample the Gaussian moment grid including each permissible zero noise field."""
    n = MOMENT_DRAW_COUNT
    plan = ox.RampPlan(1.0, 4, 3)
    largest = np.zeros(2)
    key = jax.random.key(2700)
    for changes in (
        {},
        {"variance_slope_e_per_s": 0.0},
        {"row_rms_e_per_s": 0.0},
        {"column_rms_e_per_s": 0.0},
    ):
        det = make_detector((1, 1), **changes)
        for signal in (0.01, 1.0, 100.0):
            rate = rates([[[signal]]])
            for offset in (None, 3.0):
                key, subkey = jax.random.split(key)
                electronic = None if offset is None else jnp.asarray(offset)
                mean, variance = det.mean_and_variance(rate, plan, offset=electronic)
                reference = (
                    0.75
                    + changes.get("variance_slope_e_per_s", 0.5) * signal
                    + changes.get("row_rms_e_per_s", 0.875) ** 2
                    + changes.get("column_rms_e_per_s", 0.625) ** 2
                ) / 3
                assert abs(variance.item() - reference) <= ulps(6, variance)
                assert abs(mean.item() - (signal + (offset or 0.0))) <= ulps(2, mean)
                draws = np.asarray(
                    _draw(det, jax.random.split(subkey, n), rate, plan, electronic),
                    dtype=float,
                )
                m, v = mean.item(), variance.item()
                z = [
                    (draws.mean() - m) / np.sqrt(v / n),
                    (draws.var(ddof=1) - v) / (v * np.sqrt(2 / (n - 1))),
                ]
                largest = np.maximum(largest, np.abs(z))
    return largest


@pytest.mark.slow(reason="131072 draws in each of 24 Gaussian moment cells")
def test_draw_moment_grid(moment_errors, record_property):
    assert np.all(np.isfinite(moment_errors))
    record_property("moment_grid_max_abs_z", moment_errors.tolist())
    print("maximum mean and variance z", moment_errors)


@pytest.mark.slow(reason="allocated levels for the 24 draw moment cells")
def test_moment_grid_at_allocated_level(allocated_level, moment_errors):
    critical = norm.isf(allocated_level / 2)
    assert np.all(moment_errors <= critical)
    # Cantelli power bounds for a shift by 0.1 sigma and variance gains of
    # one-half and two, in standard errors under the alternative.
    gaps = [0.1 * np.sqrt(MOMENT_DRAW_COUNT) - critical]
    for gain in (0.5, 2.0):
        shift = abs(gain - 1) * np.sqrt((MOMENT_DRAW_COUNT - 1) / 2)
        gaps.append((shift - critical) / gain)
    assert 1 - 1 / (1 + max(min(gaps), 0.0) ** 2) >= 0.99
