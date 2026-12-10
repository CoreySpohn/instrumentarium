"""N4 and head row H2: draw moments of the row, column and pixel noise.

Each statistic is decided at the level its registered allocation gives, with
the exact sampling law of a Gaussian sample: normal for a mean of known
variance and scaled chi-square for a sample variance.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optixstuff as ox
import pytest
from hwoutils.testing import ulps
from scipy.stats import chi2, norm
from test_error_budget_registry import (
    DRAW_SHAPE,
    DRAW_STATISTICS,
    MOMENT_CELLS,
    MOMENT_OFFSETS,
    MOMENT_SIGNALS,
    register,
)
from test_nircam_noise_contract import make_detector, rates

N_DRAW = 20000
MOMENT_DRAW_COUNT = 2**17
DRAW_DECISIONS = {
    cell: register(f"N4 draw {cell}", tails=2, level=1e-4 / len(DRAW_STATISTICS))
    for cell in DRAW_STATISTICS
}
MOMENT_DECISIONS = {
    cell: register(f"N4 moment {cell}", tails=2, level=1e-4 / len(MOMENT_CELLS))
    for cell in MOMENT_CELLS
}
MOMENT_CHANGES = {
    "none": {},
    "no slope": {"variance_slope_e_per_s": 0.0},
    "no row": {"row_rms_e_per_s": 0.0},
    "no column": {"column_rms_e_per_s": 0.0},
}


@eqx.filter_jit
def _draw(det, keys, rate, plan, offset):
    return jax.vmap(lambda k: det.draw(k, rate, plan, offset=offset))(keys)


def _interval(decision, df):
    """Central interval of a chi-square statistic at the decision's level."""
    return chi2.ppf(decision.tail_level, df), chi2.isf(decision.tail_level, df)


@pytest.fixture(scope="module")
def variance_ratios():
    """Each statistic has 20000 independent exposures and a scaled chi-square law.

    Returns:
        Sample variance over the model variance, with the model variance of
        the same statistic under a mutant that drops the common-mode terms.
    """
    ny, nx = DRAW_SHAPE
    det = make_detector(DRAW_SHAPE)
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
    model = {
        "row": white.mean(1) / nx + row + col / nx,
        "column": white.mean(0) / ny + col + row / ny,
        "pixel": (white + row + col).ravel(),
    }
    # Dropping the other axis's offsets from a mean removes its common mode.
    mutant = {
        "row": white.mean(1) / nx + row,
        "column": white.mean(0) / ny + col,
        "pixel": white.ravel(),
    }
    sample = {
        "row": samples.mean(axis=2).var(axis=0, ddof=1),
        "column": samples.mean(axis=1).var(axis=0, ddof=1),
        "pixel": samples.var(axis=0, ddof=1).ravel(),
    }
    return (
        {k: sample[k] / model[k] for k in model},
        {k: sample[k] / mutant[k] for k in model},
    )


def _statistics(ratios):
    """Pair each registered decision with its chi-square statistic."""
    for cell in DRAW_STATISTICS:
        kind, *index = cell
        position = (
            np.ravel_multi_index(index, DRAW_SHAPE) if kind == "pixel" else index[0]
        )
        yield cell, DRAW_DECISIONS[cell], (N_DRAW - 1) * ratios[kind][position]


def test_n4_draw_variances(variance_ratios, record_property):
    """Row means, column means and pixels have the model variance."""
    ratios, _ = variance_ratios
    df = N_DRAW - 1
    for _, decision, statistic in _statistics(ratios):
        lower, upper = _interval(decision, df)
        assert lower <= statistic <= upper, decision.name
    z = {k: ((v - 1) * np.sqrt(df / 2)).tolist() for k, v in ratios.items()}
    for kind, values in z.items():
        record_property(f"{kind}_variance_z", values)
    print("largest variance z", max(abs(x) for v in z.values() for x in v))


def test_n4_draw_variances_have_power(variance_ratios):
    """Without its common mode each family of statistics leaves the interval."""
    _, mutants = variance_ratios
    df = N_DRAW - 1
    for kind in ("row", "column", "pixel"):
        outside = [
            not _interval(decision, df)[0] <= statistic <= _interval(decision, df)[1]
            for cell, decision, statistic in _statistics(mutants)
            if cell[0] == kind
        ]
        assert any(outside), kind


@pytest.fixture(scope="module")
def moment_statistics():
    """Sample the Gaussian moment grid including each permissible zero noise field.

    Returns:
        Per cell, the standardized mean and the scaled variance statistic.
    """
    n = MOMENT_DRAW_COUNT
    plan = ox.RampPlan(1.0, 4, 3)
    out = {}
    key = jax.random.key(2700)
    for name, changes in MOMENT_CHANGES.items():
        det = make_detector((1, 1), **changes)
        for signal in MOMENT_SIGNALS:
            rate = rates([[[signal]]])
            for offset in MOMENT_OFFSETS:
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
                out[name, signal, offset, "mean"] = (draws.mean() - m) / np.sqrt(v / n)
                out[name, signal, offset, "variance"] = (n - 1) * draws.var(ddof=1) / v
    return out


@pytest.mark.slow(reason="131072 draws in each of 24 Gaussian moment cells")
def test_n4_moment_grid(moment_statistics, record_property):
    """Mean and variance of the draw match the moments at the allocated level."""
    df = MOMENT_DRAW_COUNT - 1
    for cell, decision in MOMENT_DECISIONS.items():
        value = moment_statistics[cell]
        if cell[-1] == "mean":
            assert abs(value) <= norm.isf(decision.tail_level), decision.name
        else:
            lower, upper = _interval(decision, df)
            assert lower <= value <= upper, decision.name
    standardized = [
        abs(v) if k[-1] == "mean" else abs(v - df) / np.sqrt(2 * df)
        for k, v in moment_statistics.items()
    ]
    record_property("moment_grid_max_abs_z", float(max(standardized)))
    print("maximum mean and variance z", max(standardized))


@pytest.mark.slow(reason="allocated levels for the 24 draw moment cells")
def test_n4_moment_grid_has_power(moment_statistics):
    """A shifted mean or a variance off by half or double leaves the interval."""
    decision = next(iter(MOMENT_DECISIONS.values()))
    critical = norm.isf(decision.tail_level)
    df = MOMENT_DRAW_COUNT - 1
    lower, upper = _interval(decision, df)
    assert 0.1 * np.sqrt(MOMENT_DRAW_COUNT) > critical
    for gain in (0.5, 2.0):
        assert not lower <= df * gain <= upper
