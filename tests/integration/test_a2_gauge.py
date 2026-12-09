"""A2: the image gauge of the keyed fixture.

- (i) Each fitted wavefront basis is orthogonal to piston, tip and tilt under its own
  weight.
- (ii) The pointing of an exposure is observable beside every nuisance of the fixture.
- (iii) The detector registration is observable beside the nuisances and the pointing,
  or else it stays static in a fit.

The statistic of (ii) and (iii) is the one of the spec: the data derivatives of the
keyed forward are noise-whitened and prior-scaled, with no prior rows; the columns of a
block are projected off the joint span of the other columns; the statistic is the
square root of the smallest generalized eigenvalue of the residual Gram matrix against
the block Gram matrix, that is the sine of the smallest angle between the block and
the span of the others (one when they are orthogonal, zero when a combination of the
block is absorbed).
"""

import functools

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import keyed_fixture as kf
import numpy as np
import pytest
import scipy.linalg
from hwoutils.testing import ulps
from test_nircam_band_path import _inputs

# Thresholds fixed before any result was seen (the spec): a pointing block must keep
# 0.3 of its norm outside the nuisance span, a registration block 0.1.
POINTING_MIN = 0.3
REGISTRATION_MIN = 0.1


# ------------------------------------------------------------------------ (i)


def _weighted_cosines(basis, weight, xy_m):
    """Largest cosine between a mode and piston, tip or tilt under ``weight``."""
    modes = np.asarray(basis, dtype=np.float64).reshape(len(basis), -1)
    frame = np.stack([np.ones_like(xy_m[0]), xy_m[0], xy_m[1]]).reshape(3, -1)
    w = np.asarray(weight, dtype=np.float64).ravel()
    gram = (frame * w) @ modes.T
    unit_frame = np.sqrt(np.einsum("ip,p,ip->i", frame, w, frame))
    unit_modes = np.sqrt(np.einsum("ip,p,ip->i", modes, w, modes))
    return np.abs(gram / unit_frame[:, None] / unit_modes[None, :]).max()


def _bases():
    built = kf.rich_instrument()
    inputs = _inputs()
    xy_m = np.asarray(built.optics.pupil_xy_m, dtype=np.float64)
    lyot = np.asarray(inputs.lyot_amplitude) * np.asarray(inputs.si_support)
    return {
        "ote": (built.ote_basis.B, np.asarray(inputs.pupil_amplitude)),
        "si": (built.optics.si_basis, lyot),
    }, xy_m


@vv.case("scene-fits", "code-verification", basis="floating-point")
@pytest.mark.parametrize("name", ["ote", "si"])
def test_each_basis_is_orthogonal_to_piston_tip_and_tilt_under_its_weight(name):
    """A2(i): the weighted cosine of each mode with 1, x and y is at the rounding floor.

    Truth source: the nominal weights (the entrance pupil amplitude for the OTE basis,
    the Lyot amplitude times the SI support for the SI basis) and the pupil
    coordinates, with the cosine formed in float64 on the host from the stored modes.
    Tolerance basis: floating-point, ``ulps(64, 1)`` in the active lane (the projection
    is made on the host in float64 and stored at the lane precision).
    Fails if: a mode is a true tilt (the mutant below appends the x coordinate, whose
    cosine with the tilt is one).
    """
    bases, xy_m = _bases()
    basis, weight = bases[name]
    assert _weighted_cosines(basis, weight, xy_m) < float(ulps(64, 1.0))
    tilted = np.concatenate([np.asarray(basis), xy_m[0][None]])
    assert _weighted_cosines(tilted, weight, xy_m) > 0.1


# ------------------------------------------------------------------- (ii) and (iii)


def _registration_leaf(model):
    return model.observatory.instruments[0].detector.registration_mas


def _blocks():
    """The fitted leaves of the fixture, ``(name, getter, prior scale)``.

    Prior scales: a pointing of 5 mas, an OTE mode of 20 nm and an SI mode of 4 nm (the
    spread the fixture draws them from), a stop shift of 0.03 m, a star flux scale of
    0.05, a registration of 5 mas. They set the column units only: the statistic does
    not depend on them.
    """
    blocks = [
        (f"point{e}", lambda m, e=e: m.exposures[e].pointing.offset_mas, 5.0)
        for e in range(4)
    ]
    blocks += [
        (f"ote{e}", lambda m, e=e: m.telescope_epochs[e].surface.basis.coeffs, 20.0)
        for e in range(2)
    ]
    blocks += [
        (f"si{e}", lambda m, e=e: m.instrument_epochs[e].si_coeffs, 4.0)
        for e in range(2)
    ]
    blocks += [
        (f"shift{e}", lambda m, e=e: m.states[e].placement.shift_m, 0.03)
        for e in range(2)
    ]
    blocks += [
        (f"flux{e}", lambda m, e=e: m.scenes[e].star.flux_scale, 0.05) for e in range(2)
    ]
    blocks.append(("reg", _registration_leaf, 5.0))
    return blocks


def _whitened_jacobian(model, data):
    """Columns of the whitened, prior-scaled data Jacobian, by block name.

    The noise is synthetic and stated once: a floor of 1e-3 of the peak plus a shot
    term of 1e-3 of the peak times the prediction (variance), a stand-in for the read
    and photon noise of a calibrated frame. The registration leaf is a static ``None``
    in the built instrument; it is a free leaf at zero here.
    """
    model = eqx.tree_at(
        _registration_leaf, model, jnp.zeros(2), is_leaf=lambda x: x is None
    )
    forwards = kf.forwards(model, data)
    blocks = _blocks()
    values = [jnp.asarray(get(model)) for _, get, _ in blocks]
    sizes = [v.size for v in values]
    shapes = [v.shape for v in values]
    theta0 = jnp.concatenate([v.ravel() for v in values])

    def predict(theta):
        parts = jnp.split(theta, np.cumsum(sizes)[:-1])
        leaves = tuple(p.reshape(s) for p, s in zip(parts, shapes, strict=True))
        moved = eqx.tree_at(
            lambda m: tuple(get(m) for _, get, _ in blocks), model, leaves
        )
        out = {}
        for forward in forwards:
            for row, image in zip(forward.rows, forward(moved), strict=True):
                out[row] = image[0].ravel()
        return jnp.concatenate([out[i] for i in range(len(data))])

    nominal = predict(theta0)
    jac = np.asarray(jax.jacfwd(predict)(theta0))
    peak = float(jnp.max(jnp.abs(nominal)))
    sigma = np.sqrt((1e-3 * peak) ** 2 + 1e-3 * peak * np.abs(np.asarray(nominal)))
    scales = np.concatenate(
        [np.full(n, s) for n, (_, _, s) in zip(sizes, blocks, strict=True)]
    )
    whitened = jac / sigma[:, None] * scales[None, :]
    columns, start = {}, 0
    for (name, _, _), n in zip(blocks, sizes, strict=True):
        columns[name] = whitened[:, start : start + n]
        start += n
    return columns


def least_observable(block, others):
    """Square root of the smallest generalized eigenvalue of the residual Gram matrix.

    Args:
        block: Columns ``(m, p)`` of the block under test.
        others: Columns ``(m, q)`` it must be observable beside.

    Returns:
        The sine of the smallest angle between the block and the span of ``others``.
    """
    coefficients = np.linalg.lstsq(others, block, rcond=None)[0]
    residual = block - others @ coefficients
    values = scipy.linalg.eigh(
        residual.T @ residual, block.T @ block, eigvals_only=True
    )
    return float(np.sqrt(max(values.min(), 0.0)))


def _nuisance(columns):
    names = [n for n in columns if not n.startswith("point") and n != "reg"]
    return np.hstack([columns[n] for n in names])


@functools.cache
def _columns():
    fx = kf.rich()
    return _whitened_jacobian(fx.model, fx.data)


def _tilted_columns():
    """The same Jacobian with a true tilt as the first OTE mode of both epochs."""
    fx = kf.rich()
    x_nm = 100.0 * np.asarray(fx.built.optics.pupil_xy_m)[0]
    where = lambda m: tuple(  # noqa: E731
        m.telescope_epochs[e].surface.basis.B for e in range(2)
    )
    tilted = tuple(jnp.asarray(b).at[0].set(jnp.asarray(x_nm)) for b in where(fx.model))
    return _whitened_jacobian(eqx.tree_at(where, fx.model, tilted), fx.data)


@pytest.mark.float64_only(reason="a float64 Jacobian of the keyed forward")
@pytest.mark.medium(reason="a forward-mode Jacobian of 48 leaves through the forward")
@vv.case("scene-fits", "code-verification", basis="spike")
def test_the_pointing_of_each_exposure_is_observable_beside_every_nuisance():
    """A2(ii): pointing against the wavefront, stop, flux and SI nuisances.

    Truth source: the data Jacobian of the keyed forward on the four-exposure fixture
    (telescope epoch coefficients, instrument epoch coefficients, stop shifts and star
    flux scales as nuisances; no prior rows). The statistic is evaluated for the two
    pointing columns of each exposure and, as the strictest reading, for all eight
    pointing columns as one block.
    Tolerance basis: the threshold 0.3 is fixed by the spec before any result;
    measured here 0.705, 0.708, 0.764 and 0.751 per exposure (the two columns of an
    exposure are orthogonal, so each alone keeps 0.71) and 0.507 for the joint block.
    Fails if: a basis carries a true tilt (the mutant below puts one in the OTE basis
    of both epochs: the joint statistic falls to 1e-8), or a nuisance column equals the
    sum of the two pointing columns of an exposure (the statistic falls to 0 while each
    column alone keeps 0.71).
    """
    columns = _columns()
    nuisance = _nuisance(columns)
    per_exposure = [least_observable(columns[f"point{e}"], nuisance) for e in range(4)]
    joint = least_observable(
        np.hstack([columns[f"point{e}"] for e in range(4)]), nuisance
    )
    assert min(per_exposure) >= POINTING_MIN
    assert joint >= POINTING_MIN

    point0 = columns["point0"]
    summed = np.hstack([nuisance, point0.sum(axis=1, keepdims=True)])
    assert least_observable(point0, summed) < 1e-3
    alone = [
        least_observable(point0[:, [i]], np.hstack([nuisance, point0[:, [1 - i]]]))
        for i in range(2)
    ]
    assert min(alone) > 0.6


@pytest.mark.float64_only(reason="a float64 Jacobian of the keyed forward")
@pytest.mark.medium(reason="a forward-mode Jacobian of 48 leaves through the forward")
def test_a_true_tilt_in_the_ote_basis_makes_the_pointing_unobservable():
    """The failing mutant of A2(ii): a tilt mode in the OTE basis of both epochs."""
    columns = _tilted_columns()
    joint = least_observable(
        np.hstack([columns[f"point{e}"] for e in range(4)]), _nuisance(columns)
    )
    assert joint < 0.1 * POINTING_MIN


@pytest.mark.float64_only(reason="a float64 Jacobian of the keyed forward")
@pytest.mark.medium(reason="a forward-mode Jacobian of 48 leaves through the forward")
@vv.case("scene-fits", "code-verification", basis="spike")
def test_the_registration_is_observable_beside_the_nuisances_and_the_pointing():
    """A2(iii): the registration block beside the nuisances and all pointing columns.

    Truth source and statistic as in (ii). The mask shadow moves with the registration
    and not with a pointing change, which is what separates the two.
    Tolerance basis: the threshold 0.1 is fixed by the spec before any result;
    measured 0.219 (0.568 against the nuisances alone). A pass keeps the registration
    available as a leaf; below the threshold it stays static.
    Fails if: a second parameter owns the same displacement (the statistic falls to
    1e-15).
    """
    columns = _columns()
    pointing = np.hstack([columns[f"point{e}"] for e in range(4)])
    others = np.hstack([_nuisance(columns), pointing])
    assert least_observable(columns["reg"], others) >= REGISTRATION_MIN

    twice = np.hstack([others, columns["reg"]])
    assert least_observable(columns["reg"], twice) < 1e-3
