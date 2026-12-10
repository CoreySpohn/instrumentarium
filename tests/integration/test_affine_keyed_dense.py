"""Preliminary dense checks D1 to D5 of the variable-projection engine on keyed rows.

A target row (star and a thermal companion) and a reference row (star alone) on one
small Gaussian-pupil crop, through the real ``ObservationForward``, the Gaussian
likelihood of the stated variance and the keyed affine term. The affine leaves are the
two star flux scales and the companion flux scale (a length-1 array leaf); the
nonlinear leaves are the two pointing offsets and the stop shift (length-2 array
leaves), so the Schur products run on array entries.

This is a preliminary run of the checks of card G4-I1. It does not replace the card:
that one needs the stacked low-rank likelihood and the disk operator, and adds D6, D7
and D9.

Truth source: a dense joint objective written here from ``term.predict`` alone, with
``jax.grad`` and ``jax.hessian`` over the nine joint unknowns and a dense reduced
objective whose columns are differences of the forward and whose solve is
differentiated through. It shares no code with the column builders, the QR solve, the
envelope gradient or the matrix-free products.

Tolerance basis (floating-point): ``1e3 * eps * cond`` of the dense joint curvature
after column equilibration (``cond`` is computed in the test and bounds the error of
the dense inverse and of the QR solve alike), applied to each entry relative to the
geometric mean of its two diagonal scales; the gradient checks use the same factor
relative to the largest entry. D4 and D5 are exact-algebra identities held to the same
floor. The stationarity check of D1 asks the joint gradient at the stop to fall by
``1e-6`` from its size at the start.
"""

from types import SimpleNamespace

import equinox as eqx
import jax
import jax.numpy as jnp
import keyed_fixture as kf
import numpy as np
import pytest
from hwoutils.model_paths import assign
from photomancy import KeyedAffineTerm
from photomancy.infer import Newton, run
from photomancy.infer.affine import (
    AffineLeaves,
    AffineSystem,
    _reduced_objective,
    affine_widths,
)
from photomancy.infer.fit import Fit
from priorities import Normal

pytestmark = [
    pytest.mark.float64_only(reason="dense float64 reference of the joint curvature"),
    pytest.mark.slow(
        reason="building the keyed fixture alone compiles about 500 programs and each "
        "dense reference differentiates the forward twice (about 1200 programs for the "
        "file, minutes on a runner), far over the quick-tier program budget"
    ),
]

AFFINE = (
    "scenes[0].star.flux_scale",
    "scenes[1].star.flux_scale",
    "scenes[0].planets[0].flux_scale",
)
THETA = (
    "exposures[0].pointing.offset_mas",
    "exposures[1].pointing.offset_mas",
    "states[0].placement.shift_m",
)
LAWS = {
    AFFINE[0]: Normal(1.0, 10.0),
    AFFINE[1]: Normal(1.0, 10.0),
    AFFINE[2]: Normal(jnp.array([100.0]), 1000.0),
    THETA[0]: Normal(jnp.array([0.0, 0.0]), 5.0),
    THETA[1]: Normal(jnp.array([6.0, -4.0]), 5.0),
    THETA[2]: Normal(jnp.array([0.0, 0.0]), 0.05),
}
LEAVES = AffineLeaves(AFFINE)
N_THETA, N_C = 6, 3
EPS = np.finfo(np.float64).eps


class Setup:
    """The fixture, the term, the fit and the dense references."""

    def __init__(self):
        fx = kf.affine_pair()
        self.fx = fx
        self.term = KeyedAffineTerm.from_data((fx.forward,), fx.data, AFFINE)
        self.like = self.term.likelihood
        self.fit = Fit(fx.model, dict(LAWS), (self.term,))
        loc = np.concatenate([np.ravel(LAWS[p].loc) for p in (*THETA, *AFFINE)])
        scale = np.concatenate(
            [
                np.ravel(np.broadcast_to(LAWS[p].scale, np.shape(LAWS[p].loc) or ()))
                for p in (*THETA, *AFFINE)
            ]
        )
        self.loc, self.scale = jnp.asarray(loc), jnp.asarray(scale)
        # One program each, shared by every check; eager calls would compile per op.
        self.predict_j = jax.jit(self.predict)
        self.joint_grad = jax.jit(jax.grad(self.joint))
        self.joint_hessian = jax.jit(jax.hessian(self.joint))
        self.dense_vg = jax.jit(jax.value_and_grad(self.dense_reduced, has_aux=True))
        self.jac = jax.jit(jax.jacfwd(self.predict))
        self.cache = {}

    def once(self, key, build):
        """Compute ``build()`` once per module and keep it."""
        if key not in self.cache:
            self.cache[key] = build()
        return self.cache[key]

    def model_at(self, x, base=None):
        """The model with the nine joint unknowns ``x = [theta (6), c (3)]``."""
        model = self.fx.model if base is None else base
        at = 0
        for path in (*THETA, *AFFINE):
            size = int(np.prod(jnp.shape(self.fit.free[path].loc) or (1,)))
            shape = jnp.shape(self.fit.free[path].loc)
            value = x[at : at + size]
            model = assign(model, path, value.reshape(shape) if shape else value[0])
            at += size
        return model

    def predict(self, x):
        """Flat prediction at the joint unknowns."""
        return self.term.predict(self.model_at(x))

    def joint(self, x):
        """Joint negative log posterior over ``(theta, c)``, dense and independent."""
        resid = (self.like.data - self.predict(x)) / self.fx.sigma
        return 0.5 * resid @ resid + 0.5 * jnp.sum(((x - self.loc) / self.scale) ** 2)

    def dense_reduced(self, theta):
        """Dense reduced objective: columns by differencing, solve differentiated."""
        zero = jnp.zeros(N_C)
        m0 = self.predict(jnp.concatenate([theta, zero]))
        cols = jnp.stack(
            [
                self.predict(jnp.concatenate([theta, jnp.eye(N_C)[j]])) - m0
                for j in range(N_C)
            ],
            axis=1,
        )
        phi = cols / self.fx.sigma
        z = (self.like.data - m0) / self.fx.sigma
        prior = jnp.diag(1.0 / self.scale[N_THETA:] ** 2)
        mean = self.loc[N_THETA:]
        rhs = phi.T @ z + prior @ mean
        c = jnp.linalg.solve(phi.T @ phi + prior, rhs)
        r = z - phi @ c
        quad = 0.5 * r @ r + 0.5 * (c - mean) @ prior @ (c - mean)
        theta_prior = 0.5 * jnp.sum(
            ((theta - self.loc[:N_THETA]) / self.scale[:N_THETA]) ** 2
        )
        return quad + theta_prior, c


@pytest.fixture(scope="module")
def setup():
    """Build once: the forward compiles are the cost."""
    return Setup()


THETA_A = jnp.array([1.5, -2.0, 7.0, -3.0, 0.02, -0.015])


def engine_theta_grad(setup, theta, term=None):
    """Envelope gradient of the reduced objective in the flat nonlinear order.

    The engine objective is differentiated in ``theta`` only, so the reverse pass never
    touches the scene's other leaves.
    """
    if term is None:
        return setup.once("engine", lambda: engine_theta_grad(setup, theta, setup.term))
    mean, precision = LEAVES.prior(setup.fit)
    objective = _reduced_objective(term, term.likelihood, LEAVES, mean, precision, None)

    def at(th):
        return objective(setup.model_at(jnp.concatenate([th, jnp.ones(N_C)])))

    (value, (c, _)), grad = jax.jit(jax.value_and_grad(at, has_aux=True))(theta)
    prior = (theta - setup.loc[:N_THETA]) / setup.scale[:N_THETA] ** 2
    model = LEAVES.write(setup.model_at(jnp.concatenate([theta, jnp.ones(N_C)])), c)
    return grad + prior, SimpleNamespace(value=value, c=c, model=model)


def _get(tree, path):
    from hwoutils.model_paths import resolve

    return resolve(tree, path)


def equilibrated_cond(h):
    """Condition number of ``h`` after scaling to a unit diagonal."""
    d = 1.0 / np.sqrt(np.abs(np.diag(h)))
    return float(np.linalg.cond(h * d[:, None] * d[None, :]))


def close(got, want, cond, what):
    """Entries agree to ``1e3 * eps * cond`` of the geometric mean of the diagonals."""
    got, want = np.asarray(got), np.asarray(want)
    diag = np.sqrt(np.abs(np.diag(want)))
    scale = diag[:, None] * diag[None, :]
    err = np.max(np.abs(got - want) / scale)
    print(f"RESULT {what}: err {err:.3g} tol {1e3 * EPS * cond:.3g} cond {cond:.3g}")
    assert err < 1e3 * EPS * cond, f"{what}: {err:.3g} over {1e3 * EPS * cond:.3g}"


def test_d1_newton_stops_where_the_dense_joint_gradient_vanishes(setup):
    """D1: the engine's stop is stationary for the dense joint objective.

    Fails if the engine stops short, or leaves the inner problem unsolved, so that the
    joint gradient at ``(theta, c*)`` does not fall by ``1e-6`` from the start.
    """
    start = setup.model_at(jnp.concatenate([THETA_A, jnp.array([0.9, 1.1, 90.0])]))
    fit = eqx.tree_at(lambda f: f.model, setup.fit, start)
    post = run(fit, Newton(affine=AFFINE), jax.random.key(0))
    got = jax.tree.map(lambda a: a[0], post.samples)
    x = jnp.concatenate([jnp.ravel(got[p]) for p in (*THETA, *AFFINE)])
    x0 = jnp.concatenate([THETA_A, jnp.array([0.9, 1.1, 90.0])])
    g0 = setup.joint_grad(x0)
    g = setup.joint_grad(x)
    ratio = float(jnp.max(jnp.abs(g))) / float(jnp.max(jnp.abs(g0)))
    cert = post.info.certificate
    print(
        f"RESULT D1: gradient ratio {ratio:.3g} verdict {cert.verdict} "
        f"steps {post.info.round_steps}"
    )
    assert ratio < 1e-6
    assert float(jnp.min(jnp.linalg.eigvalsh(setup.joint_hessian(x)))) > 0
    assert post.info.certificate.verdict in {"converged", "unverified"}


def test_d2_the_envelope_gradient_matches_the_dense_reduced_gradient(setup):
    """D2: the reduced gradient equals the gradient through the dense solve.

    Fails if a column is built at a stale point (planet column without its dependence
    on the stop state, see the mutant below), or the inner solve is differentiated.
    """
    grad, out = engine_theta_grad(setup, THETA_A)
    (dense_value, _), dense_grad = setup.dense_vg(THETA_A)
    x = jnp.concatenate([THETA_A, out.c])
    cond = equilibrated_cond(np.asarray(setup.joint_hessian(x)))
    scale = float(jnp.max(jnp.abs(dense_grad)))
    gap = float(jnp.max(jnp.abs(grad - dense_grad)))
    tol = 1e3 * EPS * cond * scale
    print(f"RESULT D2 gradient: err {gap:.3g} tol {tol:.3g} cond {cond:.3g}")
    assert gap < tol
    theta_prior = 0.5 * jnp.sum(
        ((THETA_A - setup.loc[:N_THETA]) / setup.scale[:N_THETA]) ** 2
    )
    rel = abs(float(out.value) - float(dense_value - theta_prior)) / abs(
        float(out.value)
    )
    print(f"RESULT D2 value: err {rel:.3g} tol {1e3 * EPS * cond:.3g}")
    assert rel < 1e3 * EPS * cond


class StalePlanetTerm(KeyedAffineTerm):
    """Mutant: the planet column is built at the start stop state, not the live one."""

    start: object = None

    def column_builders(self, model):
        """Columns of the parent, the planet column from the start model."""
        builders = dict(super().column_builders(model))
        builders[AFFINE[2]] = super().column_builders(self.start)[AFFINE[2]]
        return builders


def test_d2_mutant_a_planet_column_without_the_stop_dependence_fails(setup):
    """The stale planet column fails the gradient check by orders of magnitude.

    Fails if the D2 check cannot distinguish a planet column that ignores the stop
    shift (and so the live reference fraction) from the exact one.
    """
    stale = StalePlanetTerm(
        setup.term.forwards,
        setup.term.likelihood,
        AFFINE,
        start=setup.fx.model,
    )
    grad, _ = engine_theta_grad(setup, THETA_A, term=stale)
    _, dense_grad = setup.dense_vg(THETA_A)
    # Only the stop-shift entries see the stale column; the pointing ones move it too.
    gap = float(jnp.max(jnp.abs(grad - dense_grad)))
    floor = 1e-4 * float(jnp.max(jnp.abs(dense_grad)))
    print(f"RESULT D2 mutant: err {gap:.3g} must exceed {floor:.3g}")
    assert gap > floor


def _at_inner_solution(setup):
    """The model at ``THETA_A`` with the affine leaves at the inner minimizer."""
    _, out = engine_theta_grad(setup, THETA_A)
    return out.model, jnp.concatenate([THETA_A, out.c])


_schur = eqx.filter_jit(lambda system, v: system.schur(v))


def test_d4_marginal_widths_match_the_dense_inverse_hessian(setup):
    """D4: ``S^-1`` by matrix-free CG, ``Sigma_cc`` and ``Sigma_c theta`` against the
    dense inverse of ``jax.hessian`` of the joint objective, on the flat layout.

    Fails if the Schur complement is replaced by ``H_tt^-1`` (conditional width), a
    sign of the cross block flips, or an array entry is addressed by one scalar.
    """
    model, x = _at_inner_solution(setup)
    system = AffineSystem(
        setup.term,
        setup.like,
        LEAVES,
        setup.fit,
        model,
        THETA,
        curvature="observed",
    )
    hessian = np.asarray(setup.joint_hessian(x))
    cond = equilibrated_cond(hessian)
    widths = affine_widths(system, system.paths, rtol=1e-13)
    sigma = np.linalg.inv(hessian)
    got = np.asarray(widths.columns)
    close(got, sigma, cond, "D4 inverse")
    marginal = np.diag(sigma)
    conditional = 1.0 / np.diag(hessian)
    assert np.all(marginal > conditional)


@pytest.mark.parametrize("curvature", ["fisher", "observed"])
def test_d5_schur_product_matches_dense_blocks(setup, curvature):
    """D5: ``S v`` on the six array coordinates against the dense Schur complement.

    Fisher products are compared with dense ``J^T C^-1 J`` blocks and observed ones
    with blocks of ``jax.hessian``. Fails if the cross block, the prior curvature of an
    array entry or the ``N^-1`` of the affine block is dropped.
    """
    model, x = _at_inner_solution(setup)
    system = AffineSystem(
        setup.term, setup.like, LEAVES, setup.fit, model, THETA, curvature=curvature
    )
    if curvature == "observed":
        h = np.asarray(setup.joint_hessian(x))
    else:
        jac = setup.jac(x) / setup.fx.sigma
        h = np.asarray(jac.T @ jac + jnp.diag(1.0 / setup.scale**2))
    htt, b, n = h[:N_THETA, :N_THETA], h[:N_THETA, N_THETA:], h[N_THETA:, N_THETA:]
    dense = htt - b @ np.linalg.solve(n, b.T)
    got = np.stack(
        [np.asarray(_schur(system, jnp.eye(N_THETA)[i])) for i in range(N_THETA)],
        axis=1,
    )
    close(got, dense, equilibrated_cond(h), f"D5 {curvature}")
